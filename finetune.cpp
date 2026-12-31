// finetune.cpp - teaches the GPT to drive: reads robot lines, learns to write the part after '>'.
//   ./finetune --fresh --out new.bin                          from random weights
//   ./finetune --base weights.bin --out new.bin               from other weights of the same size
//   ./finetune --fresh --out new.bin --history fixed_none     the baseline, without history
//   --seed 2             another random start and another order of the lines, to repeat a training (default 1)
//   --action-weight 10   count the letters that pick the action (after do=, side= and goal=) and whether and what it says, 10 times; 1 = every letter equal
//   --extra rich.txt     more lines to learn from; the held-out lines still come only from --data
// Other options: --data robot.txt --turns 6000 --batch 8 --rate 0.0003 --threads N --check 500 --fresh
#include "fast.hpp"

#include <atomic>
#include <chrono>
#include <map>
#include <numeric>
#include <thread>

namespace {

struct Options {
    std::string base = "weights.bin", data = "robot.txt", out = "robot_weights.bin", extra;
    std::size_t turns = 6000, batch = 8, check = 500, action_weight = 1, threads = std::max(1u, std::thread::hardware_concurrency());
    double rate = 0.0003;
    unsigned seed = 1;
    std::string history = "fixed"; // see History in fast.hpp
    bool fresh = false;
};

Options read_options(int argc, char** argv) {
    Options o;
    const std::vector<std::string> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); i++) {
        const std::string& key = args[i];
        if (key == "--fresh") { o.fresh = true; continue; } // random start instead of --base
        if (i + 1 >= args.size()) throw std::invalid_argument("missing value or unknown option: " + key);
        const std::string& value = args[++i];
        if (key == "--base") o.base = value;
        else if (key == "--data") o.data = value;
        else if (key == "--history") o.history = value;
        else if (key == "--out") o.out = value;
        else if (key == "--turns") o.turns = std::stoul(value);
        else if (key == "--batch") o.batch = std::stoul(value);
        else if (key == "--check") o.check = std::stoul(value);
        else if (key == "--threads") o.threads = std::stoul(value);
        else if (key == "--action-weight") o.action_weight = std::stoul(value);
        else if (key == "--seed") o.seed = static_cast<unsigned>(std::stoul(value));
        else if (key == "--extra") o.extra = value;
        else if (key == "--rate") o.rate = std::stod(value);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (o.turns == 0 || o.batch == 0 || o.check == 0 || o.threads == 0 || o.action_weight == 0) throw std::invalid_argument("turns, batch, check, threads and action-weight must be at least 1");
    return o;
}

// The part of an answer that says what to do: "[nav] do=avoid side=l"
std::string action(const std::string& answer) { return answer.substr(0, answer.find(" spd=")); }

struct Example {
    std::string input, answer;
    std::vector<std::size_t> ids;     // the whole line except its last letter
    std::vector<std::size_t> rows;    // which rows predict a letter of the answer
    std::vector<std::size_t> targets; // those letters
};

std::vector<Example> read_examples(const std::string& path, const Options& o, const std::string& vocab) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("could not open " + path);
    const History history = history_named(o.history);
    std::vector<Example> examples;
    for (std::string line; std::getline(in, line);) {
        line = arrange(line, history);
        const std::size_t gt = line.find("> ");
        if (gt == std::string::npos || line.size() > MAX_LENGTH) throw std::runtime_error("bad line: " + line);
        const std::vector<std::size_t> all = encode(line, vocab);
        Example e{line.substr(0, gt + 1), line.substr(gt + 2), {all.begin(), all.end() - 1}, {}, {}};
        for (std::size_t i = gt + 2; i < all.size(); i++) {
            e.rows.push_back(i - 1); // row i-1 predicts letter i
            e.targets.push_back(all[i]);
        }
        // Repeating a row counts it again in the average, so the action weighs more and cross_entropy stays as it is.
        const auto count_again = [&](std::size_t decides) {
            for (std::size_t n = 1; n < o.action_weight; n++) {
                e.rows.push_back(e.rows[decides]);
                e.targets.push_back(e.targets[decides]);
            }
        };
        for (const std::string_view key : {"do=", " side=", " goal="}) { // the letter right after it is the choice
            const std::size_t found = e.answer.find(key);
            if (found != std::string::npos) count_again(found + key.size());
        }
        count_again(e.answer.find(" [") + 2); // [say] or [end]
        const std::size_t say = e.answer.find("[say] ");
        if (say != std::string::npos) count_again(say + 6); // the first letter of the phrase
        examples.push_back(std::move(e));
    }
    if (examples.size() < 10) throw std::runtime_error("not enough lines in " + path);
    return examples;
}

// Only the answer is graded. embedding() picks rows out of a table, so it can pick the rows we grade.
Tensor answer_loss(const GPT& gpt, const Example& e) {
    return cross_entropy(embedding(gpt.forward(e.ids), e.rows), e.targets);
}

// Runs job(worker, i) for i = 0..count-1 on several threads.
template <class Job>
void share_work(std::size_t count, std::size_t threads, const Job& job) {
    std::atomic<std::size_t> next{0};
    std::vector<std::jthread> workers;
    for (std::size_t w = 0; w < std::min(threads, count); w++) {
        workers.emplace_back([&, w] { for (std::size_t i; (i = next++) < count;) job(w, i); });
    }
}

struct Score { double loss = 0.0, whole = 0.0, action = 0.0; };

// loss, share of answers exactly like the teacher's, and share with the same do= and side=
Score check(const GPT& gpt, const std::vector<const Example*>& examples, const Options& o) {
    std::vector<Answerer> answerers(std::min(o.threads, examples.size()), Answerer(gpt, History::full)); // the examples are already arranged
    std::vector<Score> scores(examples.size());
    share_work(examples.size(), o.threads, [&](std::size_t w, std::size_t i) {
        const Example& e = *examples[i];
        const std::string said = answerers[w](e.input);
        scores[i] = {answer_loss(gpt, e).node->data[0], said == e.answer ? 1.0 : 0.0, action(said) == action(e.answer) ? 1.0 : 0.0};
    });
    Score sum;
    for (const Score& s : scores) { sum.loss += s.loss; sum.whole += s.whole; sum.action += s.action; }
    const double n = static_cast<double>(scores.size());
    return {sum.loss / n, sum.whole / n, sum.action / n};
}

int run(const Options& o) {
    const std::string vocab = robot_vocab();
    const std::vector<Example> examples = read_examples(o.data, o, vocab);

    // The last 10% is held out as one block: neighbouring lines come from the same run and look alike,
    // so picking lines at random would leak the answers.
    const std::size_t cut = examples.size() * 9 / 10;
    std::vector<const Example*> held_out;
    const std::size_t jump = std::max<std::size_t>(1, (examples.size() - cut) / 400);
    for (std::size_t i = cut; i < examples.size(); i += jump) held_out.push_back(&examples[i]);

    std::vector<const Example*> learn;
    for (std::size_t i = 0; i < cut; i++) learn.push_back(&examples[i]);
    const std::vector<Example> extra = o.extra.empty() ? std::vector<Example>{} : read_examples(o.extra, o, vocab);
    for (const Example& e : extra) learn.push_back(&e);

    std::mt19937 rng(o.seed);
    GPT gpt(vocab.size(), MAX_LENGTH, SIZE, BLOCKS);
    const std::vector<Tensor> params = gpt.params();
    if (o.fresh) {
        std::normal_distribution<double> small(0.0, 0.1);
        for (const Tensor& p : params) for (double& v : p.node->data) v = small(rng);
    } else {
        load(params, o.base);
    }

    // One copy of the model per line in the batch, so threads never write to the same gradients.
    std::vector<std::vector<Tensor>> copies_params;
    std::vector<GPT> copies;
    for (std::size_t i = 0; i < o.batch; i++) {
        copies.emplace_back(vocab.size(), MAX_LENGTH, SIZE, BLOCKS);
        copies_params.push_back(copies.back().params());
    }

    std::printf("%zu lines to learn from, %zu held out (%zu checked), history: %s, %zu threads\n", learn.size(), examples.size() - cut, held_out.size(),
                o.history.c_str(), o.threads);
    std::printf("%6s %8s %10s %12s %12s %8s\n", "turn", "minutes", "train", "held-out", "same action", "all same");

    Adam adam(params, o.rate);
    std::vector<std::size_t> order(learn.size());
    std::iota(order.begin(), order.end(), 0);
    std::size_t at = order.size(); // shuffle before the first turn
    double best = std::numeric_limits<double>::infinity(), train = 0.0;
    std::size_t since = 0;
    const auto start = std::chrono::steady_clock::now();

    for (std::size_t turn = 0; turn <= o.turns; turn++) {
        if (turn % o.check == 0 || turn == o.turns) {
            const Score s = check(gpt, held_out, o);
            const double minutes = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60;
            std::printf("%6zu %8.1f %10.4f %12.4f %11.1f%% %7.1f%%", turn, minutes, since ? train / static_cast<double>(since) : 0.0, s.loss, 100 * s.action, 100 * s.whole);
            if (s.loss < best) { best = s.loss; save(params, o.out); std::printf("  saved"); }
            std::printf("\n");
            std::fflush(stdout);
            train = 0.0;
            since = 0;
        }
        if (turn == o.turns) break;

        std::vector<const Example*> batch;
        while (batch.size() < o.batch) {
            if (at == order.size()) { std::shuffle(order.begin(), order.end(), rng); at = 0; }
            batch.push_back(learn[order[at++]]);
        }
        std::vector<double> losses(o.batch);
        share_work(o.batch, o.threads, [&](std::size_t, std::size_t i) {
            for (std::size_t p = 0; p < params.size(); p++) {
                copies_params[i][p].node->data = params[p].node->data;
                std::fill(copies_params[i][p].node->grads.begin(), copies_params[i][p].node->grads.end(), 0.0);
            }
            const Tensor loss = answer_loss(copies[i], *batch[i]);
            backward(loss);
            losses[i] = loss.node->data[0];
        });
        // Always summed in the same order, so the result does not depend on the number of threads.
        for (const auto& copy : copies_params) {
            for (std::size_t p = 0; p < params.size(); p++) {
                add_scaled(params[p].node->grads.data(), copy[p].node->grads.data(), 1.0 / static_cast<double>(o.batch), params[p].node->grads.size());
            }
        }
        train += std::accumulate(losses.begin(), losses.end(), 0.0) / static_cast<double>(o.batch);
        since++;
        adam.rate = o.rate * (1.0 - 0.9 * static_cast<double>(turn) / static_cast<double>(o.turns)); // slow down to a tenth
        adam.step(params);
    }
    std::printf("best held-out loss %.4f, saved in %s\n", best, o.out.c_str());

    // The saved weights, action by action: an average hides an action the model never picks.
    load(params, o.out);
    std::map<std::string, std::pair<int, int>> seen; // action -> times wanted, times right
    std::vector<Answerer> answerers(std::min(o.threads, held_out.size()), Answerer(gpt, History::full));
    std::vector<std::string> said(held_out.size());
    share_work(held_out.size(), o.threads, [&](std::size_t w, std::size_t i) { said[i] = answerers[w](held_out[i]->input); });
    for (std::size_t i = 0; i < held_out.size(); i++) {
        const std::string wanted = action(held_out[i]->answer);
        const std::size_t start = wanted.find("do=") + 3;
        auto& [times, right] = seen[wanted.substr(start, wanted.find(' ', start) - start)];
        times++;
        right += action(said[i]) == wanted;
    }
    for (const auto& [name, counts] : seen) std::printf("  %-8s right %3d of %3d\n", name.c_str(), counts.second, counts.first);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(read_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
