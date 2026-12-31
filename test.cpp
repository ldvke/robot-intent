// test.cpp - ./test   (add  --stories stories.txt  to also check the alphabet,  --weights weights.bin  to use real weights)
#include "fast.hpp"

#include <chrono>

namespace {

int failed = 0;
void report(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "ok    " : "FAILED", what.c_str());
    if (!ok) failed++;
}
std::string sci(double v) { char b[32]; std::snprintf(b, sizeof b, "%.1e", v); return b; }

void randomize(const GPT& gpt, unsigned seed, double spread) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dice(0.0, spread);
    for (const Tensor& p : gpt.params()) for (double& v : p.node->data) v = dice(rng);
}
double ms_since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

// Largest difference between the cached scores and GPT::forward, over every position.
double cache_error(const GPT& gpt, const std::vector<std::size_t>& ids) {
    const Tensor full = gpt.forward(ids);
    CachedGPT cached(gpt);
    for (const std::size_t id : {3, 1, 2}) cached.push(id); // leftovers that reset() must hide
    cached.reset();
    double worst = 0.0;
    for (std::size_t row = 0; row < ids.size(); row++) {
        cached.push(ids[row]);
        const std::vector<double> scores = cached.scores();
        for (std::size_t c = 0; c < scores.size(); c++) worst = std::max(worst, std::abs(scores[c] - full.data_at(row, c)));
    }
    return worst;
}

} // namespace

int main(int argc, char** argv) {
    std::string stories, weights;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--stories") stories = argv[i + 1];
        if (std::string(argv[i]) == "--weights") weights = argv[i + 1];
    }
    const std::string vocab = robot_vocab();
    report(vocab.size() == 55, "alphabet has 55 letters");
    if (!stories.empty()) {
        std::ifstream in(stories);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        report(!text.empty() && make_vocab(to_lowercase(text) + "[]=>_/+|0123456789") == vocab, "same alphabet, same order, as the story training");
    }

    // 1. KV cache = GPT::forward
    GPT gpt(vocab.size(), MAX_LENGTH, SIZE, BLOCKS);
    std::mt19937 rng(7);
    const auto random_ids = [&](std::size_t n) { std::vector<std::size_t> v(n); for (auto& id : v) id = rng() % vocab.size(); return v; };
    if (!weights.empty()) {
        load(gpt.params(), weights);
        report(cache_error(gpt, random_ids(MAX_LENGTH)) < 1e-9, "KV cache matches forward on " + weights);
    }
    for (const double spread : {0.02, 0.1, 0.5}) {
        randomize(gpt, 1, spread);
        const double worst = cache_error(gpt, random_ids(MAX_LENGTH));
        report(worst < 1e-9, "KV cache matches forward at all 256 positions, weights " + std::to_string(spread).substr(0, 4) + ", worst difference " + sci(worst));
    }
    if (!weights.empty()) load(gpt.params(), weights); else randomize(gpt, 1, 0.1);

    // 2. The faster MATMUL backward, against measured slopes on a small model, graded rows only
    {
        GPT small(11, 9, 12, 2);
        randomize(small, 3, 0.3);
        const std::vector<std::size_t> ids{1, 4, 2, 10, 0, 7, 7, 3, 5}, rows{4, 5, 6, 7, 8}, targets{7, 7, 3, 5, 9};
        const auto loss = [&] { return cross_entropy(embedding(small.forward(ids), rows), targets); };
        backward(loss());
        double worst = 0.0;
        for (Tensor& p : small.params()) worst = std::max(worst, max_grad_error(p, [&] { return loss().node->data[0]; }));
        report(worst < 1e-6, "gradients match measured slopes, worst difference " + sci(worst));
    }

    // 3. Only valid answers, whatever the weights
    {
        const std::vector<std::string> answers = all_answers();
        bool fine = std::adjacent_find(answers.begin(), answers.end()) == answers.end();
        std::size_t longest = 0;
        for (const std::string& a : answers) {
            const auto c = sim::parse(a);
            fine = fine && c && sim::format(*c) == a;
            longest = std::max(longest, a.size());
        }
        report(fine && longest <= sim::longest_output(), std::to_string(answers.size()) + " allowed answers, all parse, longest " + std::to_string(longest));

        int tried = 0, bad = 0;
        std::set<std::string> different;
        GPT wild(vocab.size(), MAX_LENGTH, 16, 1);
        for (unsigned seed = 0; seed < 100; seed++) {
            randomize(wild, seed, seed % 2 ? 0.1 : 1.0);
            Answerer decide(wild, History::full);
            for (int k = 0; k < 30; k++) {
                std::string input;
                while (input.size() + 1 < sim::input_budget()) input += vocab[rng() % vocab.size()];
                const std::string said = decide(input + ">", k % 3, &rng); // temperature 0, 1 and 2
                tried++;
                bad += !sim::parse(said);
                different.insert(said);
            }
        }
        report(bad == 0, std::to_string(tried) + " answers from random weights to random input, " + std::to_string(bad) + " invalid, " + std::to_string(different.size()) + " different");
    }

    // Moving or removing the history loses nothing else
    {
        const std::string line = "[past] blk=1 [did] go6,hit [goal] sofa 20.6 r20 [see] none [bat] 87 > [nav]";
        report(arrange(line, History::full) == line
               && arrange(line, History::last) == "[goal] sofa 20.6 r20 [see] none [bat] 87 [past] blk=1 [did] go6,hit > [nav]"
               && arrange(line, History::none) == "[goal] sofa 20.6 r20 [see] none [bat] 87 > [nav]", "history can be moved to the end or removed");
    }

    {
        const std::string line = "[past] blk=1 [did] go6,hit [was] p 0.7 r30 [goal] sofa 20.6 r20 [see] none [lid] f0.5 l6.6 r0.6 b3.6 [bat] 7 [heard] stop! > [nav]";
        const std::string quiet = "[goal] sofa 20.6 r20 [see] none [lid] f0.5 l6.6 r0.6 b3.6 > [nav]";
        report(arrange(line, History::fixed) == "007 f0.5 l6.6 r0.6 b3.6 [goal] sofa 20.6 r20 [heard] stop! [see] none [was] p 0.7 r30 [past] blk=1 [did] go6,hit > [nav]"
               && arrange(line, History::fixed_none) == "007 f0.5 l6.6 r0.6 b3.6 [goal] sofa 20.6 r20 [heard] stop! [see] none > [nav]"
               && arrange(quiet, History::fixed) == "099 f0.5 l6.6 r0.6 b3.6 [goal] sofa 20.6 r20 [see] none > [nav]", "battery, lidar and goal always start at the same letter");
    }

    // 4. Speed: a prompt of 166 letters, then 90 more
    {
        const std::vector<std::size_t> prompt = random_ids(166);
        const auto best_of = [](const std::vector<double>& s) { return static_cast<std::size_t>(std::max_element(s.begin(), s.end()) - s.begin()); };
        std::vector<std::size_t> a = prompt, b = prompt;
        auto t = std::chrono::steady_clock::now();
        for (int i = 0; i < 90; i++) {
            const Tensor s = gpt.forward(a);
            a.push_back(best_of({s.node->data.end() - static_cast<std::ptrdiff_t>(vocab.size()), s.node->data.end()}));
        }
        const double slow = ms_since(t);
        CachedGPT cached(gpt);
        t = std::chrono::steady_clock::now();
        for (const std::size_t id : prompt) cached.push(id);
        for (int i = 0; i < 90; i++) { b.push_back(best_of(cached.scores())); if (i < 89) cached.push(b.back()); }
        const double fast = ms_since(t);
        report(a == b, "both ways write the same 90 letters");
        std::printf("        without cache %.0f ms, with cache %.0f ms (%.0fx)\n", slow, fast, slow / fast);
    }
    std::printf("%s\n", failed ? "TESTS FAILED" : "all tests passed");
    return failed ? 1 : 0;
}
