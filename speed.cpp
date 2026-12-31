// speed.cpp - how long one decision takes, and how much memory it needs. One thread, real robot lines.
//   ./speed --mode cache   --weights robot.bin --history fixed    with the KV cache (what drive uses)
//   ./speed --mode plain   ...                                       the same answers with GPT::forward for every letter
//   ./speed --mode compare ...                                       checks that both give the same answers
// Other options: --data robot.txt --count 200 --rounds 1 --random (random weights, to try the program without a model)
// Use measure_speed.sh: it runs each mode in its own process, because peak memory only ever goes up.
#include "fast.hpp"

#include <chrono>

namespace {

struct Options {
    std::string mode = "cache", weights = "robot.bin", history = "fixed", data = "robot.txt";
    std::size_t count = 200, rounds = 1;
    bool random = false;
};

Options read_options(int argc, char** argv) {
    Options o;
    const std::vector<std::string> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); i++) {
        const std::string& key = args[i];
        if (key == "--random") { o.random = true; continue; }
        if (i + 1 >= args.size()) throw std::invalid_argument("missing value or unknown option: " + key);
        const std::string& value = args[++i];
        if (key == "--mode") o.mode = value;
        else if (key == "--weights") o.weights = value;
        else if (key == "--history") o.history = value;
        else if (key == "--data") o.data = value;
        else if (key == "--count") o.count = std::stoul(value);
        else if (key == "--rounds") o.rounds = std::stoul(value);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (o.mode != "cache" && o.mode != "plain" && o.mode != "compare") throw std::invalid_argument("mode must be cache, plain or compare");
    if (o.count == 0 || o.rounds == 0) throw std::invalid_argument("count and rounds must be at least 1");
    return o;
}

// Linux only: VmRSS = memory in use now, VmHWM = the most it has ever been. In MB (1 MB = 1,000,000 bytes).
double memory_mb(const std::string& name) {
    std::ifstream in("/proc/self/status");
    for (std::string line; std::getline(in, line);) {
        if (line.starts_with(name + ":")) return std::stod(line.substr(name.size() + 1)) * 1024 / 1e6;
    }
    throw std::runtime_error("no " + name + " in /proc/self/status");
}

// Lines spread evenly over the held-out last 10% of the file, cut after the '>'.
std::vector<std::string> read_inputs(const Options& o) {
    std::ifstream in(o.data);
    if (!in) throw std::runtime_error("could not open " + o.data);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) {
        const std::size_t gt = line.find('>');
        if (gt != std::string::npos) lines.push_back(line.substr(0, gt + 1));
    }
    const std::size_t cut = lines.size() * 9 / 10, held_out = lines.size() - cut;
    if (held_out < o.count) throw std::runtime_error("not enough lines in " + o.data);
    std::vector<std::string> inputs;
    for (std::size_t i = 0; i < o.count; i++) inputs.push_back(lines[cut + i * held_out / o.count]);
    return inputs;
}

// The same choices as Answerer, but without the cache: every letter runs the whole text through GPT::forward again.
std::string plain_answer(const GPT& gpt, const std::string& input, const std::vector<std::string>& answers, const std::string& vocab) {
    std::vector<std::size_t> ids = encode(input + " ", vocab);
    std::vector<std::string> left = answers;
    for (std::size_t at = 0; left.size() > 1; at++) {
        std::set<char> letters;
        for (const std::string& a : left) letters.insert(a[at]);
        char pick = *letters.begin();
        if (letters.size() > 1) {
            const Tensor scores = gpt.forward(ids);
            for (const char c : letters) { // first best wins, as in Answerer
                if (scores.data_at(ids.size() - 1, vocab.find(c)) > scores.data_at(ids.size() - 1, vocab.find(pick))) pick = c;
            }
        }
        std::erase_if(left, [&](const std::string& a) { return a[at] != pick; });
        ids.push_back(vocab.find(pick));
    }
    return left.front();
}

int run(const Options& o) {
    const double at_start = memory_mb("VmRSS");
    const std::vector<std::string> inputs = read_inputs(o);
    const std::string vocab = robot_vocab();
    const History history = history_named(o.history);

    GPT gpt(vocab.size(), MAX_LENGTH, SIZE, BLOCKS);
    if (o.random) {
        std::mt19937 rng(1);
        std::normal_distribution<double> small(0.0, 0.1);
        for (const Tensor& p : gpt.params()) for (double& v : p.node->data) v = small(rng);
    } else {
        load(gpt.params(), o.weights);
    }
    std::size_t weights = 0;
    for (const Tensor& p : gpt.params()) weights += p.node->data.size();

    Answerer fast(gpt, history);
    const std::vector<std::string> answers = all_answers();
    const auto plain = [&](const std::string& input) { return plain_answer(gpt, arrange(input, history), answers, vocab); };

    if (o.mode == "compare") {
        std::size_t same = 0;
        for (const std::string& input : inputs) same += fast(input) == plain(input);
        std::printf("same answer with and without the cache: %zu of %zu\n", same, inputs.size());
        return same == inputs.size() ? 0 : 1;
    }

    const auto decide = [&](const std::string& input) { return o.mode == "cache" ? fast(input) : plain(input); };
    decide(inputs[0]); // warm up, not counted
    std::vector<double> ms;
    std::size_t written = 0, read = 0;
    for (std::size_t round = 0; round < o.rounds; round++) {
        for (const std::string& input : inputs) {
            const auto start = std::chrono::steady_clock::now();
            const std::string answer = decide(input);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            written += answer.size();
            read += arrange(input, history).size() + 1;
        }
    }
    std::sort(ms.begin(), ms.end());
    const double n = static_cast<double>(ms.size());
    double total = 0.0;
    for (const double v : ms) total += v;
    std::printf("mode %s, %zu decisions, 1 thread, history: %s, weights: %s\n", o.mode.c_str(), ms.size(), o.history.c_str(), o.random ? "RANDOM (test only)" : o.weights.c_str());
    std::printf("  letters read %.0f, letters in the answer %.0f (averages)\n", static_cast<double>(read) / n, static_cast<double>(written) / n);
    std::printf("  ms per decision: average %.1f, middle %.1f, 95%% are under %.1f, slowest %.1f\n", total / n, ms[ms.size() / 2],
                ms[static_cast<std::size_t>(std::ceil(0.95 * n)) - 1], ms.back());
    std::printf("  model: %zu weights, %.1f MB as doubles\n", weights, static_cast<double>(weights * sizeof(double)) / 1e6);
    if (o.mode == "cache") std::printf("  KV cache: %.1f MB\n", static_cast<double>(2 * BLOCKS * MAX_LENGTH * SIZE * sizeof(double)) / 1e6);
    std::printf("  whole program: %.1f MB at the start, %.1f MB at the most\n", at_start, memory_mb("VmHWM"));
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
