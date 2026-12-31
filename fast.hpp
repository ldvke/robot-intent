// fast.hpp - using a trained GPT quickly, and only letting it write valid answers.
//   CachedGPT   the same maths as GPT::forward, one letter at a time, remembering old keys and values
//   Answerer    robot input -> robot answer, choosing only among letters that lead to a valid answer
#pragma once
#include "core.hpp"
#include "sim.hpp"

#include <map>

// Same alphabet as make_vocab(stories + robot_chars): the simulator's letters plus newline. test.cpp checks it.
inline std::string robot_vocab() { return make_vocab(std::string(sim::ALLOWED) + "\n"); }

inline constexpr std::size_t MAX_LENGTH = 256, SIZE = 128, BLOCKS = 4; // must match the saved weights

// How the model sees the input. The simulator and robot.txt always use the full line.
//   full        as written: history first. The goal, camera and lidar move around as the history grows.
//   last        same text, history moved to the end, so the goal always starts at the first letter.
//   none        no history at all.
//   fixed       battery (3 digits) and lidar first, so they and the goal are at the same place in every line; history last.
//   fixed_none  the same without history: the baseline for fixed.
enum class History { full, last, none, fixed, fixed_none };

// "048 f2.5 l5.9 r1.9 b0.8 [goal] door 17.2 l100 [heard] stop! ... [did] go8 >"
inline std::string arrange_fixed(const std::string& input, bool history) {
    const std::size_t gt = input.find('>');
    if (gt == std::string::npos) return input;
    std::map<std::string, std::string> part; // tag -> " text "
    for (std::size_t at = input.find('['); at < gt;) {
        const std::size_t close = input.find(']', at), next = std::min(input.find('[', at + 1), gt);
        if (close > next) return input;
        part[input.substr(at + 1, close - at - 1)] = input.substr(close + 1, next - close - 1);
        at = next;
    }
    if (!part.contains("lid") || !part.contains("goal")) return input;
    std::string battery = "99"; // left out of the line only when it is not low
    if (part.contains("bat")) {
        battery.clear();
        for (const char c : part["bat"]) if (c != ' ') battery += c;
    }
    std::string out = std::string(3 - std::min<std::size_t>(3, battery.size()), '0') + battery + part["lid"];
    for (const char* tag : {"goal", "heard", "imu", "mot", "odo", "see"}) if (part.contains(tag)) out += '[' + std::string(tag) + ']' + part[tag];
    if (history) for (const char* tag : {"was", "past", "did"}) if (part.contains(tag)) out += '[' + std::string(tag) + ']' + part[tag];
    return out + input.substr(gt);
}

inline std::string arrange(const std::string& input, History history) {
    if (history == History::full) return input;
    if (history == History::fixed || history == History::fixed_none) return arrange_fixed(input, history == History::fixed);
    const std::size_t goal = input.find("[goal]"), gt = input.find('>');
    if (goal == std::string::npos || gt == std::string::npos || goal > gt) return input;
    const std::string past = history == History::last ? input.substr(0, goal) : "";
    return input.substr(goal, gt - goal) + past + input.substr(gt);
}

inline History history_named(const std::string& name) {
    if (name == "full") return History::full;
    if (name == "last") return History::last;
    if (name == "none") return History::none;
    if (name == "fixed") return History::fixed;
    if (name == "fixed_none") return History::fixed_none;
    throw std::invalid_argument("history must be full, last, none, fixed or fixed_none");
}

class CachedGPT {
public:
    explicit CachedGPT(const GPT& gpt)
    : size_(gpt.letters.node->cols), max_length_(gpt.positions.node->rows), size_vocab_(gpt.letters.node->rows),
      letters_(gpt.letters.node->data), positions_(gpt.positions.node->data), W_(gpt.W.node->data) {
        for (const Block& b : gpt.blocks) {
            blocks_.push_back({b.Wk.node->data, b.Wq.node->data, b.Wv.node->data, b.W1.node->data, b.W2.node->data,
                               std::vector<double>(size_ * max_length_), std::vector<double>(size_ * max_length_)});
        }
        x_.resize(size_);
    }

    void reset() { length_ = 0; } // old keys and values get overwritten

    // Feed one letter. Only this letter's row is computed; earlier rows never change, because of the causal mask.
    void push(std::size_t id) {
        if (length_ >= max_length_) throw std::length_error("CachedGPT: no positions left");
        if (id >= size_vocab_) throw std::invalid_argument("CachedGPT: letter id not in vocab");
        for (std::size_t i = 0; i < size_; i++) x_[i] = letters_[id * size_ + i] + positions_[length_ * size_ + i];

        for (Layer& layer : blocks_) {
            const std::vector<double> normed = normalized(x_);
            const std::vector<double> key = times(normed, layer.Wk);
            const std::vector<double> query = times(normed, layer.Wq);
            const std::vector<double> value = times(normed, layer.Wv);

            // Keys are stored sideways (one row per feature), so all scores build up together.
            for (std::size_t i = 0; i < size_; i++) layer.keys[i * max_length_ + length_] = key[i];
            std::copy(value.begin(), value.end(), layer.values.begin() + static_cast<std::ptrdiff_t>(length_ * size_));

            const std::size_t count = length_ + 1;
            std::vector<double> shares(count);
            for (std::size_t i = 0; i < size_; i++) add_scaled(shares.data(), &layer.keys[i * max_length_], query[i], count);
            to_shares(shares, 1.0 / std::sqrt(static_cast<double>(size_)));
            for (std::size_t p = 0; p < count; p++) add_scaled(x_.data(), &layer.values[p * size_], shares[p], size_);

            std::vector<double> hidden = times(normalized(x_), layer.W1);
            for (double& h : hidden) h = h > 0 ? h : 0.0;
            const std::vector<double> out = times(hidden, layer.W2);
            for (std::size_t i = 0; i < size_; i++) x_[i] += out[i];
        }
        length_++;
    }

    // Scores for the next letter: the last row of GPT::forward.
    std::vector<double> scores() const {
        if (length_ == 0) throw std::logic_error("CachedGPT: push a letter first");
        return times(normalized(x_), W_);
    }

private:
    struct Layer { std::vector<double> Wk, Wq, Wv, W1, W2, keys, values; };

    // one row times a matrix
    static std::vector<double> times(const std::vector<double>& row, const std::vector<double>& M) {
        const std::size_t cols = M.size() / row.size();
        std::vector<double> out(cols);
        for (std::size_t k = 0; k < row.size(); k++) {
            if (row[k] != 0.0) add_scaled(out.data(), &M[k * cols], row[k], cols); // ReLU makes many zeros
        }
        return out;
    }
    static std::vector<double> normalized(const std::vector<double>& x) {
        const double n = static_cast<double>(x.size());
        double average = 0.0, variance = 0.0;
        for (const double v : x) average += v;
        average /= n;
        for (const double v : x) variance += (v - average) * (v - average);
        const double spread = std::sqrt(variance / n + 1e-5);
        std::vector<double> out(x.size());
        for (std::size_t i = 0; i < x.size(); i++) out[i] = (x[i] - average) / spread;
        return out;
    }
    static void to_shares(std::vector<double>& scores, double factor) { // scale, then softmax
        double most = scores[0] * factor, total = 0.0;
        for (double& s : scores) { s *= factor; most = std::max(most, s); }
        for (double& s : scores) { s = std::exp(s - most); total += s; }
        for (double& s : scores) s /= total;
    }

    std::size_t size_, max_length_, size_vocab_, length_ = 0;
    std::vector<double> letters_, positions_, W_;
    std::vector<Layer> blocks_;
    std::vector<double> x_; // the newest letter's row
};

// Every answer the format allows, sorted. Built with sim::format, so it can't drift from the simulator.
inline std::vector<std::string> all_answers() {
    std::vector<std::string> says{""};
    for (const auto p : sim::phrase::fixed) says.emplace_back(p);
    for (const auto g : sim::GOALS) { says.push_back(sim::phrase::going(g)); says.push_back(sim::phrase::where(g)); }

    std::vector<std::string> out;
    for (std::size_t a = 0; a < sim::ACT_NAMES.size(); a++) {
        const auto act = static_cast<sim::Act>(a);
        const bool sided = act == sim::Act::avoid || act == sim::Act::back;
        for (const char side : sided ? std::string("lr") : std::string(1, '\0'))
            for (std::size_t s = 0; s < sim::SPEED_NAMES.size(); s++)
                for (const auto goal : sim::GOALS)
                    for (const std::string& say : says) out.push_back(sim::format({act, side, static_cast<sim::Speed>(s), std::string(goal), say}));
    }
    std::sort(out.begin(), out.end());
    return out;
}

class Answerer {
public:
    explicit Answerer(const GPT& gpt, History history) : gpt_(gpt), history_(history) {}

    // temperature 0 = always the best-scoring valid letter
    std::string operator()(const std::string& input, double temperature = 0.0, std::mt19937* rng = nullptr) {
        gpt_.reset();
        for (const std::size_t id : encode(arrange(input, history_) + " ", vocab_)) gpt_.push(id);

        // [low, high) = the answers that start with what is written so far.
        std::size_t low = 0, high = answers_.size();
        for (std::size_t at = 0; high - low > 1; at++) {
            struct Choice { char letter; std::size_t low, high; };
            std::vector<Choice> choices;
            for (std::size_t i = low; i < high;) {
                const char letter = answers_[i][at];
                const auto end = std::partition_point(answers_.begin() + static_cast<std::ptrdiff_t>(i), answers_.begin() + static_cast<std::ptrdiff_t>(high),
                                                      [&](const std::string& s) { return s[at] == letter; });
                const auto stop = static_cast<std::size_t>(end - answers_.begin());
                choices.push_back({letter, i, stop});
                i = stop;
            }
            std::size_t pick = 0;
            if (choices.size() > 1) { // with one valid letter there is nothing to ask the model
                const std::vector<double> scores = gpt_.scores();
                std::vector<double> valid;
                for (const Choice& c : choices) valid.push_back(scores[vocab_.find(c.letter)]);
                const auto best = std::max_element(valid.begin(), valid.end());
                pick = static_cast<std::size_t>(best - valid.begin());
                if (temperature > 0.0 && rng) {
                    const double top = *best;
                    for (double& v : valid) v = std::exp((v - top) / temperature);
                    pick = std::discrete_distribution<std::size_t>(valid.begin(), valid.end())(*rng);
                }
            }
            low = choices[pick].low;
            high = choices[pick].high;
            if (high - low > 1) gpt_.push(vocab_.find(choices[pick].letter));
        }
        return answers_[low];
    }

private:
    CachedGPT gpt_;
    History history_;
    std::string vocab_ = robot_vocab();
    std::vector<std::string> answers_ = all_answers();
};
