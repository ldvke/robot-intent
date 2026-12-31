// drive.cpp - the GPT drives the simulator.
//   ./drive                                                  robot.bin in all 14 scenarios, 50 runs each
//   ./drive --weights new.bin --history fixed_none           another model, on the same rooms
//   ./drive --ask "[goal] ... >"                             one answer
//   --trained                                                only the 10 scenarios it was trained on: use this while improving
//                                                            the model, so the 4 new ones stay a fair final test
// Other options: --runs 50 --seed 1000000 --threads N
#include "fast.hpp"

#include <atomic>
#include <chrono>
#include <thread>

namespace {

struct Options {
    std::string weights = "robot.bin", ask;
    int runs = 50;
    std::uint64_t seed = 1000000;
    std::size_t threads = std::max(1u, std::thread::hardware_concurrency());
    bool trained = false;
    std::string history = "fixed"; // must match the training
};

Options read_options(int argc, char** argv) {
    Options o;
    const std::vector<std::string> args(argv + 1, argv + argc);
    for (std::size_t i = 0; i < args.size(); i++) {
        const std::string& key = args[i];
        if (key == "--trained") { o.trained = true; continue; }
        if (i + 1 >= args.size()) throw std::invalid_argument("missing value or unknown option: " + key);
        const std::string& value = args[++i];
        if (key == "--weights") o.weights = value;
        else if (key == "--history") o.history = value;
        else if (key == "--ask") o.ask = value;
        else if (key == "--runs") o.runs = std::stoi(value);
        else if (key == "--seed") o.seed = std::stoull(value);
        else if (key == "--threads") o.threads = std::stoul(value);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (o.runs < 1 || o.threads == 0) throw std::invalid_argument("runs and threads must be at least 1");
    return o;
}

int run(const Options& o) {
    GPT gpt(robot_vocab().size(), MAX_LENGTH, SIZE, BLOCKS);
    load(gpt.params(), o.weights);
    const History history = history_named(o.history);
    if (!o.ask.empty()) {
        std::cout << Answerer(gpt, history)(o.ask) << '\n';
        return 0;
    }
    std::printf("%s, history: %s, %zu threads\n", o.weights.c_str(), o.history.c_str(), o.threads);
    if (o.threads == 1 && !o.trained) {
        Answerer decide(gpt, history);
        sim::evaluate([&](const std::string& in) { return decide(in); }, o.runs, o.seed);
        return 0;
    }

    // The same runs as sim::evaluate, shared between threads. Each run is one job with its own seed.
    const std::size_t per = static_cast<std::size_t>(o.runs), jobs = sim::SCENARIOS.size() * per;
    std::vector<sim::Row> rows(jobs);
    {
        std::atomic<std::size_t> next{0};
        std::vector<std::jthread> workers;
        for (std::size_t w = 0; w < o.threads; w++) {
            workers.emplace_back([&] {
                Answerer decide(gpt, history);
                for (std::size_t j; (j = next++) < jobs;) {
                    if (o.trained && !sim::SCENARIOS[j / per].in_training) continue;
                    rows[j] = sim::run_scenario(sim::SCENARIOS[j / per], [&](const std::string& in, const sim::Episode&) { return decide(in); }, 1,
                                                o.seed + (j % per) * 7919);
                }
            });
        }
    }
    const auto add = [](sim::Row& a, const sim::Row& b) {
        a.runs += b.runs; a.wins += b.wins; a.clean += b.clean; a.win_time += b.win_time;
        a.sum.hits += b.sum.hits; a.sum.bumped += b.sum.bumped; a.sum.troubles += b.sum.troubles; a.sum.recovered += b.sum.recovered;
        a.sum.stops_told += b.sum.stops_told; a.sum.stops_obeyed += b.sum.stops_obeyed; a.sum.decisions += b.sum.decisions;
        a.sum.malformed += b.sum.malformed; a.sum.bad_goal += b.sum.bad_goal; a.sum.think_ms += b.sum.think_ms;
    };
    std::printf("%-14s %4s %8s %6s %7s %12s %10s %6s %6s %6s %8s\n", "scenario", "runs", "success", "hits", "bumped", "recovered", "stops ok",
                "time_s", "badtxt", "badgoal", "ms/dec");
    sim::Row trained{"ALL TRAINED", 0, {}, 0, 0, 0}, fresh{"ALL NEW", 0, {}, 0, 0, 0}, all{"ALL", 0, {}, 0, 0, 0};
    for (std::size_t s = 0; s < sim::SCENARIOS.size(); s++) {
        if (o.trained && !sim::SCENARIOS[s].in_training) continue;
        sim::Row row{std::string(sim::SCENARIOS[s].name), 0, {}, 0, 0, 0};
        for (std::size_t k = 0; k < per; k++) add(row, rows[s * per + k]);
        sim::print_row(row);
        add(sim::SCENARIOS[s].in_training ? trained : fresh, row);
        add(all, row);
    }
    sim::print_row(trained);
    if (o.trained) return 0;
    sim::print_row(fresh);
    sim::print_row(all);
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
