// sim.cpp - command line for the simulator.
//   ./sim data  [--n 20000] [--seed 1] [--out robot.txt]   write training lines
//   ./sim rich  [--n 45000] [--seed 31] [--out rich.txt]  more of the rare moments: stuck, spoken to, low battery
//   ./sim check [--out robot.txt]                          check every line of a file
//   ./sim eval  [--policy fsm|fsm_now|teacher|go] [--runs 50] [--seed 1000000]
//   ./sim demo  [--scenario doorway] [--policy fsm] [--seed 1] [--csv run.csv]
//   ./sim test  [--n 20000]                                self tests (5 n random inputs)
#include "sim.hpp"

#include <cstdlib>
#include <iostream>

namespace {

using namespace sim;

struct Options {
    int n = 20000, runs = 50;
    std::optional<std::uint64_t> seed;
    std::string out = "robot.txt", policy = "fsm", scenario = "doorway", csv;
};

Episode::Policy policy_named(const std::string& name) {
    if (name == "teacher") return [](const std::string&, const Episode& e) { return format(teacher(e)); };
    if (name == "fsm") return [](const std::string& in, const Episode&) { return state_machine(in); };
    if (name == "fsm_now") return [](const std::string& in, const Episode&) { return state_machine(strip_history(in)); };
    if (name == "go") // floor: always drives on, stops at the goal
        return [](const std::string&, const Episode& e) {
            const bool there = e.senses().goal_dist < 0.7;
            return format({there ? Act::stop : Act::go, 0, there ? Speed::stop : Speed::medium, e.senses().goal, {}});
        };
    return {};
}

std::string problem_with(const std::string& line) { // empty = fine
    if (line.size() + 1 > LINE_MAX_CHARS) return "too long";
    if (!allowed_text(line)) return "letter outside the vocabulary";
    const auto gt = line.find('>');
    if (gt == std::string::npos || line.find('>', gt + 1) != std::string::npos) return "needs exactly one >";
    if (line.compare(gt, 2, "> ") != 0) return "no space after >";
    const auto c = parse(std::string_view(line).substr(gt + 2));
    if (!c) return "answer does not parse";
    if (format(*c) != line.substr(gt + 2)) return "answer does not survive a round trip";
    for (const char* tag : {"[goal]", "[see]", "[lid]"})
        if (line.find(tag) > gt) return std::string("missing ") + tag;
    return {};
}

bool check_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "cannot open " << path << '\n'; return false; }
    std::vector<std::size_t> sizes;
    std::map<std::string, int> acts, speeds, miss;
    int bad = 0, spoken = 0, agree = 0, agree_act = 0;
    for (std::string line; std::getline(in, line);) {
        if (const auto why = problem_with(line); !why.empty()) {
            if (++bad <= 5) std::cerr << "line " << sizes.size() + 1 << ": " << why << '\n';
            sizes.push_back(line.size() + 1);
            continue;
        }
        sizes.push_back(line.size() + 1);
        const auto gt = line.find('>');
        const auto c = *parse(std::string_view(line).substr(gt + 2));
        ++acts[std::string(ACT_NAMES[idx(c.act)])];
        ++speeds[std::string(SPEED_NAMES[idx(c.speed)])];
        spoken += !c.say.empty();
        const auto mine = *parse(state_machine(line.substr(0, gt + 1)));
        agree += format(mine) == format(c);
        agree_act += mine.act == c.act && mine.side == c.side;
        if (mine.act != c.act || mine.side != c.side) ++miss[std::string(ACT_NAMES[idx(c.act)]) + " but text rules say " + std::string(ACT_NAMES[idx(mine.act)])];
    }
    if (sizes.empty()) { std::cerr << "empty file\n"; return false; }
    std::sort(sizes.begin(), sizes.end());
    const auto at = [&](double q) { return sizes[static_cast<std::size_t>(q * static_cast<double>(sizes.size() - 1))]; };
    const auto pct = [&](int k) { return 100.0 * k / static_cast<double>(sizes.size()); };
    std::printf("%zu lines, %d bad\nlength with newline: min %zu, median %zu, 95%% %zu, max %zu (limit %zu)\n", sizes.size(), bad, at(0), at(0.5), at(0.95),
                at(1), LINE_MAX_CHARS);
    for (const auto& [k, v] : acts) std::printf("  do=%-8s %5.1f%%\n", k.c_str(), pct(v));
    for (const auto& [k, v] : speeds) std::printf("  spd=%-7s %5.1f%%\n", k.c_str(), pct(v));
    std::printf("  speaks      %5.1f%%\nstate machine (text only) gives the teacher's action: %.1f%%, whole answer: %.1f%%\n", pct(spoken), pct(agree_act), pct(agree));
    for (const auto& [k, v] : miss) if (pct(v) >= 0.5) std::printf("  %-40s %4.1f%%\n", k.c_str(), pct(v));
    return bad == 0;
}

// Like make_data, but with more of what a model gets wrong when it drives itself:
//   - it keeps doing what it did before although the teacher would change (missed orders, endless avoiding, parked with a low battery)
//   - more speech, more low batteries
//   - ordinary moments are thinned, so the rare ones are a real share of the lines
int make_rich_data(const Options& o) {
    std::ofstream out(o.out, std::ios::binary);
    if (!out) { std::cerr << "cannot write " << o.out << '\n'; return 1; }
    Rng rng(o.seed.value_or(1) ^ 0x21c4ULL);
    std::vector<const Scenario*> train;
    for (const auto& s : SCENARIOS)
        if (s.in_training) for (int k = s.boxes || s.low_battery || s.utterances ? 2 : 1; k > 0; --k) train.push_back(&s);
    std::unordered_set<std::string> seen;
    int lines = 0, runs = 0;
    while (lines < o.n) {
        Scenario sc = *train[static_cast<std::size_t>(rng.integer(0, static_cast<int>(train.size()) - 1))];
        if (rng.chance(0.7)) sc.utterances += rng.integer(4, 10);
        Episode e(sc, rng.next() | (1ULL << 63)); // top bit set: never an evaluation room
        ++runs;
        std::string label, before;
        Command done{};          // what the robot did last
        int stubborn = 0;        // steps left of repeating it
        bool often = false;
        const auto policy = [&](const std::string&, const Episode& ep) {
            const Command right = teacher(ep);
            label = format(right);
            const bool heard = !ep.senses().heard.empty(), change = right.goal != ep.senses().goal;
            const bool holding = right.act == Act::stop && ep.senses().goal_dist >= 0.7; // told to stop: stay for 5 answers
            const bool rare = heard || change || right.act == Act::reroute || right.act == Act::back;
            const double keep = holding ? 1.0 : label == before ? (rare ? 0.3 : 0.1) : rare ? 1.0 : right.act == Act::go && right.say.empty() ? 0.15 : 0.6;
            often = !rng.chance(heard && change ? 1.0 : 0.5 * keep); // new orders are the hardest to learn, so twice as many of them
            before = label;
            if (stubborn == 0 && (right.act != done.act || right.side != done.side || change) && rng.chance(0.12)) stubborn = rng.integer(2, 40);
            if (stubborn > 0) {
                --stubborn;
                Command c = done;
                c.goal = ep.senses().goal;
                c.say.clear();
                return format(c);
            }
            Command c = right;
            if (rng.chance(0.05)) { // a random mistake
                c.act = static_cast<Act>(rng.integer(0, 4));
                c.side = c.act == Act::avoid || c.act == Act::back ? (rng.chance(0.5) ? 'l' : 'r') : char{0};
                c.speed = static_cast<Speed>(rng.integer(1, 4));
                c.say.clear();
            }
            done = c;
            return format(c);
        };
        e.run(policy, [&](const std::string& in, const std::string&) {
            if (lines >= o.n || often) return;
            const std::string line = in + " " + label;
            if (!seen.insert(line).second) return;
            if (const auto why = problem_with(line); !why.empty()) { std::cerr << "BUG: " << why << ": " << line << '\n'; std::exit(1); }
            out << line << '\n';
            ++lines;
        });
    }
    out.close();
    std::printf("%d lines from %d runs -> %s\n", lines, runs, o.out.c_str());
    return check_file(o.out) ? 0 : 1;
}

int make_data(const Options& o) {
    std::ofstream out(o.out, std::ios::binary);
    if (!out) { std::cerr << "cannot write " << o.out << '\n'; return 1; }
    const std::uint64_t seed = o.seed.value_or(1);
    Rng rng(seed ^ 0xda7aULL);
    std::vector<const Scenario*> train;
    for (const auto& s : SCENARIOS) if (s.in_training) train.push_back(&s);
    std::unordered_set<std::string> seen;
    std::array<int, DROP_STEPS + 1> drops{};
    int lines = 0, runs = 0;
    const Episode::Policy teach = policy_named("teacher");
    while (lines < o.n) {
        // Data runs always have the top seed bit set and evaluation runs never do, so they share no room.
        const Scenario& sc = *train[static_cast<std::size_t>(rng.integer(0, static_cast<int>(train.size()) - 1))];
        Episode e(sc, rng.next() | (1ULL << 63));
        ++runs;
        std::string label;
        const auto policy = [&](const std::string& in, const Episode& ep) {
            label = teach(in, ep);
            // Now and then do something else, so the data also shows how to get out of trouble.
            if (!rng.chance(0.06)) return label;
            Command c = *parse(label);
            c.act = static_cast<Act>(rng.integer(0, 4));
            c.side = c.act == Act::avoid || c.act == Act::back ? (rng.chance(0.5) ? 'l' : 'r') : char{0};
            c.speed = static_cast<Speed>(rng.integer(1, 4));
            c.say.clear();
            return format(c);
        };
        e.run(policy, [&](const std::string& in, const std::string&) {
            if (lines >= o.n) return;
            const Command c = *parse(label);
            if (c.act == Act::go && c.say.empty() && !rng.chance(0.2)) return; // plain driving is most of life
            const std::string line = in + " " + label;
            if (!seen.insert(line).second) return;
            if (const auto why = problem_with(line); !why.empty()) { std::cerr << "BUG: " << why << ": " << line << '\n'; std::exit(1); }
            out << line << '\n';
            ++drops[static_cast<std::size_t>(e.last_drop())];
            ++lines;
        });
    }
    out.close();
    std::printf("%d lines from %d runs -> %s\nlines that dropped something to fit:", lines, runs, o.out.c_str());
    for (std::size_t k = 1; k < drops.size(); ++k) if (drops[k]) std::printf(" step%zu=%d", k, drops[k]);
    std::printf("\n");
    return check_file(o.out) ? 0 : 1;
}

int demo(const Options& o) {
    const auto sc = std::find_if(SCENARIOS.begin(), SCENARIOS.end(), [&](const Scenario& s) { return s.name == o.scenario; });
    const auto policy = policy_named(o.policy);
    if (sc == SCENARIOS.end() || !policy) { std::cerr << "unknown scenario or policy\n"; return 1; }
    Episode e(*sc, o.seed.value_or(1));
    std::ofstream csv;
    if (!o.csv.empty()) {
        csv.open(o.csv);
        std::ofstream map(o.csv + ".map"); // # wall, B box, ~ patch, letters = goals
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                const Tile t{x, y};
                char ch = e.world().is_wall(t) ? '#' : e.world().box[index(t)] ? 'B' : e.world().patch[index(t)] ? '~' : '.';
                for (std::size_t g = 0; g < GOALS.size(); ++g) if (tile_at(e.world().goals[g]) == t) ch = static_cast<char>('0' + g);
                map << ch;
            }
            map << '\n';
        }
    }
    const Result r = e.run(policy, [](const std::string& in, const std::string& out) { std::cout << in << ' ' << out << '\n'; }, csv.is_open() ? &csv : nullptr);
    std::printf("success=%d hits=%d bumped=%d time=%.1f s distance=%.1f m\n", r.success, r.hits, r.bumped, r.time, r.distance);
    return 0;
}

int self_test(const Options& o) {
    int failed = 0;
    const auto expect = [&](bool ok, const std::string& what) { if (!ok) { ++failed; std::cerr << "FAILED: " << what << '\n'; } };

    // Every command survives format -> parse, broken ones are refused.
    for (std::size_t a = 0; a < ACT_NAMES.size(); ++a)
        for (std::size_t s = 0; s < SPEED_NAMES.size(); ++s)
            for (const auto g : GOALS)
                for (const auto p : phrase::fixed) {
                    const Act act = static_cast<Act>(a);
                    const Command c{act, act == Act::avoid || act == Act::back ? 'l' : char{0}, static_cast<Speed>(s), std::string(g), std::string(p)};
                    const auto back = parse(format(c));
                    expect(back && format(*back) == format(c), format(c));
                    expect(format(c).size() <= longest_output(), "output longer than its budget");
                }
    for (const char* bad : {"", "[nav]", "[nav] do=fly spd=slow goal=door [end]", "[nav] do=go spd=slow goal=door", "[nav] do=avoid spd=slow goal=door [end]",
                            "[nav] do=go side=l spd=slow goal=door [end]", "[nav] do=go spd=warp goal=door [end]", "[nav] do=go spd=slow goal=moon [end]",
                            "[nav] do=go spd=slow goal=door [say]  [end] x", "[nav] do=go spd=slow goal=door [say] [nav] [end]", "[nav] do=go spd=slow goal=door [end] [end]"})
        expect(!parse(bad), std::string("accepted: ") + bad);

    // The 256 limit holds for any sensor values and any history, however silly.
    Rng rng(42);
    int fullest = 0;
    for (int k = 0; k < 5 * o.n; ++k) {
        Senses s;
        History h;
        const int objects = rng.integer(0, 12);
        for (int i = 0; i < objects; ++i) s.seen.push_back({rng.chance(0.5) ? 'p' : 'b', rng.range(-5, 5000), rng.range(-9, 9)});
        s.camera = rng.chance(0.9);
        s.front = rng.range(-1, 200); s.left = rng.range(0, 200); s.right = rng.range(0, 200); s.rear = rng.range(0, 200);
        s.hit = rng.chance(0.5); s.slip = rng.chance(0.5); s.stall_left = rng.chance(0.5); s.stall_right = rng.chance(0.5);
        s.odo = rng.range(0, 1000); s.battery = rng.integer(-50, 500);
        s.goal = GOALS[static_cast<std::size_t>(rng.integer(0, 5))]; s.goal_dist = rng.range(0, 1e6); s.goal_bearing = rng.range(-9, 9);
        const int talk = rng.integer(0, 120);
        for (int i = 0; i < talk; ++i) s.heard += static_cast<char>(rng.integer(1, 255));
        const int events = rng.integer(0, 300);
        static const std::array<std::string, 4> words{"blk", "stall", "hit", "noroute"};
        for (int i = 0; i < events; ++i) {
            if (rng.chance(0.4)) h.action(static_cast<Act>(rng.integer(0, 5)), 'l');
            else if (rng.chance(0.2)) h.person_met(0);
            else h.event(words[static_cast<std::size_t>(rng.integer(0, 3))], 0);
        }
        if (rng.chance(0.7)) h.was = Seen{'p', rng.range(0, 1e5), rng.range(-9, 9)};
        int drop = 0;
        const std::string in = build_input(s, h, &drop);
        fullest = std::max(fullest, drop);
        expect(in.size() <= input_budget() && allowed_text(in), "input too long or bad letters: " + in);
        const std::string answer = state_machine(in);
        expect(parse(answer).has_value(), "state machine wrote nonsense: " + answer);
        expect(problem_with(in + " " + answer).empty(), "bad line: " + in + " " + answer);
        if (failed > 10) break;
    }
    // Same seed, same run. Rubbish answers stop the robot instead of moving it.
    const auto fsm = policy_named("fsm");
    const auto once = [&](std::uint64_t seed) {
        std::string all;
        Episode e(SCENARIOS[9], seed);
        e.run(fsm, [&](const std::string& i, const std::string& a) { all += i + a; });
        return all;
    };
    expect(once(5) == once(5), "same seed gave a different run");
    const Row junk = run_scenario(SCENARIOS[0], [](const std::string&, const Episode&) { return std::string("[nav] do=gogo"); }, 3, 1);
    expect(junk.sum.distance < 0.5 && junk.sum.malformed == junk.sum.decisions, "robot moved on rubbish output");
    std::printf("input budget %zu + answer up to %zu; deepest drop step used by the fuzz test: %d of %d\n%s\n", input_budget(), longest_output(), fullest,
                DROP_STEPS, failed ? "TESTS FAILED" : "all tests passed");
    return failed ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::vector<std::string> args(argv + 1, argv + argc);
    const std::string mode = args.empty() ? "" : args[0];
    Options o;
    for (std::size_t i = 1; i + 1 < args.size(); i += 2) {
        const std::string &key = args[i], &value = args[i + 1];
        if (key == "--n") o.n = std::atoi(value.c_str());
        else if (key == "--runs") o.runs = std::atoi(value.c_str());
        else if (key == "--seed") o.seed = std::strtoull(value.c_str(), nullptr, 10);
        else if (key == "--out") o.out = value;
        else if (key == "--policy") o.policy = value;
        else if (key == "--scenario") o.scenario = value;
        else if (key == "--csv") o.csv = value;
        else { std::cerr << "unknown option " << key << '\n'; return 1; }
    }
    if (mode == "data") return make_data(o);
    if (mode == "rich") return make_rich_data(o);
    if (mode == "check") return check_file(o.out) ? 0 : 1;
    if (mode == "demo") return demo(o);
    if (mode == "test") return self_test(o);
    if (mode == "eval") {
        const auto policy = policy_named(o.policy);
        if (!policy) { std::cerr << "unknown policy " << o.policy << '\n'; return 1; }
        std::printf("policy: %s\n", o.policy.c_str());
        evaluate_policy(policy, o.runs, o.seed.value_or(1000000));
        return 0;
    }
    std::cerr << "usage: ./sim data|check|eval|demo|test  (options are listed at the top of sim.cpp)\n";
    return 1;
}
