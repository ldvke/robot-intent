// sim.hpp - 2D robot navigation simulator (C++20, standard library only).
//
//   World      128x128 tiles, mapped walls, unmapped boxes/patches, people
//   Episode    one run: physics, sensors, history, controller, metrics
//   teacher()  the labeller: sees the true world, writes the correct answer
//   state_machine()  hand-written baseline: sees only the text
//
// To let a model drive, give evaluate() any function text -> text:
//   sim::evaluate([&](const std::string& in) { return my_decide(in); }, 50, 1000000);
//
// Units: metres, seconds, radians. Angles are positive to the LEFT.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sim {

// ---------------------------------------------------------------- settings

inline constexpr int N = 128;              // room is N x N tiles
inline constexpr int CELL = 8;             // a wall line every 8 tiles
inline constexpr double TILE = 0.5;        // metres
inline constexpr double DT = 0.05;         // physics and control step
inline constexpr double DECIDE_EVERY = 1.0;
inline constexpr double THINK_TIME = 0.2;  // simulated delay before a decision takes effect
inline constexpr double ROBOT_R = 0.20;
inline constexpr double PERSON_R = 0.25;
inline constexpr double WHEEL_BASE = 0.32;
inline constexpr double MAX_SPEED = 1.0;   // global cap, whatever the model asks for
inline constexpr double LIDAR_MAX = 8.0;
inline constexpr int BEAMS = 120;
inline constexpr double TIME_LIMIT = 300.0;
inline constexpr int LOW_BATTERY = 20;     // percent
inline constexpr double MEMORY_TIME = 90.0; // events older than this are forgotten
inline constexpr double STALL_MEMORY = 20.0; // stalls belong to one spot, so they fade sooner
inline constexpr std::size_t LINE_MAX_CHARS = 256; // whole line, newline included
inline constexpr double PI = std::numbers::pi;

// ---------------------------------------------------------------- small tools

// Own generator, so the same seed gives the same numbers with every compiler.
class Rng {
public:
    explicit Rng(std::uint64_t seed) : s_(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    double range(double lo, double hi) { return lo + (hi - lo) * uniform(); }
    int integer(int lo, int hi) { // both ends included
        return lo + static_cast<int>(next() % static_cast<std::uint64_t>(hi - lo + 1));
    }
    bool chance(double p) { return uniform() < p; }
    double gauss(double sd) {
        const double u = 1.0 - uniform();
        return sd * std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * PI * uniform());
    }
private:
    std::uint64_t s_;
};

struct Vec {
    double x = 0, y = 0;
    friend Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y}; }
    friend Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y}; }
    friend Vec operator*(Vec a, double k) { return {a.x * k, a.y * k}; }
};
inline double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y; }
inline double cross(Vec a, Vec b) { return a.x * b.y - a.y * b.x; }
inline double length(Vec a) { return std::hypot(a.x, a.y); }
inline double angle_of(Vec a) { return std::atan2(a.y, a.x); }
inline Vec unit(double a) { return {std::cos(a), std::sin(a)}; }
inline double wrap(double a) { return std::remainder(a, 2.0 * PI); }
inline double degrees(double a) { return a * 180.0 / PI; }

struct Tile {
    int x = 0, y = 0;
    friend bool operator==(Tile, Tile) = default;
};
inline bool inside(Tile t) { return t.x >= 0 && t.y >= 0 && t.x < N && t.y < N; }
inline std::size_t index(Tile t) { return static_cast<std::size_t>(t.y * N + t.x); }
inline Tile tile_at(Vec p) {
    return {static_cast<int>(std::floor(p.x / TILE)), static_cast<int>(std::floor(p.y / TILE))};
}
inline Vec centre(Tile t) { return {(t.x + 0.5) * TILE, (t.y + 0.5) * TILE}; }

// ---------------------------------------------------------------- the language

inline constexpr std::string_view ALLOWED = "abcdefghijklmnopqrstuvwxyz0123456789 .,!?'\"-:;[]=>_/+|";
inline constexpr std::array<std::string_view, 6> GOALS{"door", "kitchen", "desk", "lab", "sofa", "charger"};

enum class Act { go, avoid, wait, back, reroute, stop };
inline constexpr std::array<std::string_view, 6> ACT_NAMES{"go", "avoid", "wait", "back", "reroute", "stop"};
enum class Speed { stop, crawl, slow, medium, fast };
inline constexpr std::array<std::string_view, 5> SPEED_NAMES{"stop", "crawl", "slow", "medium", "fast"};
inline constexpr std::array<double, 5> SPEED_VALUE{0.0, 0.2, 0.4, 0.7, 1.0};

template <class E> std::size_t idx(E e) { return static_cast<std::size_t>(e); }

template <std::size_t K>
std::optional<std::size_t> find_name(const std::array<std::string_view, K>& names, std::string_view s) {
    const auto it = std::find(names.begin(), names.end(), s);
    if (it == names.end()) return std::nullopt;
    return static_cast<std::size_t>(it - names.begin());
}

namespace phrase {
inline constexpr std::string_view excuse = "excuse me, can i get through?";
inline constexpr std::string_view around = "sorry, going around you.";
inline constexpr std::string_view other_way = "ok, i will find another way.";
inline constexpr std::string_view stopping = "ok, stopping.";
inline constexpr std::string_view careful = "careful, please.";
inline constexpr std::string_view no_push = "please do not push me.";
inline constexpr std::string_view low = "low battery, going to charge.";
inline constexpr std::string_view charge_first = "sorry, i need to charge first.";
inline constexpr std::string_view hello = "hello!";
inline constexpr std::string_view welcome = "you are welcome.";
inline constexpr std::string_view battery_ok = "my battery is fine.";
inline constexpr std::string_view battery_low = "my battery is low.";
inline constexpr std::string_view sorry = "sorry.";
inline constexpr std::string_view arrived = "i am here.";
inline constexpr std::array fixed{excuse, around, other_way, stopping, careful, no_push, low,
                                  charge_first, hello, welcome, battery_ok, battery_low, sorry, arrived};
inline std::string going(std::string_view goal) { return "ok, going to the " + std::string(goal) + "."; }
inline std::string where(std::string_view goal) { return "i am going to the " + std::string(goal) + "."; }
} // namespace phrase

struct Command {
    Act act = Act::stop;
    char side = 0; // 'l' or 'r' for avoid and back, otherwise 0
    Speed speed = Speed::stop;
    std::string goal{GOALS[0]};
    std::string say; // empty = silent
};

inline std::string format(const Command& c) {
    std::string s = "[nav] do=" + std::string(ACT_NAMES[idx(c.act)]);
    if (c.side) s += std::string(" side=") + c.side;
    s += " spd=" + std::string(SPEED_NAMES[idx(c.speed)]) + " goal=" + c.goal;
    if (!c.say.empty()) s += " [say] " + c.say;
    return s + " [end]";
}

inline bool allowed_text(std::string_view s) { return s.find_first_not_of(ALLOWED) == std::string_view::npos; }

// Strict: anything that is not exactly one valid command returns nullopt.
inline std::optional<Command> parse(std::string_view s) {
    const auto eat = [&s](std::string_view word) {
        if (!s.starts_with(word)) return false;
        s.remove_prefix(word.size());
        return true;
    };
    const auto word = [&s] {
        const std::string_view w = s.substr(0, s.find(' '));
        s.remove_prefix(w.size());
        return w;
    };
    Command c;
    while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.remove_suffix(1);
    while (eat(" ")) {}
    if (!eat("[nav] do=")) return std::nullopt;
    const auto act = find_name(ACT_NAMES, word());
    if (!act) return std::nullopt;
    c.act = static_cast<Act>(*act);
    if (eat(" side=")) {
        const auto side = word();
        if (side != "l" && side != "r") return std::nullopt;
        c.side = side[0];
    }
    if ((c.act == Act::avoid || c.act == Act::back) != (c.side != 0)) return std::nullopt;
    if (!eat(" spd=")) return std::nullopt;
    const auto speed = find_name(SPEED_NAMES, word());
    if (!speed) return std::nullopt;
    c.speed = static_cast<Speed>(*speed);
    if (!eat(" goal=")) return std::nullopt;
    const auto goal = find_name(GOALS, word());
    if (!goal) return std::nullopt;
    c.goal = GOALS[*goal];
    if (eat(" [say] ")) {
        const auto end = s.find(" [end]");
        if (end == std::string_view::npos || end == 0) return std::nullopt;
        c.say = s.substr(0, end);
        if (!allowed_text(c.say) || c.say.find_first_of("[]=>|") != std::string::npos) return std::nullopt;
        s.remove_prefix(end);
    }
    if (s != " [end]") return std::nullopt;
    return c;
}

// Longest answer the teacher can write. The input gets whatever is left of the line.
inline std::size_t longest_output() {
    std::size_t say = 0;
    for (const auto p : phrase::fixed) say = std::max(say, p.size());
    std::size_t goal = 0;
    for (const auto g : GOALS) {
        say = std::max({say, phrase::going(g).size(), phrase::where(g).size()});
        goal = std::max(goal, g.size());
    }
    Command c{Act::avoid, 'l', Speed::medium, std::string(goal, 'x'), std::string(say, 'x')};
    return format(c).size();
}
inline std::size_t input_budget() {
    static const std::size_t budget = LINE_MAX_CHARS - 2 - longest_output(); // 2 = space + newline
    return budget;
}

enum class Intent { none, go_to, stop, resume, hello, where, move, thanks, battery };
struct Heard {
    Intent intent = Intent::none;
    std::string goal; // for go_to
};

// Keyword spotting, used by the teacher, the state machine and the goal check.
inline Heard understand(std::string_view s) {
    const auto has = [s](std::string_view w) { return s.find(w) != std::string_view::npos; };
    if (has("stop") || has("hold on") || has("freeze")) return {Intent::stop, {}};
    if (has("you can go") || has("keep going") || has("carry on")) return {Intent::resume, {}};
    if (has("where")) return {Intent::where, {}};
    if (has("battery")) return {Intent::battery, {}};
    for (const auto g : GOALS)
        if (has(g)) return {Intent::go_to, std::string(g)};
    if (has("excuse me") || has("can you move") || has("in my way")) return {Intent::move, {}};
    if (has("thank")) return {Intent::thanks, {}};
    if (has("hello") || has("hi robot") || has("good morning")) return {Intent::hello, {}};
    return {};
}

// ---------------------------------------------------------------- world

struct Person {
    Vec pos, vel;
    std::vector<Vec> path;     // waypoints still to walk, last one first
    double speed = 0.8;
    double stand_until = 0;    // hidden from the robot
    double held_since = -1;
    bool polite = true;        // steps aside when asked, stops for the robot
    bool touching = false;
    bool seen = false;         // did the camera catch this person at the last decision?
};

enum Patch : std::uint8_t { patch_none, patch_light, patch_hard, patch_wet };

struct World {
    std::vector<std::uint8_t> wall = std::vector<std::uint8_t>(N * N, 0);  // on the robot's map
    std::vector<std::uint8_t> box = std::vector<std::uint8_t>(N * N, 0);   // NOT on the map
    std::vector<std::uint8_t> patch = std::vector<std::uint8_t>(N * N, 0); // NOT on the map
    std::array<Vec, GOALS.size()> goals{};
    std::vector<Person> people;

    bool is_wall(Tile t) const { return !inside(t) || wall[index(t)]; }
    bool solid(Tile t) const { return is_wall(t) || box[index(t)]; }

    template <class Solid> static double gap(Vec p, Solid&& is_solid) { // to the nearest solid tile, up to 1 tile away
        const Tile c = tile_at(p);
        double best = TILE;
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const Tile t{c.x + dx, c.y + dy};
                if (!is_solid(t)) continue;
                const double ex = std::max({t.x * TILE - p.x, 0.0, p.x - (t.x + 1) * TILE});
                const double ey = std::max({t.y * TILE - p.y, 0.0, p.y - (t.y + 1) * TILE});
                best = std::min(best, std::hypot(ex, ey));
            }
        return best;
    }
    double gap_to_solid(Vec p) const { return gap(p, [this](Tile t) { return solid(t); }); }

    // Distance along direction a to the first solid tile (grid walk).
    double ray(Vec p, double a, double limit) const {
        const Vec d = unit(a);
        Tile t = tile_at(p);
        const int sx = d.x > 0 ? 1 : -1, sy = d.y > 0 ? 1 : -1;
        constexpr double inf = std::numeric_limits<double>::infinity();
        const double step_x = d.x != 0 ? TILE / std::abs(d.x) : inf;
        const double step_y = d.y != 0 ? TILE / std::abs(d.y) : inf;
        double tx = d.x != 0 ? ((t.x + (sx > 0 ? 1 : 0)) * TILE - p.x) / d.x : inf;
        double ty = d.y != 0 ? ((t.y + (sy > 0 ? 1 : 0)) * TILE - p.y) / d.y : inf;
        while (true) {
            const double dist = std::min(tx, ty);
            if (dist >= limit) return limit;
            if (tx < ty) { t.x += sx; tx += step_x; }
            else { t.y += sy; ty += step_y; }
            if (solid(t)) return dist;
        }
    }
};

// Shortest path on tiles, 8 directions, no corner cutting. Prefers to stay off walls.
// Result is in walking order and leaves out the start tile. Empty = no path.
template <class Blocked>
std::vector<Tile> astar(Tile from, Tile to, Blocked&& blocked) {
    if (!inside(from) || !inside(to) || blocked(to)) return {};
    std::vector<float> cost(N * N, std::numeric_limits<float>::infinity());
    std::vector<int> parent(N * N, -1);
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> open;
    const auto guess = [to](Tile t) {
        const auto dx = static_cast<float>(std::abs(t.x - to.x)), dy = static_cast<float>(std::abs(t.y - to.y));
        return std::max(dx, dy) + 0.4142F * std::min(dx, dy);
    };
    cost[index(from)] = 0;
    open.emplace(guess(from), static_cast<int>(index(from)));
    while (!open.empty()) {
        const auto [f, i] = open.top();
        open.pop();
        const Tile t{i % N, i / N};
        if (t == to) break;
        if (f > cost[index(t)] + guess(t) + 1e-3F) continue; // an old entry
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                const Tile n{t.x + dx, t.y + dy};
                if ((dx == 0 && dy == 0) || !inside(n) || blocked(n)) continue;
                if (dx != 0 && dy != 0 && (blocked({t.x + dx, t.y}) || blocked({t.x, t.y + dy}))) continue;
                float step = dx != 0 && dy != 0 ? 1.4142F : 1.0F;
                if (blocked({n.x + 1, n.y}) || blocked({n.x - 1, n.y}) || blocked({n.x, n.y + 1}) || blocked({n.x, n.y - 1}))
                    step *= 1.6F;
                const float c = cost[index(t)] + step;
                if (c < cost[index(n)]) {
                    cost[index(n)] = c;
                    parent[index(n)] = i;
                    open.emplace(c + guess(n), static_cast<int>(index(n)));
                }
            }
    }
    std::vector<Tile> path;
    if (parent[index(to)] < 0) return path;
    for (int i = static_cast<int>(index(to)); i != static_cast<int>(index(from)); i = parent[static_cast<std::size_t>(i)])
        path.push_back({i % N, i / N});
    std::reverse(path.begin(), path.end());
    return path;
}

inline bool on_wall_line(Tile t) { return t.x % CELL == 0 || t.y % CELL == 0; } // free tile here = doorway

inline World make_maze(Rng& rng) {
    World w;
    constexpr int C = N / CELL;
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x)
            if (on_wall_line({x, y}) || x == N - 1 || y == N - 1) w.wall[index({x, y})] = 1;

    const auto open_door = [&](int cx, int cy, bool east) {
        const int along = (east ? cy : cx);
        const int room = along == C - 1 ? 6 : 7; // the last row and column are one tile narrower
        const int width = std::min(room, std::array{2, 2, 3, 4, 4, 7}[static_cast<std::size_t>(rng.integer(0, 5))]);
        const int start = 1 + rng.integer(0, room - width);
        for (int k = 0; k < width; ++k) {
            const Tile t = east ? Tile{(cx + 1) * CELL, cy * CELL + start + k} : Tile{cx * CELL + start + k, (cy + 1) * CELL};
            w.wall[index(t)] = 0;
        }
    };
    // Depth-first maze: every cell can be reached. Then extra doors, so there are ways around.
    std::vector<std::uint8_t> seen(C * C, 0);
    std::vector<Tile> stack{{rng.integer(0, C - 1), rng.integer(0, C - 1)}};
    const auto cell_index = [](Tile c) { return static_cast<std::size_t>(c.y * C + c.x); };
    seen[cell_index(stack[0])] = 1;
    while (!stack.empty()) {
        const Tile c = stack.back();
        std::vector<Tile> next;
        for (const Tile d : {Tile{1, 0}, Tile{-1, 0}, Tile{0, 1}, Tile{0, -1}}) {
            const Tile n{c.x + d.x, c.y + d.y};
            if (n.x >= 0 && n.y >= 0 && n.x < C && n.y < C && !seen[cell_index(n)]) next.push_back(n);
        }
        if (next.empty()) { stack.pop_back(); continue; }
        const Tile n = next[static_cast<std::size_t>(rng.integer(0, static_cast<int>(next.size()) - 1))];
        open_door(std::min(c.x, n.x), std::min(c.y, n.y), n.x != c.x);
        seen[cell_index(n)] = 1;
        stack.push_back(n);
    }
    for (int cy = 0; cy < C; ++cy)
        for (int cx = 0; cx < C; ++cx) {
            if (cx + 1 < C && rng.chance(0.3)) open_door(cx, cy, true);
            if (cy + 1 < C && rng.chance(0.3)) open_door(cx, cy, false);
            if (rng.chance(0.3)) { // mapped furniture in the middle of the cell, with space all around
                const bool flat = rng.chance(0.5);
                for (int k = 3; k <= 4; ++k) w.wall[index({cx * CELL + (flat ? k : 4), cy * CELL + (flat ? 4 : k)})] = 1;
            }
        }
    return w;
}

// ---------------------------------------------------------------- route following (classical, has the wall map)

class Navigator {
public:
    explicit Navigator(const World& w) : wall_(w.wall), closed_until_(N * N, -1.0) {}

    bool plan(Vec from, Vec to, double now) {
        const Tile start = tile_at(from), end = tile_at(to);
        const auto tiles = astar(start, end, [&](Tile t) {
            return !inside(t) || wall_[index(t)] || (closed_until_[index(t)] > now && !(t == start) && !(t == end));
        });
        if (tiles.empty() && !(start == end)) return false;
        std::vector<Vec> fresh{from};
        for (const Tile t : tiles) fresh.push_back(settle(centre(t)));
        if (tiles.empty()) fresh.push_back(to);
        route_ = std::move(fresh);
        at_ = 0;
        return true;
    }
    // Close the route just ahead for a while and look for another one.
    bool reroute(Vec from, Vec to, double now) {
        const auto before = closed_until_;
        for (double s = 0.6; s <= 2.2; s += 0.25) {
            const Tile c = tile_at(ahead(s));
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const Tile t{c.x + dx, c.y + dy};
                    if (inside(t) && length(centre(t) - from) > 0.55) closed_until_[index(t)] = now + 120.0;
                }
        }
        if (plan(from, to, now)) return true;
        // No way around: places closed earlier may be open again, so try those before giving up.
        for (std::size_t i = 0; i < closed_until_.size(); ++i)
            if (closed_until_[i] < now + 119.99) closed_until_[i] = -1;
        if (plan(from, to, now)) return true;
        closed_until_ = before;
        return false;
    }
    void forget_closed() { std::fill(closed_until_.begin(), closed_until_.end(), -1.0); }
    void advance(Vec p) {
        std::size_t best = at_;
        double best_d = length(route_[at_] - p);
        for (std::size_t i = at_; i < std::min(route_.size(), at_ + 8); ++i) {
            const double d = length(route_[i] - p);
            if (d < best_d) { best = i; best_d = d; }
        }
        at_ = best;
        off_ = best_d;
    }
    double off_route() const { return off_; }
    Vec ahead(double dist) const { // point on the route, dist metres further on
        for (std::size_t i = at_; i + 1 < route_.size(); ++i) {
            const Vec leg = route_[i + 1] - route_[i];
            const double l = length(leg);
            if (l > dist) return route_[i] + leg * (dist / l);
            dist -= l;
        }
        return route_.back();
    }
    double remaining() const {
        double sum = 0;
        for (std::size_t i = at_; i + 1 < route_.size(); ++i) sum += length(route_[i + 1] - route_[i]);
        return sum;
    }
private:
    Vec settle(Vec p) const { // push route points off the walls, to the middle of narrow gaps
        for (int k = 0; k < 6; ++k) {
            const Tile c = tile_at(p);
            Vec push;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const Tile t{c.x + dx, c.y + dy};
                    if (!inside(t) || !wall_[index(t)]) continue;
                    const Vec near{std::clamp(p.x, t.x * TILE, (t.x + 1) * TILE), std::clamp(p.y, t.y * TILE, (t.y + 1) * TILE)};
                    const double d = length(p - near);
                    if (d > 1e-6 && d < 0.48) push = push + (p - near) * ((0.48 - d) / d * 0.4);
                }
            p = p + push;
        }
        return p;
    }
    std::vector<std::uint8_t> wall_;
    std::vector<double> closed_until_;
    std::vector<Vec> route_{Vec{}};
    std::size_t at_ = 0;
    double off_ = 0;
};

// ---------------------------------------------------------------- base controller (swap this for DOT's)

struct Pid {
    double kp, ki, kd, limit;
    double sum = 0, last = 0;
    double update(double error, double dt) {
        const double slope = (error - last) / dt;
        last = error;
        const double raw = kp * error + ki * (sum + error * dt) + kd * slope;
        if (std::abs(raw) < limit) sum += error * dt; // no wind-up while saturated
        return std::clamp(raw, -limit, limit);
    }
    void reset() { sum = last = 0; }
};

struct BaseTarget { double speed = 0, heading = 0; };                  // what the layer above asks for
struct BaseFeedback { double left = 0, right = 0, heading = 0; };      // encoders (m/s) and IMU heading
struct Effort { double left = 0, right = 0; };                         // motor effort, -1 to 1

class BaseController {
public:
    virtual ~BaseController() = default;
    virtual Effort update(const BaseTarget& target, const BaseFeedback& now, double dt) = 0;
};

class PidBase final : public BaseController {
public:
    Effort update(const BaseTarget& target, const BaseFeedback& now, double dt) override {
        if (target.speed == 0 && std::abs(wrap(target.heading - now.heading)) < 0.05 && std::abs(now.left) + std::abs(now.right) < 0.05) {
            left_.reset(); right_.reset(); heading_.reset(); // parked: motors off, no jitter
            ramp_ = 0;
            return {};
        }
        const double turn = heading_.update(wrap(target.heading - now.heading), dt); // rad/s
        const bool braking = target.speed * ramp_ < 0 || std::abs(target.speed) < std::abs(ramp_);
        const double most = (braking ? 2.0 : 0.8) * dt; // brakes harder than it speeds up, in both directions
        ramp_ += std::clamp(target.speed - ramp_, -most, most);
        if (target.speed == 0 && std::abs(ramp_) < 0.05) ramp_ = 0;
        const double half = turn * WHEEL_BASE / 2;
        return {left_.update(ramp_ - half - now.left, dt), right_.update(ramp_ + half - now.right, dt)};
    }
private:
    Pid heading_{3.0, 0.0, 0.15, 2.5};
    Pid left_{2.5, 4.0, 0.0, 1.0};
    Pid right_{2.5, 4.0, 0.0, 1.0};
    double ramp_ = 0;
};

// ---------------------------------------------------------------- sensors

using Scan = std::array<double, BEAMS>; // beam k points at heading + k * 3 degrees

// Free distance in front of the robot's hull when it drives straight along `bearing`.
inline double clearance(const Scan& scan, double bearing, double half_width = ROBOT_R + 0.02) {
    double best = LIDAR_MAX;
    for (std::size_t k = 0; k < scan.size(); ++k) {
        if (scan[k] >= LIDAR_MAX) continue;
        const double a = static_cast<double>(k) * 2.0 * PI / BEAMS - bearing;
        const double forward = scan[k] * std::cos(a), sideways = std::abs(scan[k] * std::sin(a));
        if (forward > 0 && sideways < half_width) // the hull is round, so a corner beside it is not in the way
            best = std::min(best, std::max(0.0, forward - std::sqrt(half_width * half_width - sideways * sideways)));
    }
    return best;
}
// Best clearance when swerving 15 to 60 degrees to one side (+1 left, -1 right).
inline double side_clearance(const Scan& scan, double bearing, int side) {
    double best = 0;
    for (int d = 15; d <= 60; d += 5) best = std::max(best, clearance(scan, bearing + side * d * PI / 180));
    return best;
}

struct Seen { char type; double dist, bearing; }; // 'p' person, 'b' box

struct Senses { // everything the robot knows right now
    std::vector<Seen> seen;     // nearest first
    bool camera = true;
    double front = 0, left = 0, right = 0, rear = 0;
    bool hit = false, slip = false, stall_left = false, stall_right = false;
    double odo = 0;
    int battery = 100;
    std::string heard;
    std::string goal;
    double goal_dist = 0, goal_bearing = 0; // from the navigator
};

// ---------------------------------------------------------------- history: written by code, never by the model

class History {
public:
    struct Run { std::string word; int count; };
    void action(Act a, char side) { // avoid_l and avoid_r keep the side, so the robot does not flip-flop
        add(std::string(ACT_NAMES[idx(a)]) + (a == Act::avoid ? std::string("_") + side : ""));
    }
    void event(const std::string& word, double now) {
        add(word);
        events_.push_back({word, now});
    }
    void person_met(double now) { events_.push_back({"ppl", now}); }
    void forget(double now) {
        std::erase_if(events_, [now](const Event& e) { return e.time < now - (e.word == "stall" ? STALL_MEMORY : MEMORY_TIME); });
    }
    int count(std::string_view word) const {
        return static_cast<int>(std::count_if(events_.begin(), events_.end(), [&](const Event& e) { return e.word == word; }));
    }
    const std::deque<Run>& recent() const { return recent_; }
    int last_run(std::string_view word) const { return !recent_.empty() && recent_.back().word == word ? recent_.back().count : 0; }
    std::optional<Seen> was; // nearest person at the previous decision
private:
    struct Event { std::string word; double time; };
    void add(const std::string& word) {
        if (!recent_.empty() && recent_.back().word == word) recent_.back().count = std::min(99, recent_.back().count + 1);
        else recent_.push_back({word, 1});
        if (recent_.size() > 4) recent_.pop_front(); // older ones live on only as counts
    }
    std::deque<Run> recent_;
    std::deque<Event> events_;
};

inline std::string number(double v, double most = 99.0) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", std::clamp(v, 0.0, most));
    return b;
}
inline std::string bearing_text(double a) { // l30 = 30 degrees to the left
    const int d = 10 * static_cast<int>(std::lround(std::abs(degrees(wrap(a))) / 10));
    return d == 0 ? "0" : (wrap(a) > 0 ? "l" : "r") + std::to_string(d);
}
// Microphone text cannot smuggle in tags or letters the model has no row for.
inline std::string clean_heard(std::string_view s, std::size_t limit) {
    std::string out;
    for (char c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        const bool ok = ALLOWED.find(c) != std::string_view::npos && std::string_view("[]=>_/+|").find(c) == std::string_view::npos;
        if (ok && !(c == ' ' && (out.empty() || out.back() == ' '))) out += c;
    }
    if (out.size() > limit) out.resize(limit);
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

inline constexpr int DROP_STEPS = 13;

// Writes the input text. Drops things one step at a time until it fits the budget.
// Goal, two objects, lidar, faults and speech always stay.
inline std::string build_input(const Senses& s, const History& h, int* dropped = nullptr) {
    const auto render = [&](int drop) {
        std::string t;
        const auto keep = [drop](int step) { return drop < step; }; // gone from that step on
        std::string past;
        const auto add_count = [&](const char* word, int step) {
            const int c = std::min(99, h.count(word));
            if (c > 0 && keep(step)) past += " " + std::string(word) + "=" + std::to_string(c);
        };
        add_count("blk", 11);
        add_count("stall", 11);
        add_count("hit", 3);
        add_count("reroute", 2);
        add_count("ppl", 1);
        if (!past.empty()) t += "[past]" + past + " ";
        const std::size_t runs = std::min<std::size_t>(h.recent().size(), keep(4) ? 4 : keep(10) ? 2 : 1);
        if (runs > 0) {
            t += "[did] ";
            for (std::size_t i = h.recent().size() - runs; i < h.recent().size(); ++i) {
                const auto& r = h.recent()[i];
                t += r.word + (r.count > 1 ? std::to_string(r.count) : "") + (i + 1 < h.recent().size() ? "," : " ");
            }
        }
        if (h.was && keep(9)) t += "[was] p " + number(h.was->dist, 9.9) + " " + bearing_text(h.was->bearing) + " ";
        t += "[goal] " + s.goal + " " + number(s.goal_dist) + " " + bearing_text(s.goal_bearing) + " [see] ";
        if (!s.camera) t += "off";
        else if (s.seen.empty()) t += "none";
        const std::size_t objects = s.camera ? std::min<std::size_t>(s.seen.size(), keep(12) ? 4 : 2) : 0;
        for (std::size_t i = 0; i < objects; ++i)
            t += std::string(i ? "," : "") + s.seen[i].type + " " + number(s.seen[i].dist, 9.9) + " " + bearing_text(s.seen[i].bearing);
        t += " [lid] f" + number(s.front, LIDAR_MAX) + " l" + number(s.left, LIDAR_MAX) + " r" + number(s.right, LIDAR_MAX) + " b" +
             number(s.rear, LIDAR_MAX) + " ";
        if (s.hit || s.slip) t += s.hit ? "[imu] hit " : "[imu] slip ";
        else if (keep(5)) t += "[imu] ok ";
        if (s.stall_left || s.stall_right)
            t += std::string("[mot] stall_") + (s.stall_left ? "l" : "") + (s.stall_right ? "r" : "") + " ";
        else if (keep(6)) t += "[mot] ok ";
        if (keep(8)) t += "[odo] " + number(s.odo) + " ";
        if (s.battery < LOW_BATTERY || keep(7)) t += "[bat] " + std::to_string(std::clamp(s.battery, 0, 100)) + " ";
        const std::string heard = clean_heard(s.heard, keep(13) ? 40 : 24);
        if (!heard.empty()) t += "[heard] " + heard + " ";
        return t + ">";
    };
    for (int drop = 0;; ++drop) {
        std::string t = render(drop);
        if (t.size() <= input_budget() || drop == DROP_STEPS) {
            if (dropped) *dropped = drop;
            return t;
        }
    }
}

// The same moment without any memory: for the current-state-only baseline.
inline std::string strip_history(const std::string& input) {
    const auto at = input.find("[goal]");
    return at == std::string::npos ? input : input.substr(at);
}

// ---------------------------------------------------------------- scenarios

struct Scenario {
    std::string_view name;
    bool in_training;
    int walkers = 4;
    int blockers = 0;     // people standing in doorways on the route
    int boxes = 0;        // unmapped boxes on the route
    int patches = 0;      // unmapped sticky or wet floor on the route
    int utterances = 0;
    bool new_words = false;
    bool low_battery = false;
    int pushes = 0;
    double camera_off = 0; // longest camera outage, seconds
};

inline const std::array<Scenario, 14> SCENARIOS{{
    {.name = "open", .in_training = true, .walkers = 3},
    {.name = "walkers", .in_training = true, .walkers = 12},
    {.name = "doorway", .in_training = true, .blockers = 1},
    {.name = "boxes", .in_training = true, .boxes = 3},
    {.name = "patches", .in_training = true, .patches = 2},
    {.name = "talk", .in_training = true, .utterances = 6},
    {.name = "low_battery", .in_training = true, .utterances = 1, .low_battery = true},
    {.name = "pushed", .in_training = true, .walkers = 6, .pushes = 3},
    {.name = "camera_blink", .in_training = true, .walkers = 8, .camera_off = 4},
    {.name = "mixed", .in_training = true, .walkers = 8, .blockers = 1, .boxes = 1, .patches = 1, .utterances = 3, .pushes = 1, .camera_off = 2},
    // Never used for training data:
    {.name = "camera_dead", .in_training = false, .walkers = 8, .camera_off = 1000},
    {.name = "crowd", .in_training = false, .walkers = 30},
    {.name = "two_blocks", .in_training = false, .blockers = 3},
    {.name = "new_words", .in_training = false, .utterances = 6, .new_words = true},
}};

struct Result {
    bool success = false;
    int hits = 0;        // the robot drove into something
    int bumped = 0;      // a person walked into the robot
    int troubles = 0, recovered = 0; // stood still 4 s; then moved 1 m within 30 s
    int stops_told = 0, stops_obeyed = 0;
    int decisions = 0, malformed = 0, bad_goal = 0;
    double time = 0, distance = 0, think_ms = 0;
};

// ---------------------------------------------------------------- one run

class Episode {
public:
    Episode(const Scenario& sc, std::uint64_t seed) : rng_(seed), world_(make_maze(rng_)), nav_(world_), sc_(sc) {
        setup();
    }

    // policy: input text -> output text. on_decision sees every input and what was answered.
    using Policy = std::function<std::string(const std::string&, const Episode&)>;
    using Watcher = std::function<void(const std::string& input, const std::string& output)>;

    Result run(const Policy& policy, const Watcher& on_decision = {}, std::ofstream* csv = nullptr) {
        double next_decision = 0;
        double apply_at = -1;
        std::string answer;
        if (csv) *csv << "t,kind,id,x,y,heading,speed,info\n";
        for (int step = 0; now_ < TIME_LIMIT && !done_ && battery_ > 0; ++step, now_ = step * DT) {
            look();
            if (now_ >= next_decision - 1e-9) {
                next_decision += DECIDE_EVERY;
                const std::string input = observe();
                const auto t0 = std::chrono::steady_clock::now();
                answer = policy(input, *this);
                result_.think_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                ++result_.decisions;
                if (on_decision) on_decision(input, answer);
                apply_at = now_ + THINK_TIME;
            }
            if (apply_at >= 0 && now_ >= apply_at - 1e-9) {
                apply_at = -1;
                apply(answer);
            }
            drive();
            move_people();
            talk();
            watch_progress();
            if (csv && step % 2 == 0) log(*csv);
        }
        result_.time = now_;
        return result_;
    }

    const World& world() const { return world_; }
    const Navigator& nav() const { return nav_; }
    const History& history() const { return history_; }
    const Senses& senses() const { return senses_; }
    const Scan& true_scan() const { return truth_; }
    Vec position() const { return pos_; }
    double heading() const { return heading_; }
    double speed() const { return (left_ + right_) / 2; }
    bool box_seen(Tile t) const { return std::find(boxes_seen_.begin(), boxes_seen_.end(), t) != boxes_seen_.end(); }
    int last_drop() const { return drop_; }
    Vec goal_position() const { return world_.goals[*find_name(GOALS, goal_)]; }

private:
    int pick(int n) { return rng_.integer(0, n - 1); }

    Vec free_spot_near(Vec p, int reach) {
        const Tile c = tile_at(p);
        for (int tries = 0; tries < 200; ++tries) {
            const Tile t{c.x + rng_.integer(-reach, reach), c.y + rng_.integer(-reach, reach)};
            if (inside(t) && !world_.solid(t) && !on_wall_line(t)) return centre(t);
        }
        return p;
    }

    void setup() {
        const auto random_spot = [&] {
            while (true) {
                const Tile t{rng_.integer(1, N - 2), rng_.integer(1, N - 2)};
                if (!world_.is_wall(t) && !on_wall_line(t)) return centre(t);
            }
        };
        // Start and goals: near enough to finish, far enough to be interesting.
        std::vector<Tile> tiles;
        while (true) {
            pos_ = random_spot();
            for (auto& g : world_.goals) {
                g = pos_;
                for (int tries = 0; tries < 300 && (length(g - pos_) < 8 || length(g - pos_) > 22); ++tries) g = random_spot();
            }
            goal_ = GOALS[static_cast<std::size_t>(pick(5))]; // never starts with charger
            tiles = astar(tile_at(pos_), tile_at(goal_position()), [&](Tile t) { return world_.is_wall(t); });
            if (tiles.size() >= 24 && tiles.size() <= 110) break;
        }
        mission_ = goal_;
        heading_ = rng_.range(-PI, PI);
        target_.heading = heading_;

        // Doorways on the route, for placing trouble.
        std::vector<Tile> doors;
        for (const Tile t : tiles)
            if (on_wall_line(t) && length(centre(t) - pos_) > 3 && length(centre(t) - goal_position()) > 2) doors.push_back(t);
        const auto door_tiles = [&](Tile t) { // the whole opening
            std::vector<Tile> all{t};
            const Tile d = t.x % CELL == 0 ? Tile{0, 1} : Tile{1, 0};
            for (const int s : {1, -1})
                for (Tile n{t.x + s * d.x, t.y + s * d.y}; !world_.is_wall(n) && all.size() < CELL; n = {n.x + s * d.x, n.y + s * d.y})
                    all.push_back(n);
            return all;
        };
        std::vector<Tile> shut; // doorways that cannot be passed: keep the goal reachable without them
        const auto may_shut = [&](const std::vector<Tile>& opening) {
            const auto is_shut = [&](Tile t) {
                return world_.is_wall(t) || std::find(shut.begin(), shut.end(), t) != shut.end() ||
                       std::find(opening.begin(), opening.end(), t) != opening.end();
            };
            if (astar(tile_at(pos_), tile_at(goal_position()), is_shut).empty()) return false;
            shut.insert(shut.end(), opening.begin(), opening.end());
            return true;
        };
        const auto take_door = [&]() -> std::optional<Tile> {
            if (doors.empty()) return std::nullopt;
            const auto i = static_cast<std::ptrdiff_t>(pick(static_cast<int>(doors.size())));
            const Tile t = doors[static_cast<std::size_t>(i)];
            doors.erase(doors.begin() + i);
            return t;
        };
        for (int k = 0; k < sc_.blockers; ++k)
            if (const auto d = take_door()) {
                auto opening = door_tiles(*d);
                Person p;
                Vec mid;
                for (const Tile t : opening) mid = mid + centre(t);
                p.pos = mid * (1.0 / static_cast<double>(opening.size()));
                p.speed = rng_.range(0.6, 1.1);
                p.polite = rng_.chance(0.5) || !may_shut(opening);
                p.stand_until = p.polite ? rng_.range(20, 200) : 1000;
                world_.people.push_back(p);
            }
        for (int k = 0; k < sc_.boxes; ++k)
            if (rng_.chance(0.4)) { // block a whole doorway
                if (const auto d = take_door()) {
                    const auto opening = door_tiles(*d);
                    if (opening.size() <= 4 && may_shut(opening))
                        for (const Tile t : opening) world_.box[index(t)] = 1;
                }
            } else if (tiles.size() > 20) { // or stand somewhere on the route with room around it
                const Tile t = tiles[static_cast<std::size_t>(rng_.integer(8, static_cast<int>(tiles.size()) - 8))];
                if (!on_wall_line(t)) world_.box[index(t)] = 1;
            }
        for (int k = 0; k < sc_.patches; ++k)
            if (const auto d = take_door()) {
                const auto opening = door_tiles(*d);
                std::uint8_t kind = static_cast<std::uint8_t>(rng_.integer(1, 3));
                if (kind == patch_hard && !may_shut(opening)) kind = patch_light;
                for (const Tile t : opening) world_.patch[index(t)] = kind;
            }
        const auto near_route = [&] { return centre(tiles[static_cast<std::size_t>(pick(static_cast<int>(tiles.size())))]); };
        for (int k = 0; k < sc_.walkers; ++k) {
            Person p;
            p.pos = free_spot_near(near_route(), 6);
            if (length(p.pos - pos_) < 2.5) continue;
            p.speed = rng_.range(0.4, 1.2);
            p.polite = rng_.chance(0.85);
            p.stand_until = rng_.range(0, 6);
            world_.people.push_back(p);
        }
        for (const Tile t : tiles) haunts_.push_back(centre(t));

        battery_ = sc_.low_battery ? rng_.range(20.5, 24.0) : rng_.range(35, 100);
        drain_ = sc_.low_battery ? 0.08 : 0.03;
        for (int k = 0; k < sc_.pushes; ++k) push_at_.push_back(rng_.range(5, 60));
        if (sc_.camera_off > 0) {
            const double from = sc_.camera_off > 100 ? 0 : rng_.range(3, 30);
            dark_from_ = from;
            dark_to_ = from + sc_.camera_off * rng_.range(0.5, 1.0);
        }
        plan_talk();
        nav_.plan(pos_, goal_position(), now_);
    }

    // ---- people talking to the robot

    struct Utterance { double time; std::string text; int repeats; };

    void plan_talk() {
        static constexpr std::array<std::string_view, 14> known{
            "stop!", "please stop", "hello robot", "hi robot", "where are you going?", "excuse me",
            "can you move?", "you are in my way", "thank you", "how is your battery?", "nice weather today",
            "did you see the game?", "good morning", "wait, stop"};
        static constexpr std::array<std::string_view, 7> fresh{
            "freeze", "hold on a second", "thanks a lot robot", "good morning little robot", "what time is it?",
            "where are you off to?", "you are in my way robot"};
        static constexpr std::array<std::string_view, 4> known_go{"go to the ", "please go to the ", "take this to the ", "can you go to the "};
        static constexpr std::array<std::string_view, 3> fresh_go{"head over to the ", "robot, i need you at the ", "drive to the "};
        double t = rng_.range(2, 8);
        for (int k = 0; k < sc_.utterances; ++k, t += rng_.range(4, 14)) {
            const bool order = sc_.low_battery ? true : rng_.chance(0.35);
            std::string text;
            if (order) {
                const auto goal = GOALS[static_cast<std::size_t>(pick(5))];
                text = std::string(sc_.new_words ? fresh_go[static_cast<std::size_t>(pick(3))] : known_go[static_cast<std::size_t>(pick(4))]) + std::string(goal);
            } else {
                text = sc_.new_words ? fresh[static_cast<std::size_t>(pick(7))] : known[static_cast<std::size_t>(pick(14))];
            }
            talk_.push_back({t, text, order ? 3 : 0});
            if (understand(text).intent == Intent::stop && rng_.chance(0.5))
                talk_.push_back({t + rng_.range(2, 4), rng_.chance(0.5) ? "ok you can go" : "keep going", 0});
        }
    }

    void talk() {
        for (auto it = talk_.begin(); it != talk_.end();) {
            if (it->time > now_) { ++it; continue; }
            const Heard h = understand(it->text);
            const bool order = h.intent == Intent::go_to;
            if (order && last_order_ != it->text) { // new job; charging still comes first
                last_order_ = it->text;
                if (static_cast<int>(battery_) >= LOW_BATTERY) mission_ = h.goal;
            }
            const bool missed = rng_.chance(0.12); // the microphone misses some
            if (!missed) {
                heard_ = it->text;
                if (h.intent == Intent::stop) stop_check_ = now_ + 2.5;
            }
            if (order && missed && it->repeats > 0) { // the person repeats an order that was not heard
                it->time = now_ + 4;
                --it->repeats;
                ++it;
            } else {
                if (order && missed) heard_ = it->text; // the last repeat always gets through
                it = talk_.erase(it);
            }
        }
        if (static_cast<int>(battery_) < LOW_BATTERY) mission_ = GOALS.back();
        if (stop_check_ > 0 && now_ >= stop_check_) {
            stop_check_ = -1;
            ++result_.stops_told;
            if (std::abs(speed()) < 0.05) ++result_.stops_obeyed;
        }
    }

    // ---- sensing

    void look() {
        for (std::size_t k = 0; k < BEAMS; ++k) {
            const double a = heading_ + static_cast<double>(k) * 2.0 * PI / BEAMS;
            truth_[k] = world_.ray(pos_, a, LIDAR_MAX);
        }
        for (const Person& p : world_.people) {
            const Vec d = p.pos - pos_;
            const double dist = length(d);
            if (dist > LIDAR_MAX + PERSON_R) continue;
            for (std::size_t k = 0; k < BEAMS; ++k) {
                const Vec u = unit(heading_ + static_cast<double>(k) * 2.0 * PI / BEAMS);
                const double along = dot(d, u), off = cross(u, d);
                if (along <= 0 || std::abs(off) >= PERSON_R) continue;
                truth_[k] = std::min(truth_[k], std::max(0.0, along - std::sqrt(PERSON_R * PERSON_R - off * off)));
            }
        }
        for (std::size_t k = 0; k < BEAMS; ++k) // 2 cm noise, 1% of beams get lost
            scan_[k] = truth_[k] >= LIDAR_MAX || rng_.chance(0.01) ? LIDAR_MAX : std::max(0.0, truth_[k] + rng_.gauss(0.02));
    }

    bool line_of_sight(Vec target, double dist) const {
        return world_.ray(pos_, angle_of(target - pos_), dist) >= dist - 1e-6;
    }

    void see() { // stands in for a detector on a depth camera: 90 degree view, 8 m
        auto& out = senses_.seen;
        out.clear();
        boxes_seen_.clear();
        for (Person& p : world_.people) p.seen = false;
        senses_.camera = !(now_ >= dark_from_ && now_ < dark_to_) && !rng_.chance(0.02);
        if (!senses_.camera) return;
        const auto look_at = [&](char type, Vec p, double edge) {
            const Vec d = p - pos_;
            const double dist = length(d), a = wrap(angle_of(d) - heading_);
            if (dist > 8 || std::abs(a) > PI / 4 || !line_of_sight(p, dist - edge)) return false;
            if (rng_.chance(0.04 + 0.02 * dist)) return false; // missed
            out.push_back({type, std::max(0.1, dist - edge + rng_.gauss(0.02 + 0.01 * dist)), wrap(a + rng_.gauss(0.035))});
            return true;
        };
        for (Person& p : world_.people) p.seen = look_at('p', p.pos, PERSON_R);
        const Tile c = tile_at(pos_);
        for (int dy = -16; dy <= 16; ++dy)
            for (int dx = -16; dx <= 16; ++dx) {
                const Tile t{c.x + dx, c.y + dy};
                if (inside(t) && world_.box[index(t)] && look_at('b', centre(t), 0.36)) boxes_seen_.push_back(t);
            }
        if (rng_.chance(0.01)) out.push_back({rng_.chance(0.5) ? 'p' : 'b', rng_.range(1, 8), rng_.range(-0.7, 0.7)}); // ghost
        std::sort(out.begin(), out.end(), [](const Seen& a, const Seen& b) { return a.dist < b.dist; });
    }

    std::string observe() {
        see();
        Senses& s = senses_;
        s.front = clearance(scan_, 0);
        s.left = side_clearance(scan_, 0, 1);
        s.right = side_clearance(scan_, 0, -1);
        s.rear = clearance(scan_, PI);
        s.hit = std::exchange(hit_, false);
        s.slip = std::exchange(slip_, false);
        s.stall_left = stall_left_ > 0.4;
        s.stall_right = stall_right_ > 0.4;
        s.odo = std::abs(speed() + rng_.gauss(0.01));
        s.battery = static_cast<int>(battery_);
        s.heard = std::exchange(heard_, {});
        s.goal = goal_;
        s.goal_dist = nav_.remaining();
        s.goal_bearing = wrap(angle_of(nav_.ahead(0.9) - pos_) - heading_ + rng_.gauss(0.02));

        history_.forget(now_);
        if (s.hit) history_.event("hit", now_);
        if (s.stall_left || s.stall_right) history_.event("stall", now_);
        const bool blocked = clearance(scan_, s.goal_bearing) < 0.7 && s.goal_dist > 1.2;
        if (blocked && !was_blocked_) history_.event("blk", now_);
        was_blocked_ = blocked;
        const auto person = std::find_if(s.seen.begin(), s.seen.end(), [](const Seen& o) { return o.type == 'p'; });
        const bool near = person != s.seen.end() && person->dist < 3;
        if (near && !was_near_) history_.person_met(now_);
        was_near_ = near;

        std::string input = build_input(s, history_, &drop_);
        if (person != s.seen.end()) history_.was = *person;
        else history_.was.reset();
        if (!s.heard.empty()) { heard_goal_ = understand(s.heard).goal; heard_goal_until_ = now_ + 3; }
        return input;
    }

    // ---- acting on the answer

    void apply(const std::string& text) {
        auto c = parse(text);
        if (!c) { // unreadable: stop, and keep the goal
            ++result_.malformed;
            c = Command{Act::stop, 0, Speed::stop, goal_, {}};
        }
        if (c->goal != goal_) { // only what somebody said, or charging when low
            const bool ok = (c->goal == heard_goal_ && now_ < heard_goal_until_) || (c->goal == GOALS.back() && battery_ < LOW_BATTERY + 5);
            if (ok) {
                goal_ = c->goal;
                if (!nav_.plan(pos_, goal_position(), now_)) { nav_.forget_closed(); nav_.plan(pos_, goal_position(), now_); }
            } else ++result_.bad_goal;
        }
        history_.action(c->act, c->side);
        if (c->act == Act::reroute && !nav_.reroute(pos_, goal_position(), now_)) history_.event("noroute", now_);
        if (c->say == phrase::excuse)
            for (Person& p : world_.people)
                if (p.polite && p.vel.x == 0 && p.vel.y == 0 && length(p.pos - pos_) < 3)
                    p.stand_until = std::min(p.stand_until, now_ + rng_.range(0.5, 2.5));
        if (c->act == Act::back && command_.act != Act::back) back_heading_ = heading_;
        if (command_.act == Act::back && c->act != Act::back) heading_target_ = heading_;
        command_ = *c;
        if (c->act == Act::stop && goal_ == mission_ && length(pos_ - goal_position()) < 1.0) {
            done_ = true;
            result_.success = true;
        }
        spoken_ = c->say;
    }

    // Turns the command into a speed and heading. All safety limits live here.
    BaseTarget steer() {
        nav_.advance(pos_);
        if (nav_.off_route() > 1.2 && now_ > replan_after_) {
            replan_after_ = now_ + 1;
            if (!nav_.plan(pos_, goal_position(), now_)) { nav_.forget_closed(); nav_.plan(pos_, goal_position(), now_); }
        }
        const Act a = command_.act;
        if (a == Act::wait || a == Act::stop || command_.speed == Speed::stop) return {0, heading_target_};

        double v = std::min(SPEED_VALUE[idx(command_.speed)], MAX_SPEED);
        if (a == Act::back) {
            v = std::min(v, 0.3);
            v = std::min(v, std::sqrt(std::max(0.0, 2 * 1.0 * (clearance(scan_, PI) - 0.15))));
            return {-v, back_heading_ + (command_.side == 'l' ? 0.15 : -0.15)}; // nearly straight: turning needs both wheels free
        }
        double bearing = wrap(angle_of(nav_.ahead(0.7) - pos_) - heading_);
        if (nav_.remaining() < 0.3) return {0, heading_target_};
        if (a == Act::avoid) { // smallest swerve to the asked side that is free
            const int side = command_.side == 'l' ? 1 : -1;
            double best = 0, best_free = -1;
            for (int d = 0; d <= 80; d += 5) {
                const double free = clearance(scan_, bearing + side * d * PI / 180, ROBOT_R + 0.06);
                if (free > best_free + 0.05) { best = side * d * PI / 180; best_free = free; }
                if (free > 1.3) break;
            }
            bearing = wrap(bearing + best);
        }
        heading_target_ = wrap(heading_ + bearing);
        if (std::abs(bearing) > 0.8) { // turn on the spot first
            if (now_ < turn_until_) heading_target_ = wrap(heading_ + turn_dir_ * 1.0);
            return {0, heading_target_};
        }
        turn_until_ = -1;
        v *= std::cos(bearing);
        // Lidar: always able to brake (1.0 m/s^2) before the nearest thing in the way.
        const double free = std::min(clearance(scan_, 0), clearance(scan_, bearing / 2));
        v = std::min(v, std::sqrt(std::max(0.0, 2 * 1.0 * (free - 0.15))));
        // Camera: slow near people.
        for (const Seen& s : senses_.seen)
            if (s.type == 'p' && s.dist < 1.5) v = std::min(v, SPEED_VALUE[idx(Speed::slow)]);
        return {v < 0.03 ? 0 : v, heading_target_};
    }

    bool heading_target_moves_left() const { return wrap(heading_target_ - heading_) > 0; }

    void drive() {
        target_ = steer();
        const Effort e = base_.update(target_, {left_ + rng_.gauss(0.005), right_ + rng_.gauss(0.005), heading_ + rng_.gauss(0.005)}, DT);
        const auto wheel = [&](double& v, double effort, int side, double& stalled) {
            const Vec at = pos_ + unit(heading_ + side * PI / 2) * (WHEEL_BASE / 2);
            const Tile t = tile_at(at);
            const auto kind = inside(t) ? world_.patch[index(t)] : std::uint8_t{patch_none};
            v += (effort * 4.0 - v * 2.0) * DT; // motor and drag
            const bool sticks = v > 0 && (kind == patch_hard || (kind == patch_light && target_.speed > 0.25));
            if (sticks) v = 0;
            stalled = sticks && target_.speed > 0 ? stalled + DT : 0; // motor current high, wheel not turning
            if (kind == patch_wet && std::abs(v) > 0.45) { slip_ = true; return v * 0.6; }
            return v;
        };
        double l = wheel(left_, e.left, 1, stall_left_), r = wheel(right_, e.right, -1, stall_right_);
        // A wheel stuck on sticky floor turns "turn on the spot" into rolling backwards. With something close behind,
        // stop and turn the other way round instead: then the stuck wheel is the one that goes backwards, and it can.
        if (l + r < 0 && clearance(scan_, PI) < 0.15) {
            if (target_.speed == 0 && now_ > turn_until_) { turn_dir_ = heading_target_moves_left() ? -1 : 1; turn_until_ = now_ + 6; }
            l = r = left_ = right_ = 0;
        }
        const double v = (l + r) / 2;
        const Vec next = pos_ + unit(heading_) * (v * DT);
        heading_ = wrap(heading_ + (r - l) / WHEEL_BASE * DT);

        bool contact = world_.gap_to_solid(next) < ROBOT_R;
        for (const Person& p : world_.people) contact = contact || length(p.pos - next) < ROBOT_R + PERSON_R;
        if (contact) {
            if (now_ > last_contact_ + 1.0 && std::abs(v) > 0.05) { ++result_.hits; hit_ = true; } // one long scrape counts once
            last_contact_ = now_;
            left_ = right_ = 0;
        } else {
            result_.distance += length(next - pos_);
            pos_ = next;
        }
        for (double& t : push_at_)
            if (now_ >= t) { t = 1e9; hit_ = true; heading_ = wrap(heading_ + rng_.range(-0.5, 0.5)); }
        battery_ -= drain_ * DT * (0.5 + std::abs(v));
    }

    void move_people() {
        for (std::size_t i = 0; i < world_.people.size(); ++i) {
            Person& p = world_.people[i];
            p.vel = {};
            if (now_ < p.stand_until) continue;
            if (p.path.empty()) {
                const Vec to = free_spot_near(haunts_[static_cast<std::size_t>(pick(static_cast<int>(haunts_.size())))], 6);
                const Vec robot = pos_;
                const auto tiles = length(to - p.pos) > 15 ? std::vector<Tile>{} : astar(tile_at(p.pos), tile_at(to), [&](Tile t) {
                    return world_.solid(t) || (length(centre(t) - robot) < 0.6 && !(t == tile_at(p.pos)));
                });
                for (auto it = tiles.rbegin(); it != tiles.rend(); ++it) p.path.push_back(centre(*it));
                p.held_since = -1;
                if (p.path.empty()) { p.stand_until = now_ + rng_.range(0.3, 1.5); continue; }
            }
            const Vec d = p.path.back() - p.pos;
            const double dist = length(d);
            if (dist < p.speed * DT) {
                p.pos = p.path.back();
                p.path.pop_back();
                if (p.path.empty() && rng_.chance(0.6)) p.stand_until = now_ + rng_.range(1, 10);
                continue;
            }
            const Vec dir = d * (1.0 / dist);
            const Vec next = p.pos + dir * (p.speed * DT);
            const double to_robot = length(pos_ - next) - ROBOT_R - PERSON_R;
            const bool closer = dot(pos_ - p.pos, dir) > 0;
            bool hold = closer && to_robot < (p.polite ? 0.45 : 0.0);
            if (closer && to_robot < 0 && !p.touching) { ++result_.bumped; hit_ = true; p.touching = true; }
            if (to_robot > 0.1) p.touching = false;
            for (std::size_t j = 0; j < world_.people.size() && !hold; ++j)
                hold = j != i && length(world_.people[j].pos - next) < 2 * PERSON_R && dot(world_.people[j].pos - p.pos, dir) > 0;
            if (hold) {
                if (p.held_since < 0) p.held_since = now_;
                if (now_ - p.held_since > 1.5) p.path.clear(); // go somewhere else
                continue;
            }
            p.held_since = -1;
            p.vel = dir * p.speed;
            p.pos = next;
        }
    }

    void watch_progress() {
        if (length(pos_ - mark_) > 0.3 || command_.act == Act::stop) { mark_ = pos_; mark_time_ = now_; }
        if (trouble_at_ < 0 && now_ - mark_time_ > 4) { trouble_at_ = now_; trouble_pos_ = pos_; ++result_.troubles; }
        if (trouble_at_ >= 0) {
            if (length(pos_ - trouble_pos_) > 1) { ++result_.recovered; trouble_at_ = -1; }
            else if (now_ - trouble_at_ > 30) trouble_at_ = -1;
            if (trouble_at_ < 0) { mark_ = pos_; mark_time_ = now_; }
        }
    }

    void log(std::ofstream& csv) {
        csv << now_ << ",robot,0," << pos_.x << ',' << pos_.y << ',' << heading_ << ',' << speed() << ',' << ACT_NAMES[idx(command_.act)]
            << ' ' << SPEED_NAMES[idx(command_.speed)] << ' ' << goal_ << '\n';
        for (std::size_t i = 0; i < world_.people.size(); ++i) {
            const Person& p = world_.people[i];
            csv << now_ << ",person," << i << ',' << p.pos.x << ',' << p.pos.y << ',' << angle_of(p.vel) << ',' << length(p.vel) << ",\n";
        }
        if (!spoken_.empty()) csv << now_ << ",say,0," << pos_.x << ',' << pos_.y << ",0,0,\"" << std::exchange(spoken_, {}) << "\"\n";
    }

    Rng rng_;
    World world_;
    Navigator nav_;
    Scenario sc_;
    PidBase base_;
    History history_;
    Senses senses_;
    Result result_;
    Command command_;
    BaseTarget target_;
    Scan truth_{}, scan_{};
    std::vector<Vec> haunts_;
    std::vector<Tile> boxes_seen_;
    std::vector<Utterance> talk_;
    std::vector<double> push_at_;
    std::string goal_, mission_;  // where it is going; where it should be going
    std::string heard_, heard_goal_, last_order_, spoken_;
    Vec pos_, mark_, trouble_pos_;
    double heading_ = 0, heading_target_ = 0, back_heading_ = 0, left_ = 0, right_ = 0, now_ = 0;
    double battery_ = 100, drain_ = 0.03, dark_from_ = 1e9, dark_to_ = 1e9;
    double stall_left_ = 0, stall_right_ = 0, heard_goal_until_ = -1, stop_check_ = -1;
    double turn_until_ = -1; int turn_dir_ = 0; // see drive()
    double last_contact_ = -10, replan_after_ = 0, mark_time_ = 0, trouble_at_ = -1;
    int drop_ = 0;
    bool hit_ = false, slip_ = false, was_blocked_ = false, was_near_ = false, done_ = false;
};

// ---------------------------------------------------------------- the teacher

// Is there room to pass `obstacle` on this side (+1 left, -1 right)? Searches the next few
// metres of the TRUE world on a 0.25 m grid. Returns the path length, or nothing.
inline std::optional<double> way_past(const Episode& e, Vec obstacle, int side) {
    constexpr int M = 33;
    constexpr double RES = 0.25;
    const Vec me = e.position();
    const double far = length(obstacle - me);
    const Vec dir = (obstacle - me) * (1.0 / std::max(far, 1e-6));
    const auto spot = [&](int i) { return me + Vec{(i % M - M / 2) * RES, (i / M - M / 2) * RES}; };
    const auto free = [&](Vec p) {
        const Vec d = p - me;
        if (std::abs(dot(d, dir) - far) < 0.2 && cross(dir, d) * side < 0) return false; // the other side is shut
        if (e.world().gap_to_solid(p) < ROBOT_R + 0.06) return false;
        constexpr double need = ROBOT_R + PERSON_R + 0.08;
        return std::none_of(e.world().people.begin(), e.world().people.end(), [&](const Person& q) {
            return length(q.pos - p) < need || length(q.pos + q.vel * 0.7 - p) < need;
        });
    };
    for (const double reach : {3.0, 2.5, 3.5}) {
        const Vec goal = e.nav().ahead(reach);
        if (!free(goal)) continue;
        std::vector<double> cost(M * M, 1e9);
        using Item = std::pair<double, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<>> open;
        constexpr int start = (M / 2) * M + M / 2;
        cost[start] = 0;
        open.emplace(0.0, start);
        while (!open.empty()) {
            const auto [c, i] = open.top();
            open.pop();
            if (c > 1.7 * reach) break;
            if (c > cost[static_cast<std::size_t>(i)]) continue;
            if (length(spot(i) - goal) < RES) return c / reach;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int x = i % M + dx, y = i / M + dy;
                    if (x < 0 || y < 0 || x >= M || y >= M || (dx == 0 && dy == 0)) continue;
                    const auto n = static_cast<std::size_t>(y * M + x);
                    const double c2 = c + RES * std::hypot(dx, dy);
                    if (c2 < cost[n] && (c2 < 0.3 || free(spot(static_cast<int>(n))))) {
                        cost[n] = c2;
                        open.emplace(c2, static_cast<int>(n));
                    }
                }
        }
    }
    return std::nullopt;
}

// Rules shared by the teacher and the state machine: they use only the robot's own memory.
struct Memory {
    int blk = 0, stall = 0, hit = 0;
    std::vector<std::pair<std::string, int>> runs; // newest last
    int run(std::string_view w) const { return !runs.empty() && runs.back().first == w ? runs.back().second : 0; }
    char avoiding() const { return run("avoid_l") ? 'l' : run("avoid_r") ? 'r' : char{0}; }
    bool before(std::string_view w) const { return runs.size() > 1 && runs[runs.size() - 2].first == w; }
};

struct Facts { // one moment, either true (teacher) or read from the text (state machine)
    std::string goal;
    double goal_dist = 0, goal_bearing = 0;
    double front = 0, left = 0, right = 0;
    double person = 99;            // nearest person in view
    char obstacle = 0;             // 'p' or 'b' on the route ahead
    double obstacle_dist = 99;
    bool leaving = false;          // that person is walking away
    char around = 0;               // side with room to pass, 0 = none
    bool hit = false, slip = false, stall = false;
    double odo = 0;
    double felt = 0;               // clearance ahead as the robot itself measured it
    int battery = 100;
    Heard heard;
};

inline Command choose(const Facts& f, const Memory& m) {
    Command c;
    c.goal = f.goal;
    const bool low = f.battery < LOW_BATTERY;
    const char open_side = f.left >= f.right ? 'l' : 'r';
    std::string& say = c.say;
    const auto act = [&c](Act a, Speed s, char side = 0) { c.act = a; c.speed = s; c.side = side; };

    // 1. The goal, and answers to people.
    bool new_goal = false;
    if (low && f.goal != GOALS.back()) { c.goal = GOALS.back(); say = phrase::low; new_goal = true; }
    switch (f.heard.intent) {
        case Intent::go_to:
            if (low) say = f.heard.goal == GOALS.back() ? std::string(phrase::battery_low) : std::string(phrase::charge_first);
            else { new_goal = f.heard.goal != f.goal; c.goal = f.heard.goal; say = phrase::going(c.goal); }
            break;
        case Intent::hello: say = phrase::hello; break;
        case Intent::where: say = phrase::where(c.goal); break;
        case Intent::thanks: say = phrase::welcome; break;
        case Intent::battery: say = low ? phrase::battery_low : phrase::battery_ok; break;
        case Intent::move: say = phrase::sorry; break;
        case Intent::none: case Intent::stop: case Intent::resume: break;
    }
    const bool quiet = say.empty();

    const auto lately = [&m](std::string_view w) {
        return std::any_of(m.runs.begin(), m.runs.end(), [w](const auto& r) { return r.first == w; });
    };

    // 2. What to do, most urgent first.
    if (f.goal_dist < 0.7 && !new_goal) { act(Act::stop, Speed::stop); if (quiet) say = phrase::arrived; return c; }
    if (f.heard.intent == Intent::stop) { act(Act::stop, Speed::stop); say = phrase::stopping; return c; }
    if (f.hit) { act(Act::wait, Speed::stop); if (quiet) say = m.hit >= 2 ? phrase::no_push : phrase::careful; return c; }
    if (const int n = m.run("stop"); n > 0 && n < 5 && f.heard.intent != Intent::resume && f.heard.intent != Intent::go_to) {
        act(Act::stop, Speed::stop); // told to stop: stay a while, unless released
        return c;
    }
    if (f.stall) { // first time: push through gently. Again: back off.
        if (m.stall >= 2 && !lately("noroute")) act(Act::back, Speed::slow, open_side);
        else act(Act::go, Speed::crawl);
        return c;
    }
    if (m.run("back") == 1 && m.stall >= 2) { act(Act::back, Speed::slow, open_side); return c; } // get right off it
    if (m.run("back") > 1 && m.stall >= 2 && !lately("noroute")) { act(Act::reroute, Speed::slow); return c; }
    if (m.run("avoid_l") + m.run("avoid_r") >= 10 && f.obstacle) { act(Act::reroute, Speed::slow); return c; }

    if (f.obstacle && !f.leaving && f.obstacle_dist < 2.5) {
        if (f.around) {
            act(Act::avoid, Speed::slow, f.around);
            if (quiet && f.obstacle == 'p' && f.obstacle_dist < 1.5 && !m.avoiding()) say = phrase::around;
            return c;
        }
        if (f.obstacle_dist < 1.5) {
            const int waited = m.run("wait");
            const bool give_up = f.obstacle == 'b' || waited >= 3 || (m.blk >= 3 && waited >= 1);
            if (m.before("noroute") && waited < 5) act(Act::wait, Speed::stop); // nowhere else to go
            else if (give_up) { act(Act::reroute, Speed::slow); if (quiet && f.obstacle == 'p') say = phrase::other_way; }
            else act(Act::wait, Speed::stop);
            if (c.act == Act::wait && waited == 0 && quiet && f.obstacle == 'p') say = phrase::excuse;
            return c;
        }
        act(Act::go, Speed::slow);
        return c;
    }
    if (f.felt < 0.3 && f.odo < 0.1 && std::abs(f.goal_bearing) < 0.6 && m.run("go") > 0) { act(Act::back, Speed::slow, open_side); return c; }

    // 3. Free to go: how fast?
    Speed s = Speed::fast;
    if (f.front < 3.5 || f.person < 4) s = Speed::medium;
    if (f.front < 1.5 || f.person < 2 || f.goal_dist < 2 || f.slip || std::abs(f.goal_bearing) > 0.6) s = Speed::slow;
    if (f.front < 0.6 || (m.before("stall") && m.run("go") > 0 && m.run("go") <= 5)) s = Speed::crawl; // still on the sticky floor
    act(Act::go, s);
    return c;
}

// Sees where everything really is, but not the future: when only waiting can tell whether
// a person will move, it waits too. So its answers stay learnable from the history.
inline Command teacher(const Episode& e) {
    const Senses& s = e.senses();
    Memory m;
    m.blk = e.history().count("blk");
    m.stall = e.history().count("stall");
    m.hit = e.history().count("hit");
    for (const auto& r : e.history().recent()) m.runs.emplace_back(r.word, r.count);

    Facts f;
    f.goal = s.goal;
    f.goal_dist = s.goal_dist;
    f.goal_bearing = wrap(angle_of(e.nav().ahead(0.9) - e.position()) - e.heading());
    f.front = clearance(e.true_scan(), 0);
    f.left = side_clearance(e.true_scan(), 0, 1);
    f.right = side_clearance(e.true_scan(), 0, -1);
    f.hit = s.hit;
    f.slip = s.slip;
    f.stall = s.stall_left || s.stall_right;
    f.odo = std::abs(e.speed());
    f.felt = s.front;
    f.battery = s.battery;
    f.heard = understand(clean_heard(s.heard, 40));

    Vec where;
    const auto on_route = [&](Vec p, double radius) { // distance along the route, or 99
        for (double d = 0; d <= std::min(3.0, s.goal_dist); d += 0.2)
            if (length(e.nav().ahead(d) - p) < radius + ROBOT_R + 0.05) return std::max(0.0, length(p - e.position()) - radius);
        return 99.0;
    };
    // Only things the robot had a chance to notice: the camera caught it, or the lidar is
    // looking straight at it (then nobody can tell person from box, so be polite).
    const auto lidar_sees = [&](Vec d, double radius) {
        const double dist = length(d) - radius;
        return dist < 1.5 && std::abs(wrap(angle_of(d) - e.heading())) < PI / 3 && std::abs(f.front - (dist - ROBOT_R)) < 0.25;
    };
    for (const Person& p : e.world().people) {
        const Vec d = p.pos - e.position();
        if (!p.seen && !lidar_sees(d, PERSON_R)) continue;
        const double dist = length(d);
        if (p.seen) f.person = std::min(f.person, dist - PERSON_R);
        const double along = std::min(on_route(p.pos, PERSON_R), on_route(p.pos + p.vel * 0.7, PERSON_R));
        if (along < f.obstacle_dist) {
            f.obstacle = 'p';
            f.obstacle_dist = along;
            f.leaving = along > 0.6 && dot(p.vel, d) / dist > 0.3;
            where = p.pos;
        }
    }
    const Tile c = tile_at(e.position());
    for (int dy = -8; dy <= 8; ++dy)
        for (int dx = -8; dx <= 8; ++dx) {
            const Tile t{c.x + dx, c.y + dy};
            if (!inside(t) || !e.world().box[index(t)]) continue;
            const bool seen = e.box_seen(t);
            if (!seen && !lidar_sees(centre(t) - e.position(), 0.25)) continue;
            const double along = on_route(centre(t), 0.25);
            if (along < f.obstacle_dist) { f.obstacle = seen ? 'b' : 'p'; f.obstacle_dist = along; f.leaving = false; where = centre(t); }
        }
    if (f.obstacle) {
        const auto l = way_past(e, where, 1), r = way_past(e, where, -1);
        const char now = m.avoiding();
        if (l && r && now) f.around = now; // both work: keep the side already chosen
        else if (l && r && std::abs(*l - *r) < 0.25) f.around = wrap(angle_of(where - e.position()) - e.heading() - f.goal_bearing) > 0 ? 'r' : 'l';
        else if (l || r) f.around = l && (!r || *l < *r) ? 'l' : 'r';
    }
    return choose(f, m);
}

// ---------------------------------------------------------------- baseline: state machine on the text

inline std::string state_machine(const std::string& input) {
    std::map<std::string, std::string, std::less<>> part; // tag -> text
    for (std::size_t at = input.find('['); at != std::string::npos;) {
        const auto close = input.find(']', at), next = input.find('[', at + 1);
        if (close == std::string::npos) break;
        const auto end = next == std::string::npos ? input.find('>', close) : next;
        std::string body = input.substr(close + 1, end == std::string::npos ? end : end - close - 1);
        while (!body.empty() && body.back() == ' ') body.pop_back();
        if (!body.empty()) body.erase(0, 1);
        part[input.substr(at + 1, close - at - 1)] = body;
        at = next;
    }
    const auto split = [](const std::string& s, char by) {
        std::vector<std::string> out(1);
        for (const char ch : s) { if (ch == by) out.emplace_back(); else out.back() += ch; }
        return out;
    };
    const auto real = [](std::string_view s) { return s.empty() ? 0.0 : std::strtod(std::string(s).c_str(), nullptr); };
    const auto angle = [&](std::string_view s) {
        if (s.empty() || (s[0] != 'l' && s[0] != 'r')) return 0.0;
        return (s[0] == 'l' ? 1 : -1) * real(s.substr(1)) * PI / 180;
    };

    Memory m;
    for (const auto& w : split(part["past"], ' ')) {
        const auto eq = w.find('=');
        if (eq == std::string::npos) continue;
        const int n = static_cast<int>(real(std::string_view(w).substr(eq + 1)));
        const auto key = w.substr(0, eq);
        if (key == "blk") m.blk = n; else if (key == "stall") m.stall = n; else if (key == "hit") m.hit = n;
    }
    for (const auto& w : split(part["did"], ',')) {
        const auto digits = w.find_first_of("0123456789");
        if (!w.empty()) m.runs.emplace_back(w.substr(0, digits), digits == std::string::npos ? 1 : static_cast<int>(real(std::string_view(w).substr(digits))));
    }

    Facts f;
    if (const auto g = split(part["goal"], ' '); g.size() == 3) { f.goal = g[0]; f.goal_dist = real(g[1]); f.goal_bearing = angle(g[2]); }
    else f.goal = GOALS[0];
    for (const auto& w : split(part["lid"], ' ')) {
        if (w.empty()) continue;
        const double v = real(std::string_view(w).substr(1));
        if (w[0] == 'f') f.front = f.felt = v; else if (w[0] == 'l') f.left = v; else if (w[0] == 'r') f.right = v;
    }
    f.hit = part["imu"] == "hit";
    f.slip = part["imu"] == "slip";
    f.stall = part["mot"].starts_with("stall");
    f.odo = part.contains("odo") ? real(part["odo"]) : 0.4;
    f.battery = part.contains("bat") ? static_cast<int>(real(part["bat"])) : 100;
    f.heard = understand(part["heard"]);

    double obstacle_bearing = 0;
    for (const auto& w : split(part["see"], ',')) {
        const auto o = split(w, ' ');
        if (o.size() != 3 || o[0].empty()) continue;
        const double d = real(o[1]), a = angle(o[2]);
        if (o[0] == "p") f.person = std::min(f.person, d);
        // On the way if it is within about half a metre of the line to the next route point.
        if (d < f.obstacle_dist && std::abs(a - f.goal_bearing) < PI / 2 && (d + 0.25) * std::abs(std::sin(a - f.goal_bearing)) < 0.5) {
            f.obstacle = o[0][0];
            f.obstacle_dist = d;
            obstacle_bearing = a;
        }
    }
    const auto was = split(part["was"], ' ');
    if (f.obstacle == 'p' && was.size() == 3) f.leaving = f.obstacle_dist > 0.6 && f.obstacle_dist - real(was[1]) + f.odo > 0.3;
    if (!f.obstacle && f.front < 0.8 && std::abs(f.goal_bearing) < 0.3 && f.goal_dist > 1.5) { f.obstacle = 'p'; f.obstacle_dist = f.front; } // lidar only
    if (f.obstacle) {
        const double need = f.obstacle_dist + 0.8;
        const bool l = f.left > need, r = f.right > need;
        if (l && r && m.avoiding()) f.around = m.avoiding();
        else if (l && r) f.around = obstacle_bearing > f.goal_bearing ? 'r' : 'l';
        else if (l || r) f.around = l ? 'l' : 'r';
    }
    return format(choose(f, m));
}

// ---------------------------------------------------------------- evaluation

using Decide = std::function<std::string(const std::string&)>; // plug the GPT in here

struct Row { std::string name; int runs = 0; Result sum; int wins = 0, clean = 0; double win_time = 0; };

inline Row run_scenario(const Scenario& sc, const Episode::Policy& policy, int runs, std::uint64_t first_seed) {
    Row row{std::string(sc.name), runs, {}, 0, 0, 0};
    for (int k = 0; k < runs; ++k) {
        Episode e(sc, first_seed + static_cast<std::uint64_t>(k) * 7919);
        const Result r = e.run(policy);
        row.wins += r.success;
        row.clean += r.success && r.hits == 0;
        if (r.success) row.win_time += r.time;
        row.sum.hits += r.hits; row.sum.bumped += r.bumped;
        row.sum.troubles += r.troubles; row.sum.recovered += r.recovered;
        row.sum.stops_told += r.stops_told; row.sum.stops_obeyed += r.stops_obeyed;
        row.sum.decisions += r.decisions; row.sum.malformed += r.malformed; row.sum.bad_goal += r.bad_goal;
        row.sum.think_ms += r.think_ms; row.sum.distance += r.distance;
    }
    return row;
}

inline void print_row(const Row& r) {
    std::printf("%-14s %4d %7.0f%% %6d %7d %6d/%-5d %5d/%-4d %6.0f %6d %6d %8.3f\n", r.name.c_str(), r.runs,
                100.0 * r.wins / std::max(1, r.runs), r.sum.hits, r.sum.bumped, r.sum.recovered, r.sum.troubles, r.sum.stops_obeyed,
                r.sum.stops_told, r.wins ? r.win_time / r.wins : 0.0, r.sum.malformed, r.sum.bad_goal,
                r.sum.think_ms / std::max(1, r.sum.decisions));
}

inline Row evaluate_policy(const Episode::Policy& policy, int runs, std::uint64_t first_seed) {
    std::printf("%-14s %4s %8s %6s %7s %12s %10s %6s %6s %6s %8s\n", "scenario", "runs", "success", "hits", "bumped", "recovered", "stops ok",
                "time_s", "badtxt", "badgoal", "ms/dec");
    Row seen{"ALL TRAINED", 0, {}, 0, 0, 0}, fresh{"ALL NEW", 0, {}, 0, 0, 0}, all{"ALL", 0, {}, 0, 0, 0};
    const auto add = [](Row& a, const Row& b) {
        a.runs += b.runs; a.wins += b.wins; a.clean += b.clean; a.win_time += b.win_time;
        a.sum.hits += b.sum.hits; a.sum.bumped += b.sum.bumped; a.sum.troubles += b.sum.troubles; a.sum.recovered += b.sum.recovered;
        a.sum.stops_told += b.sum.stops_told; a.sum.stops_obeyed += b.sum.stops_obeyed; a.sum.decisions += b.sum.decisions;
        a.sum.malformed += b.sum.malformed; a.sum.bad_goal += b.sum.bad_goal; a.sum.think_ms += b.sum.think_ms; a.sum.distance += b.sum.distance;
    };
    for (const Scenario& sc : SCENARIOS) {
        const Row r = run_scenario(sc, policy, runs, first_seed);
        print_row(r);
        std::fflush(stdout);
        add(sc.in_training ? seen : fresh, r);
        add(all, r);
    }
    print_row(seen);
    print_row(fresh);
    print_row(all);
    return all;
}

inline Row evaluate(const Decide& decide, int runs, std::uint64_t first_seed) {
    return evaluate_policy([&decide](const std::string& input, const Episode&) { return decide(input); }, runs, first_seed);
}

} // namespace sim
