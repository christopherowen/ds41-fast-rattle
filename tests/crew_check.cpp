// Plays the movers and the links for `crew`, by way of the program `crew_run`, and compares what it says about memory
// with the C++. DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/crew_check.cpp -o crew_check && ./crew_check COUNT SEED ./crew_run
//
// COUNT is the count of runs. In each, up to four ranks get up to 60 orders. What comes when is random, and so is who
// has no memory. Some runs have a rank that fails, is silent, or says something that makes no sense.
#include "ds41_kv_vmm.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <set>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
using Words = std::vector<uint32_t>;
std::mt19937_64 rng;
uint64_t below(uint64_t n) { return rng() % n; }
int to_it = -1, from_it = -1;

[[noreturn]] void fail(const std::string& why) {
    std::printf("[FAIL] %s\n", why.c_str());
    std::exit(1);
}
std::string text(const Words& words) {
    std::string all;
    for (size_t i = 0; i < words.size() && i < 24; ++i) all += " " + std::to_string(words[i]);
    return all;
}
void expect(bool right, const std::string& what, const Words& words = {}) { if (!right) fail(what + ":" + text(words)); }

Words ask(Words message) {
    message.insert(message.begin(), uint32_t(message.size()));
    const char* out = reinterpret_cast<const char*>(message.data());
    for (size_t left = message.size() * 4; left > 0;) {
        const ssize_t n = write(to_it, out, left);
        if (n <= 0) fail("the program is gone");
        out += n, left -= size_t(n);
    }
    auto take = [](void* at, size_t left) {
        for (char* in = static_cast<char*>(at); left > 0;) {
            const ssize_t n = read(from_it, in, left);
            if (n <= 0) fail("the program is gone");
            in += n, left -= size_t(n);
        }
    };
    uint32_t count = 0;
    take(&count, 4);
    Words answer(count);
    take(answer.data(), size_t(count) * 4);
    return answer;
}
void put(Words& out, uint64_t value) { out.push_back(uint32_t(value)); out.push_back(uint32_t(value >> 32)); }
void maybe(Words& out, bool is_there, uint64_t value) { out.push_back(is_there); put(out, is_there ? value : 0); }

// ## Memory

size_t texts = 0, numbers = 0, sums = 0, fitting = 0;

std::string meminfo() {
    static const char* const names[] = {"MemTotal:", "MemFree:", "MemAvailable:", "MemAvailable:", "MemAvailable", "memAvailable:",
                                        " MemAvailable:", "Buffers:", "MemAvailable::", "", "MemAvail"};
    static const char* const gaps[] = {" ", "        ", "\t", "", " \t ", "\r", "\v", " -", " +", "\n"};
    static const char* const ends[] = {" kB\n", "\n", "", " kB", "kB\n", "\n\n", "x\n", std::string("\0\n", 2).c_str()};
    std::string all;
    for (uint64_t line = below(6) + 1; line > 0; --line) {
        all += names[below(11)];
        all += gaps[below(below(3) ? 3 : 10)];
        switch (below(6)) {
            case 0: break;
            case 1: all += std::to_string(~uint64_t(0) - below(3)); break;
            case 2: all += std::to_string(~uint64_t(0) / 10 + below(3)) + std::to_string(below(100)); break;
            case 3: all += "00000000000000000000000" + std::to_string(below(1000000)); break;
            default: all += std::to_string(below(uint64_t(1) << below(50)));
        }
        all += ends[below(below(3) ? 2 : 8)];
    }
    if (below(10) == 0) all.resize(below(all.size() + 1));
    for (uint64_t changes = below(8) ? 0 : 3; changes > 0 && !all.empty(); --changes) all[below(all.size())] = char(below(256));
    return all;
}

void memory() {
    const std::string found = meminfo();
    Words message{1};
    for (char byte : found) message.push_back(uint8_t(byte));
    uint64_t mib = 0;
    const bool is_there = ds41::kv_vmm::parse_memavailable_mib_from_buf(found.data(), found.size(), mib);
    Words wanted;
    maybe(wanted, is_there, mib);
    expect(ask(message) == wanted, "another number in " + found, wanted);
    ++texts, numbers += is_there;

    auto size = [] { return below(4) ? below(uint64_t(1) << below(64)) : ~uint64_t(0) - below(uint64_t(1) << below(64)); };
    const bool known = below(8);
    const uint64_t bytes = below(10) ? size() : 0, need = ds41::kv_vmm::estimate_required_mem_mib(bytes);
    const uint64_t floor = below(2) ? below(20000) : size();
    const uint64_t free = below(2) ? floor + need + below(3) - 1 : size();
    Words question{2};
    maybe(question, known, free), put(question, floor), put(question, bytes);
    const bool fits = ds41::kv_vmm::fits_mem_floor(free, known, floor, bytes);
    Words sum{fits};
    put(sum, need);
    expect(ask(question) == sum, "another sum", question);
    ++sums, fitting += fits;
}

// ## All ranks

enum Kind { LOAD = 1, MAP, UNMAP, WARM, FORGET = 12, RESET = 13, CHOOSE = 15, STOP = 17, LOOK = 40 };

struct Rank {
    std::vector<Words> given;         // What its mover got.
    std::vector<bool> said_full;      // Whether it said to that one that there is no memory.
    std::set<uint32_t> slabs;
    std::deque<Words> coming;         // Orders on the link.
    std::deque<Words> replies;        // Replies on the link.
    Words busy;                       // What its mover does.
    std::string left;                 // What is left of the answer that it writes.
    bool full = false, replied = true;
};

size_t runs = 0, orders = 0, refused = 0, early = 0, broken = 0, maps = 0, both_full = 0, stops = 0, least_known = 0;
size_t looks = 0, no_picture = 0, disagreed = 0;

Words list(uint32_t kind, const std::vector<uint32_t>& numbers) {
    Words order{kind, uint32_t(numbers.size() + 1), uint32_t(numbers.size())};
    order.insert(order.end(), numbers.begin(), numbers.end());
    return order;
}

struct Run {
    std::vector<Rank> ranks;
    std::vector<Words> sent;
    uint64_t slab_bytes, floor;
    bool idle = true, ended = false, undoing = false, any_full = false, faulty;
    // Whether the movers have no memory for a picture. They ask each other, so all say the same, but for the `odd` one.
    bool lacks = false;
    size_t odd = ~size_t(0);
    Words now;

    uint64_t free() const {
        const uint64_t some = ds41::kv_vmm::estimate_required_mem_mib(slab_bytes * (1 + below(6)));
        return below(5) == 0 ? below(floor + 1) : floor + some + below(200) + (below(3) ? 100000 : 0);
    }
    bool fits(const Words& order, bool known, uint64_t free) const {
        return order[0] != MAP || ds41::kv_vmm::fits_mem_floor(free, known, floor, slab_bytes * order[2]);
    }

    Words order() const {
        if (sent.empty()) return Words{LOAD, 7, 0, 8192, 77, 2048, uint32_t(below(2)), 3, uint32_t('/' | 'p' << 8 | '0' << 16)};
        switch (below(8)) {
            case 0: case 1: case 2: {
                std::vector<uint32_t> fresh;
                for (uint32_t slab = 0; slab < 30 && fresh.size() < 5; ++slab)
                    if (!ranks[0].slabs.count(slab) && below(3) == 0) fresh.push_back(slab);
                if (!fresh.empty()) return list(MAP, fresh);
                return Words{WARM, 0};
            }
            case 3: {
                std::vector<uint32_t> old;
                for (uint32_t slab : ranks[0].slabs) if (below(2)) old.push_back(slab);
                if (!old.empty()) return list(UNMAP, old);
                return Words{WARM, 0};
            }
            case 4: return list(RESET, {uint32_t(below(4)), uint32_t(4 + below(4))});
            case 5: return list(FORGET, {uint32_t(below(1000))});
            case 6: return Words{CHOOSE, 8, 1, uint32_t(below(8)), uint32_t(below(1000)), 7, 0, 0, 0x3f800000, 0};
            default: {
                if (below(3)) return below(12) ? Words{WARM, 0} : Words{STOP, 0};
                Words look{LOOK, 4 + 588, uint32_t(below(1000)), 1, 1, 588};
                for (int i = 0; i < 588; ++i) look.push_back(uint32_t(below(1u << 30)));
                return look;
            }
        }
    }

    // What a mover says to its order. `full` also if there is memory: another process may just have taken it.
    void answers(Rank& rank) {
        const Words& order = rank.busy;
        Words words{1, 0};
        if (order[0] == MAP && below(6) == 0) words = {2, 0}, rank.full = true;
        else if (order[0] == LOOK) {
            rank.full = lacks != (size_t(&rank - ranks.data()) == odd);
            if (rank.full) words = {2, 0};
        } else if (order[0] == CHOOSE) words = {3, 2, 1, uint32_t(below(129280))};
        if (order[0] == MAP && !rank.full) for (size_t i = 3; i < order.size(); ++i) expect(rank.slabs.insert(order[i]).second, "mapped twice", order);
        if (order[0] == UNMAP) for (size_t i = 3; i < order.size(); ++i) expect(rank.slabs.erase(order[i]) == 1, "wasn't mapped", order);
        rank.left.assign(reinterpret_cast<const char*>(words.data()), words.size() * 4);
    }

    void give(Rank& rank, const Words& order) {
        expect(rank.busy.empty(), "a mover got an order before it answered the last one", order);
        rank.given.push_back(order), rank.busy = order, rank.full = false;
        answers(rank);
        rank.said_full.push_back(rank.full);
    }

    void goes_out(const Words& order, bool own) {
        for (Rank& rank : ranks) expect(rank.replied && rank.busy.empty(), "an order went out too early", order);
        sent.push_back(order), now = order, idle = false, any_full = false;
        lacks = below(3) == 0, odd = below(10) ? ~size_t(0) : below(ranks.size());
        for (size_t i = 0; i < ranks.size(); ++i) {
            if (i > 0) ranks[i].coming.push_back(order);
            ranks[i].replied = i == 0 && !own;
        }
        if (own) give(ranks[0], order);
    }

    // What becomes of an answer.
    void news(const Words& said, uint32_t who) {
        bool all = true;
        for (const Rank& rank : ranks) all = all && rank.replied;
        if (!all) return expect(said == Words{30}, "it should wait", said);
        if (undoing) {
            expect(said == Words{33}, "nobody has the slabs", said);
            undoing = false, idle = true;
        } else if (now[0] == LOOK && odd < ranks.size()) {
            expect(said == Words{34, odd == 0 ? 1u : uint32_t(odd)}, "the ranks don't agree, and it has to end", said);
            nothing_more(), ++disagreed;
        } else if (now[0] == LOOK && any_full) {
            expect(said == Words{33}, "no rank has the picture", said);
            idle = true, ++no_picture;
        } else if (any_full) {
            const bool own = !ranks[0].full;
            Words undo = now;
            undo[0] = UNMAP;
            Words wanted{32, own};
            wanted.insert(wanted.end(), undo.begin(), undo.end());
            expect(said == wanted, "an Unmap should come", said);
            undoing = true;
            size_t many = 0;
            for (const Rank& rank : ranks) many += rank.full;
            both_full += many > 1;
            goes_out(undo, own);
        } else {
            expect(said == Words{31, now[0] == CHOOSE ? 3u : 1u}, "all have done it", said);
            idle = true;
            if (now[0] == STOP) ended = true, ++stops;
        }
        if (!idle) return;
        for (const Rank& rank : ranks) expect(rank.slabs == ranks[0].slabs, "other slabs on rank " + std::to_string(who));
    }

    void decide() {
        Words question{4};
        const bool known = below(20) != 0;
        const uint64_t free = this->free();
        maybe(question, known, free);
        Words next = order();
        if (!idle || below(30) == 0) {
            // Not now, or not that one.
            if (idle) next = sent.empty() ? Words{WARM, 0} : Words{LOAD, 7, 0, 8192, 77, 2048, 0, 1, uint32_t('/')};
            question.insert(question.end(), next.begin(), next.end());
            const Words said = ask(question);
            expect(said == Words{2} || (idle && said == Words{9}), "it isn't time for that", question);
            ++early;
            return;
        }
        question.insert(question.end(), next.begin(), next.end());
        const Words said = ask(question);
        ++orders, maps += next[0] == MAP, looks += next[0] == LOOK;
        if (!fits(next, known, free)) { ++refused; return expect(said == Words{1}, "rank 0 has no memory", said); }
        Words wanted{0};
        wanted.insert(wanted.end(), next.begin(), next.end());
        expect(said == wanted, "it should go out", question);
        goes_out(next, true);
    }

    void arrives(uint32_t who) {
        Rank& rank = ranks[who];
        const Words order = rank.coming.front();
        rank.coming.pop_front();
        const bool known = below(20) != 0, was_full = rank.full;
        const uint64_t free = this->free();
        Words question{7, who};
        maybe(question, known, free);
        question.insert(question.end(), order.begin(), order.end());
        const Words said = ask(question);
        Words reply{0, known ? uint32_t(free) : ~0u};
        if (undoing && was_full) reply[0] = 1, rank.full = false;
        else if (!fits(order, known, free)) reply[0] = 2, rank.full = true, ++refused;
        if (reply[0] != 0) {
            expect(said == Words{21, reply[0], reply[1]}, "it should answer itself", said);
            rank.replies.push_back(reply);
            return;
        }
        Words own = order;
        if (order[0] == LOAD) own[2] = who, own.back() = uint32_t('/' | 'p' << 8 | ('0' + who) << 16);
        Words wanted{20};
        wanted.insert(wanted.end(), own.begin(), own.end());
        expect(said == wanted, "its mover should get it", said);
        give(rank, own);
    }

    void writes(uint32_t who) {
        Rank& rank = ranks[who];
        const size_t size = below(3) ? rank.left.size() : 1 + below(rank.left.size());
        const std::string piece = rank.left.substr(0, size);
        rank.left.erase(0, size);
        const uint64_t free = this->free();
        Words question{8, who};
        maybe(question, true, free);
        if (who == 0) question = {5};
        for (char byte : piece) question.push_back(uint8_t(byte));
        if (who == 0 && rank.left.empty()) rank.busy.clear(), rank.replied = true, any_full = any_full || rank.full;
        const Words said = ask(question);
        if (!rank.left.empty()) return expect(said == Words{10}, "there is more to come", said);
        if (who == 0) return news(said, 0);
        rank.busy.clear();
        const Words reply{rank.full ? 2u : 1u, uint32_t(free)};
        expect(said == Words{23, reply[0], reply[1]}, "another reply", said);
        rank.replies.push_back(reply);
    }

    void replies(uint32_t who) {
        Rank& rank = ranks[who];
        const Words reply = rank.replies.front();
        rank.replies.pop_front();
        rank.replied = true, any_full = any_full || reply[0] == 2;
        news(ask({6, who, reply[0], reply[1]}), who);
    }

    // It has ended.
    void nothing_more() {
        Words again{4};
        maybe(again, true, ~0u);
        again.insert(again.end(), {WARM, 0});
        expect(ask(again) == Words{2}, "nothing goes out any more", again);
        ended = true;
    }

    // One of the ways in which all ends. Afterwards nothing may go out, whatever comes.
    void breaks() {
        ++broken;
        const uint32_t who = uint32_t(1 + below(ranks.size() - 1));
        uint32_t named = who;
        Words said;
        switch (below(6)) {
            case 0: said = ask({6, who, 5, 1}); break;                                    // It failed.
            case 1: said = ask({6, uint32_t(ranks.size() + below(3)), 1, 1}); named = said.size() > 1 ? said[1] : 0; break;
            case 2:
                if (ranks[who].replied) { said = ask({6, who, 1, 1}); break; }            // Nobody asked it.
                [[fallthrough]];
            case 3: named = 0; said = ask({5, 5, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 'x', 0, 0, 0}); // Its own mover failed.
                    // In the middle of another answer, these bytes are nonsense, or a longer answer that never ends.
                    if (!ranks[0].left.empty() && (said == Words{11} || said == Words{10})) said = ask({10}), said = {34, 0};
                    break;
            case 4: {                                                                     // The time is over.
                Words missing;
                for (uint32_t i = 0; i < ranks.size(); ++i) if (!idle && !ranks[i].replied) missing.push_back(i);
                const Words state = ask({9});
                expect(state.size() >= 5 && Words(state.begin() + 5, state.end()) == missing, "others are missing", state);
                expect(state[0] == (!idle && ranks[0].replied), "it isn't only the others", state);
                expect(ask({10}) == missing, "others were missing", missing);
                said = {34, who};
                break;
            }
            default: {                                                                    // Nonsense for another rank.
                Words question{7, who};
                maybe(question, true, 1000000);
                Words order = below(2) ? Words{uint32_t(below(20)), uint32_t(below(3)), uint32_t(below(3))} : Words{};
                question.insert(question.end(), order.begin(), order.end());
                if (order == Words{FORGET, 1, 0}) order.clear(), question.resize(5);  // That is one.
                const Words other = ask(question);
                expect(other == Words{22}, "it is no order", order);
                expect(ask(question) == Words{22}, "it had to end", order);
                ask({10});
                said = {34, who};
            }
        }
        expect(said == Words{34, named}, "it has to end", said);
        nothing_more();
    }

    // Each mover was given all orders in turn, up to some point, but for each `Map` that its rank had no memory for,
    // together with the `Unmap` after it. If the mover itself said `Full`, it was given the `Map`, but not the `Unmap`.
    // After a `Look` without memory nothing comes for it.
    // That is `Deals` in crew/specs/History.antt. The same `Map` may come twice, so all ways to skip some are tried.
    void check_given() const {
        for (size_t who = 0; who < ranks.size(); ++who) {
            const std::vector<Words>& given = ranks[who].given;
            // How many of the given ones the first `i` orders can account for.
            std::vector<std::set<size_t>> found(sent.size() + 1);
            found[0].insert(0);
            bool all = given.empty();
            for (size_t i = 0; i < sent.size(); ++i) {
                Words own = sent[i], undo = sent[i];
                if (own[0] == LOAD && who > 0) own[2] = uint32_t(who), own.back() = uint32_t('/' | 'p' << 8 | ('0' + who) << 16);
                undo[0] = UNMAP;
                const bool undone = sent[i][0] == MAP && i + 1 < sent.size() && sent[i + 1] == undo;
                for (const size_t at : found[i]) {
                    if (undone) found[i + 2].insert(at);
                    if (at == given.size() || given[at] != own) continue;
                    all = all || at + 1 == given.size();
                    if (!ranks[who].said_full[at] || sent[i][0] == LOOK) found[i + 1].insert(at + 1);
                    else if (undone) found[i + 2].insert(at + 1);
                }
            }
            if (all) continue;
            const auto show = [](const char* what, const std::vector<Words>& orders) {
                for (const Words& order : orders) {
                    std::printf("%s", what);
                    for (const uint32_t word : order) std::printf(" %u", word);
                    std::printf("\n");
                }
            };
            show("sent", sent), show("given", given);
            expect(all, "a mover got something else on rank " + std::to_string(who));
        }
    }

    void go() {
        ranks.resize(2 + below(3));
        slab_bytes = below(3) ? uint64_t(2048) * 22784 : 1 + below(uint64_t(1) << 34);
        floor = below(20000), faulty = below(4) == 0;
        Words begin{3, uint32_t(ranks.size() - 1)};
        put(begin, slab_bytes), put(begin, floor);
        expect(ask(begin) == Words{1}, "it should begin");
        const size_t most = 1 + below(60);
        while (!ended && (sent.size() < most || !idle)) {
            if (faulty && below(100) == 0) { breaks(); break; }
            const uint32_t who = uint32_t(below(ranks.size()));
            switch (below(4)) {
                case 0: if (idle || below(10) == 0) decide(); break;
                case 1: if (!ranks[who].coming.empty()) arrives(who); break;
                case 2: if (!ranks[who].left.empty()) writes(who); break;
                default: if (!ranks[who].replies.empty()) replies(who);
            }
        }
        check_given();
        const Words state = ask({9});
        if (idle && !ended) {
            expect(state.size() == 5 && state[0] == 0 && state[1] == !sent.empty(), "it should be idle", state);
            least_known += state[2];
        }
        ++runs;
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) { std::fprintf(stderr, "crew_check COUNT SEED PROGRAM\n"); return 2; }
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    int in[2], out[2];
    if (pipe(in) != 0 || pipe(out) != 0) return 2;
    const pid_t program = fork();
    if (program == 0) {
        dup2(in[0], 0), dup2(out[1], 1);
        for (int file : {in[0], in[1], out[0], out[1]}) close(file);
        execl(argv[3], argv[3], static_cast<char*>(nullptr));
        _exit(127);
    }
    close(in[0]), close(out[1]);
    to_it = in[1], from_it = out[0];
    const size_t count = std::strtoull(argv[1], nullptr, 10);
    for (size_t i = 0; i < count; ++i) {
        for (int j = 0; j < 20; ++j) memory();
        Run().go();
    }
    close(to_it);
    int status = 0;
    waitpid(program, &status, 0);
    expect(status == 0, "the program failed");
    std::printf("%zu texts of /proc/meminfo, of which %zu had a number, and %zu sums, of which %zu fitted\n", texts, numbers, sums, fitting);
    std::printf("%zu runs with %zu orders, %zu of them a Map: %zu times a rank had no memory, and %zu times more than one\n",
                runs, orders, maps, refused, both_full);
    std::printf("%zu of them a Look: %zu times no rank had memory, and %zu times the ranks didn't agree\n",
                looks, no_picture, disagreed);
    std::printf("%zu orders came too early or were wrong, %zu runs broke, %zu ended with Stop, %zu knew the least memory\n",
                early, broken, stops, least_known);
    std::printf("[PASS]\n");
    return 0;
}
