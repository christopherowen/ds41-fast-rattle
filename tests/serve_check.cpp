// Plays the GPUs of four ranks for the step loop, and checks that each request gets the model's tokens.
//
//   g++ -std=c++17 -O2 serve_check.cpp -o serve_check && ./serve_check REQUESTS SEED ./serve_run [copy|cell|draft|piece|word|fault|join]
//
// The model here is a toy, but it depends on all that a slot has: an entry of a page is a hash of the entries before it
// and of its own tokens, and a token is a hash of all entries. A part finds them only through the page tables that the
// engine gave it, and the parts of a pass run in any order. So a page that is wrong, stale, shared by mistake or not
// copied changes the tokens. What each request should get is computed apart from that, one token at a time.
//
// Each rank has pages of its own with other entries, and each token depends on those of all four. Rank 0 does what the
// step loop says. The others do only what they find in the messages that rank 0 has for them.
//
// A chunk may also run in pieces, with other passes between them. Here a piece is some of its rows, and not some layers of
// all: 20 of 21 parts of them after layer 20, and the last rows with the end. Each piece finds what the ones before it wrote
// only in the pages, and the entries of the rows that didn't run yet are garbage until then.
//
// In half of the schedules a row of a part has numbers that aren't any now and then. No token comes from it or from a later
// row of its part, and what they wrote is garbage. If the request needs such a token it must end there with an error, and
// nobody may read what it wrote.
//
// Some schedules mostly have one request at a time, and try branches with it: other tokens in place of its drafts. A branch
// finds the text before the pass through its own tables, and the rows since then in its slot, and writes only to its own
// pages. If it wins, its rows are copied to its slot. The messages to the other ranks don't have branches yet. All ranks
// take them from what rank 0 says.
//
// The last argument breaks something now and then, to see that this notices: it leaves a copy out, changes an entry that
// a slot has, takes a draft that the model wouldn't give for the model's token, changes an entry that a chunk wrote
// before another pass, changes a bit of a message to another rank, gives a token for a row without numbers, or doesn't copy
// the last row of a branch that won. The first two, the fourth and the last do so on any rank.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <signal.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using u32 = uint32_t;
using u64 = uint64_t;
using List = std::vector<u32>;

static u64 mix(u64 a, u64 b) {
    u64 x = (a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2))) * 0xff51afd7ed558ccdull;
    x = (x ^ (x >> 33)) * 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 29);
}

// ---- The model

static const int kRanks = 4;

// What one rank has of a slot.
struct State {
    std::array<u64, 4> sums{1, 2, 3, 4};
    explicit State(int rank) { for (u64 &sum : sums) sum += 10 * rank; }
    // Adds the token at `at`, and gives the entries that it completes.
    void add(u32 at, u32 before, u32 token, u64 entries[4]) {
        for (int source = 0; source < 4; ++source) {
            if (source < 3 && at % 2 == 0) continue;
            entries[source] = mix(mix(sums[source], source), source < 3 ? (u64)before << 32 | token : token);
            sums[source] = mix(sums[source], entries[source]);
        }
    }
    // Its share of the next token. All ranks add theirs up.
    u64 next(u32 last) const { return mix(mix(mix(sums[0], sums[1]), mix(sums[2], sums[3])), last); }
};

// The request in a slot waits until another one has computed `kept` tokens.
struct Hold { int donor = -1; u32 slot = 0, kept = 0; };

struct Request {
    List prompt, given;
    u32 most = 0, stop = 0;
    bool has_stop = false;
    List wanted;       // what the model gives
    u32 reason = 0;
    int slot = -1;
    u32 held = 0;
    bool seen = false, done = false;
};

static void run_model(Request &one, u32 words) {
    std::vector<State> states;
    for (int rank = 0; rank < kRanks; ++rank) states.emplace_back(rank);
    u32 at = 0, before = 0;
    u64 entries[4];
    auto add = [&](u32 token) { for (State &state : states) state.add(at, before, token, entries); ++at; before = token; };
    for (u32 token : one.prompt) add(token);
    while (true) {
        u64 sum = 0;
        for (const State &state : states) sum += state.next(before);
        u32 token = sum % words;
        one.wanted.push_back(token);
        if (one.has_stop && token == one.stop) { one.reason = 1; return; }
        if (one.wanted.size() == one.most) { one.reason = 2; return; }
        add(token);
    }
}

// ---- The engine

struct Program {
    int to, from;
    explicit Program(const char *path) {
        int in[2], out[2];
        if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC)) exit(2);
        if (fork() == 0) {
            dup2(in[0], 0); dup2(out[1], 1);
            execl(path, path, (char *)nullptr);
            _exit(127);
        }
        close(in[0]); close(out[1]);
        to = in[1]; from = out[0];
    }
    void all(bool out, void *data, size_t size) {
        char *p = (char *)data;
        while (size) {
            ssize_t n = out ? write(to, p, size) : read(from, p, size);
            if (n <= 0) { printf("the engine ended\n"); exit(1); }
            p += n; size -= n;
        }
    }
    void send(const List &message) {
        u32 count = message.size();
        List framed{count};
        framed.insert(framed.end(), message.begin(), message.end());
        all(true, framed.data(), 4 * framed.size());
    }
    List receive() {
        u32 count;
        all(false, &count, 4);
        List message(count);
        all(false, message.data(), 4 * (size_t)count);
        return message;
    }
    // Whether it ended well.
    bool ends() {
        close(to);
        int status = 0;
        wait(&status);
        return status == 0;
    }
};
static void put(List &message, const List &list) {
    message.push_back(list.size());
    message.insert(message.end(), list.begin(), list.end());
}
struct Reader {
    const List &all;
    size_t at = 0;
    u32 one() { if (at >= all.size()) { printf("a short answer\n"); exit(1); } return all[at++]; }
    List list() { List some(one()); for (u32 &x : some) x = one(); return some; }
};

// ---- The GPUs

static std::vector<std::array<u64, 64>> pages[kRanks];
static std::array<u64, 64> &page(int rank, u32 id) {
    auto &all = pages[rank];
    while (all.size() <= id) {
        all.emplace_back();
        for (u64 &x : all.back()) x = mix(all.size(), 77 + rank);
    }
    return all[id];
}

// What stands for the token of a row whose numbers aren't any.
static const u32 kNone = ~0u;

struct Part { u32 slot, from; List tokens, drafts; List tables[4]; };
// Another token in place of the draft `depth` of a part.
struct Branch { u32 depth = 0; Part part; List copies; };
struct Try { u32 depth, token; List drafts; };

static u64 &entry(int rank, const Part &part, int source, u32 i) {
    if (i / 64 >= part.tables[source].size()) { printf("no page for entry %u of slot %u\n", i, part.slot); exit(1); }
    return page(rank, part.tables[source][i / 64])[i % 64];
}

// Runs the rows of a part on a rank, from the `first` one, and until `end` if it is a piece. Gives its share of the tokens.
static std::vector<u64> run_part(int rank, const Part &part, u32 before, u32 first = 0, u32 end = ~0u) {
    State state(rank);
    const u32 start = part.from + first;
    if (first) before = part.tokens[first - 1];
    for (int source = 0; source < 4; ++source)
        for (u32 i = 0; i < (source < 3 ? start / 2 : start); ++i)
            state.sums[source] = mix(state.sums[source], entry(rank, part, source, i));
    List rows = part.tokens;
    std::vector<u64> given;
    rows.insert(rows.end(), part.drafts.begin(), part.drafts.end());
    for (u32 row = first; row < rows.size() && row < end; ++row) {
        u32 at = part.from + row;
        u64 entries[4];
        state.add(at, before, rows[row], entries);
        for (int source = 0; source < 4; ++source)
            if (source == 3 || at % 2) entry(rank, part, source, source < 3 ? at / 2 : at) = entries[source];
        before = rows[row];
        if (row + 1 >= part.tokens.size()) given.push_back(state.next(before));
    }
    return given;
}

static u32 entries_of(int source, u32 rows) { return source < 3 ? rows / 2 : rows; }

// Runs the rows of a branch on a rank, after those of its part.
static std::vector<u64> run_branch(int rank, const Part &own, u32 depth, const Part &branch) {
    State state(rank);
    const u32 rows = own.tokens.size() + depth;
    for (int source = 0; source < 4; ++source)
        for (u32 i = 0; i < entries_of(source, own.from + rows); ++i)
            state.sums[source] = mix(state.sums[source], entry(rank, i < entries_of(source, own.from) ? branch : own, source, i));
    u32 before = depth ? own.drafts[depth - 1] : own.tokens.back();
    List its = branch.tokens;
    its.insert(its.end(), branch.drafts.begin(), branch.drafts.end());
    std::vector<u64> given;
    for (u32 row = 0; row < its.size(); ++row) {
        const u32 at = own.from + rows + row;
        u64 entries[4];
        state.add(at, before, its[row], entries);
        for (int source = 0; source < 4; ++source)
            if (source == 3 || at % 2) entry(rank, branch, source, source < 3 ? at / 2 : at) = entries[source];
        before = its[row];
        given.push_back(state.next(before));
    }
    return given;
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    signal(SIGPIPE, SIG_IGN);
    size_t count = strtoull(argv[1], nullptr, 10);
    std::mt19937_64 random(strtoull(argv[2], nullptr, 10));
    std::string breaks = argc > 4 ? argv[4] : "";
    auto below = [&](u64 n) { return (u32)(random() % n); };
    std::vector<Program> ranks;
    for (int rank = 0; rank < kRanks; ++rank) ranks.emplace_back(argv[3]);
    auto send = [&](const List &message) { ranks[0].send(message); };
    auto receive = [&]() { return ranks[0].receive(); };

    // A few schedules have chunks that are long enough for a last piece of their own.
    const bool large = below(12) == 0;
    u32 slots = 1 + below(8), capacity = large ? 6000 + below(8000) : 60 + below(3000), words = 2 + below(40);
    // Half of the schedules leave it to `step` what runs.
    const bool turns = below(2);
    const bool spoils = below(2);
    // Whether there is mostly one request at a time, so that it may have branches.
    const bool alone = below(3) == 0;
    const u32 least = below(8) ? 1 + below(large ? 3000 : 60) : 4000;
    send({slots, capacity, turns, below(2), below(12), below(100), 1 + below(6), 1 + below(large ? 5000 : 150), least, below(3) ? 0 : below(3000000)});
    receive();
    for (int rank = 1; rank < kRanks; ++rank) { ranks[rank].send({slots, 0, 2}); ranks[rank].receive(); }
    std::vector<Request> requests;
    std::vector<List> texts(slots);
    std::vector<int> running(slots, -1);
    std::vector<Hold> holds(slots);
    // The chunk that is under way, how many of its rows ran, the next layer, and how many passes it has waited.
    Part chunk, chunks[kRanks];
    size_t told = 0;
    bool begun = false;
    u32 ran = 0, layer = 0, passed = 0, now = 0;
    size_t begins = 0, pieces = 0, dropped = 0, between = 0;
    size_t waited = 0, went_on = 0, passes = 0, parts_run = 0, tokens = 0, refused = 0, shared = 0, copies = 0, drafted = 0, kept_drafts = 0, broken = 0, bad = 0, done = 0, cancelled = 0, spoilt = 0, faults = 0, branched = 0, wins = 0, won_rows = 0;
    auto wrong = [&](const char *what, size_t id) {
        if (bad++ < 5) printf("request %zu: %s\n", id, what);
    };
    // What the engine says of a request that it admits: its slot, which choice, and the pages to copy.
    auto admitted = [&](Reader &reader, int id) {
        u32 slot = reader.one();
        reader.one();
        if (slot >= slots || running[slot] >= 0) { wrong("got a slot that runs", id); exit(1); }
        List pairs(2 * (size_t)reader.one());
        for (u32 &x : pairs) x = reader.one();
        // All at once: what is copied is what was there before.
        std::vector<std::array<u64, 64>> sources;
        for (size_t i = 0; i < pairs.size(); i += 2) sources.push_back(page(0, pairs[i]));
        for (size_t i = 0; i < pairs.size(); i += 2) {
            ++copies;
            if (breaks == "copy" && below(20) == 0) { ++broken; continue; }
            page(0, pairs[i + 1]) = sources[i / 2];
        }
        running[slot] = id;
        holds[slot] = {};
        return slot;
    };
    auto computed = [&](const Request &one) { return one.seen ? one.held : 0; };
    while (done < count && bad < 100) {
        const bool nobody = std::count(running.begin(), running.end(), -1) == (long)slots;
        if (requests.size() < count && below(3) == 0 && (!alone || nobody || below(40) == 0)) {
            Request one;
            u32 like = below(slots);
            if (below(4) && texts[like].size()) {
                u32 n = 1 + below(texts[like].size());
                one.prompt.assign(texts[like].begin(), texts[like].begin() + n);
            }
            if (large && below(8) == 0) for (u32 left = 2000 + below(4000); left; --left) one.prompt.push_back(below(words));
            for (u32 left = below(one.prompt.empty() ? 200 : 40) + (one.prompt.empty() ? 1 : 0); left; --left) one.prompt.push_back(below(words));
            one.most = 1 + below(below(5) ? 30 : 200);
            one.has_stop = below(2);
            one.stop = one.has_stop ? below(words) : 0;
            // Most of these name what is there, and some don't.
            List message{0, (u32)requests.size(), one.most, one.has_stop, one.stop};
            put(message, one.prompt);
            u32 choices = below(4);
            message.push_back(choices);
            for (; choices; --choices) {
                u32 slot = below(5) ? like : below(slots + 1), same = 0;
                if (slot < slots)
                    while (same < texts[slot].size() && same < one.prompt.size() && texts[slot][same] == one.prompt[same]) ++same;
                u32 some = below(6) ? (same ? below(same + 1) : 0) : below(400);
                message.push_back(below(3)); message.push_back(slot); message.push_back(some);
            }
            send(message);
            List answer = receive();
            Reader reader{answer};
            u64 promised = one.prompt.size() + one.most, active = 0;
            for (int id : running) if (id >= 0) promised += requests[id].prompt.size() + requests[id].most, ++active;
            bool fits = active < slots && promised <= capacity, got = reader.one() == 1;
            if (fits != got) wrong(fits ? "refused without a reason" : "admitted beyond the capacity", requests.size());
            if (!got) { ++refused; }
            else {
                one.slot = admitted(reader, requests.size());
                run_model(one, words);
                texts[one.slot] = one.prompt;
                requests.push_back(one);
                // It may wait for one that still reads its prompt, which begins alike.
                u32 donor = below(5) ? like : below(slots), same = 0;
                const int leader = running[donor];
                if (turns && leader >= 0 && (int)donor != one.slot && below(4)) {
                    const Request &other = requests[leader];
                    while (same < other.prompt.size() && same + 1 < one.prompt.size() && other.prompt[same] == one.prompt[same]) ++same;
                    u32 kept = below(5) ? same : below(100);
                    send({4, (u32)one.slot, donor, kept});
                    bool waits = other.given.empty() && holds[donor].donor < 0 && computed(other) < kept;
                    if (!other.seen) {
                        // What it shares from the start isn't known here before its first pass.
                        List answer = receive();
                        if (answer == List{1u}) holds[one.slot] = {leader, donor, kept}, ++waited;
                        else if (answer != List{0u} || (holds[donor].donor < 0 && kept >= other.prompt.size())) wrong("doesn't wait", requests.size());
                    } else {
                        if (receive() != List{waits}) wrong("waits without a reason, or doesn't", requests.size());
                        if (waits) holds[one.slot] = {leader, donor, kept}, ++waited;
                    }
                }
            }
            continue;
        }
        if (below(60) == 0) {
            u32 slot = below(slots + 1);
            bool runs = slot < slots && running[slot] >= 0;
            const bool its_chunk = runs && begun && chunk.slot == slot;
            if (its_chunk && !turns) {
                // First the GPU has to drop it.
                send({3, slot, 1});
                if (receive() != List{0u}) wrong("cancelled a chunk that runs", slot);
                send({8});
                receive();
            }
            send({3, slot, below(4) != 0});
            List answer = receive();
            if (answer != List{runs}) wrong("cancelled what doesn't run, or didn't", slot);
            if (its_chunk) begun = false, ++dropped;
            if (runs) { requests[running[slot]].done = true; running[slot] = -1; ++done; ++cancelled; }
            continue;
        }
        if (turns) {
            // Those whose wait is over begin again, mostly from what the other one has now.
            send({5});
            List over = receive(), expected;
            for (u32 slot = 0; slot < slots; ++slot) {
                const Hold &hold = holds[slot];
                if (running[slot] < 0 || hold.donor < 0) continue;
                const Request &other = requests[hold.donor];
                if (running[hold.slot] != hold.donor || !other.given.empty() || (other.seen && other.held >= hold.kept)) expected.push_back(slot);
            }
            for (u32 slot : expected) if (!std::count(over.begin(), over.end(), slot)) wrong("waits for nothing", running[slot]);
            for (u32 slot : over) {
                if (slot >= slots || running[slot] < 0 || holds[slot].donor < 0) { if (slot >= slots) wrong("no slot waited", slot); continue; }
                const bool known = requests[holds[slot].donor].seen;
                if (known && !std::count(expected.begin(), expected.end(), slot)) { wrong("its wait ended too early", running[slot]); continue; }
                const Hold hold = holds[slot];
                const int id = running[slot];
                send({6, slot, 1, below(2), hold.slot, hold.kept});
                List answer = receive();
                Reader reader{answer};
                if (reader.one() != 1) { wrong("couldn't begin again", id); return 1; }
                running[slot] = -1;
                holds[slot] = {};
                u32 now = admitted(reader, id);
                List text = texts[slot];
                requests[id].slot = now;
                texts[now] = text;
                ++went_on;
            }
        }
        // The GPU runs so many layers of the chunk that was begun.
        auto run_layers = [&](u32 to) {
            const List &text = texts[chunk.slot];
            const u32 rows = chunk.tokens.size(), end = std::max<u32>(ran, (u64)rows * to / 21);
            for (int rank = 0; rank < kRanks; ++rank) {
                run_part(rank, chunks[rank], chunk.from ? text[chunk.from - 1] : 0, ran, end);
                // The layers after these didn't write yet, so what is there may be anything.
                for (u32 at = chunk.from + end; at < chunk.from + rows; ++at)
                    if (below(3) == 0) entry(rank, chunks[rank], 3, at) = random();
            }
            ran = end; layer = to; ++pieces;
            if (breaks == "piece" && ran && below(10) == 0) { ++broken; const u32 rank = below(kRanks); entry(rank, chunks[rank], 3, chunk.from + below(ran)) ^= 1; }
        };
        auto read_part = [&](Reader &reader) {
            Part part;
            part.slot = reader.one(); part.from = reader.one();
            part.tokens = reader.list(); part.drafts = reader.list();
            for (List &table : part.tables) table = reader.list();
            return part;
        };
        // Each other rank gets the message for a pass, copies its pages and finds its parts.
        auto tell = [&](u32 kind, u32 from, u32 to, std::vector<Part> parts, const std::vector<Branch> &branches = {}) {
            const List message = receive();
            for (const Branch &one : branches) parts.push_back(one.part);
            std::vector<std::vector<Part>> all{parts};
            told += message.size();
            for (int rank = 1; rank < kRanks; ++rank) {
                List sent = message;
                if (breaks == "word" && below(100) == 0) { ++broken; sent[below(sent.size())] ^= 1u << below(4); }
                ranks[rank].send(sent);
                const List answer = ranks[rank].receive();
                Reader reader{answer};
                if (reader.one() != 1) { wrong("a rank can't read its message", rank); exit(1); }
                if (reader.one() != kind || reader.one() != from || reader.one() != to) { wrong("a rank does another pass", rank); exit(1); }
                for (u32 left = reader.one(); left; --left) {
                    const u32 source = reader.one(), target = reader.one();
                    if (breaks == "copy" && below(20) == 0) { ++broken; continue; }
                    const std::array<u64, 64> copied = page(rank, source);
                    page(rank, target) = copied;
                }
                std::vector<Part> its(reader.one());
                for (Part &part : its) part = read_part(reader);
                if (its.size() != parts.size()) { wrong("a rank has other parts", rank); exit(1); }
                all.push_back(its);
            }
            return all;
        };
        auto check_part = [&](const Part &part) {
            if (part.slot >= slots || running[part.slot] < 0) { wrong("a part of no request", part.slot); exit(1); }
            Request &one = requests[running[part.slot]];
            const List &text = texts[part.slot];
            if (one.seen && part.from != one.held) wrong("it has other rows than it ran", running[part.slot]);
            if (!one.seen) shared += part.from > 0;
            one.seen = true; one.held = part.from;
            if (part.from + part.tokens.size() > text.size() || !std::equal(part.tokens.begin(), part.tokens.end(), text.begin() + part.from)) {
                wrong("a part has other tokens than the text", running[part.slot]); exit(1);
            }
        };
        if (!turns && below(4) == 0) {
            if (begun && below(3)) {
                if (layer < 20) run_layers(layer + 1 + below(20 - layer));
                if (below(8) == 0) { send({8}); receive(); begun = false; ++dropped; }
            } else {
                u32 slot = below(slots + 1), rows = below(4) ? 1 + below(300) : below(3);
                bool can = !begun && slot < slots && running[slot] >= 0 && rows;
                send({7, slot, rows});
                List answer = receive();
                Reader reader{answer};
                if ((reader.one() == 1) != can) wrong(can ? "didn't begin a chunk" : "began a chunk that can't run", slot);
                if (answer[0]) {
                    chunk = read_part(reader); begun = true; ran = layer = 0; ++begins;
                    check_part(chunk);
                    if (chunk.slot != slot || !chunk.drafts.empty()) wrong("another chunk", slot);
                    if (chunk.tokens.size() != std::min<size_t>(rows, texts[slot].size() - chunk.from)) wrong("a chunk with other rows", slot);
                    const auto theirs = tell(3, 0, 0, {chunk});
                    for (int rank = 0; rank < kRanks; ++rank) chunks[rank] = theirs[rank][0];
                }
            }
            continue;
        }
        const bool ends = begun && below(4) == 0;
        now += below(40000);
        List message = turns ? List{2, below(4) != 0, now, below(3) ? below(600000) : 0, below(2)} : List{1, below(4) != 0, ends};
        // Branches for a request, whether they can run or not. Many begin with the token that the model gives.
        std::vector<Try> tries;
        for (u32 left = alone || below(8) == 0 ? below(7) : 0, slot = below(slots); left; --left) {
            for (u32 other = 0; alone && other < slots; ++other) if (running[other] >= 0) slot = other;
            Try one{below(9), below(words), {}};
            const Request *of = running[slot] >= 0 ? &requests[running[slot]] : nullptr;
            auto real = [&](size_t i) { i += of->given.size(); return i < of->wanted.size() ? of->wanted[i] : below(words); };
            if (of && below(4)) one.token = real(one.depth);
            for (u32 i = 0, some = below(4); i < some; ++i) one.drafts.push_back(of && below(6) ? real(one.depth + 1 + i) : below(words));
            tries.push_back(one);
        }
        message.push_back(tries.size());
        for (const Try &one : tries) { message.push_back(one.depth); message.push_back(one.token); put(message, one.drafts); }
        // Some prompts may have a limit for their next chunk.
        List firsts;
        for (u32 slot = 0; turns && slot < slots; ++slot) firsts.push_back(below(4) ? 0 : 1 + below(200));
        if (turns) put(message, firsts);
        for (u32 slot = 0; slot < slots; ++slot) {
            static const u32 sizes[] = {0, 1, 2, 7, 64, 100, 4000};
            u32 rows = sizes[below(7)];
            List drafts;
            if (running[slot] >= 0) {
                const Request &one = requests[running[slot]];
                for (u32 i = 0, left = below(8); i < left; ++i) {
                    size_t at = one.given.size() + i;
                    drafts.push_back(below(6) && at < one.wanted.size() ? one.wanted[at] : below(words));
                }
            }
            if (!turns) message.push_back(rows);
            put(message, drafts);
        }
        auto check_first = [&](const Part &part) {
            const Request &one = requests[running[part.slot]];
            if (turns && one.given.empty() && firsts[part.slot] && part.tokens.size() > firsts[part.slot]) wrong("a chunk is longer than it may be", part.slot);
        };
        send(message);
        List answer = receive();
        Reader reader{answer};
        u32 what = 0, from = 0;
        if (turns && reader.one() == 1) {
            from = reader.one();
            const u32 to = reader.one();
            if (reader.one() != 1) { wrong("layers of no chunk", passes); break; }
            Part part = read_part(reader);
            check_part(part);
            if (holds[part.slot].donor >= 0) wrong("begins although it waits", part.slot);
            if (!requests[running[part.slot]].given.empty()) wrong("a chunk of a request that makes tokens", part.slot);
            if (begun) {
                if (part.slot != chunk.slot || part.from != chunk.from || part.tokens != chunk.tokens) { wrong("another chunk", part.slot); break; }
                for (int source = 0; source < 4; ++source) if (part.tables[source] != chunk.tables[source]) wrong("the chunk has other pages now", part.slot);
            } else ran = layer = 0, ++begins, check_first(part);
            if (from != layer || to <= from || to > 20) wrong("a piece of other layers", part.slot);
            if (part.tokens.size() < least) wrong("a short chunk stops", part.slot);
            const auto theirs = tell(3, from, to, {part});
            for (int rank = 0; rank < kRanks; ++rank) chunks[rank] = theirs[rank][0];
            chunk = part; begun = true; passed = 0;
            run_layers(to);
            send({1 + below(200000)});
            receive();
            continue;
        }
        if (turns) { what = reader.one(); from = reader.one(); }
        const bool last = turns ? what == 2 : ends;
        if (last && (!begun || (turns && from != layer))) { wrong("the end of no chunk", passes); break; }
        std::vector<Part> parts(reader.one());
        for (Part &part : parts) part = read_part(reader);
        std::vector<Branch> branches(reader.one());
        for (Branch &branch : branches) {
            branch.depth = reader.one();
            branch.part = read_part(reader);
            branch.copies.resize(2 * (size_t)reader.one());
            for (u32 &x : branch.copies) x = reader.one();
        }
        // Rank 0 copies the pages of all branches at once, and the others one by one.
        std::vector<std::pair<u32, std::array<u64, 64>>> made;
        for (const Branch &one : branches)
            for (size_t i = 0; i < one.copies.size(); i += 2) made.push_back({one.copies[i + 1], page(0, one.copies[i])});
        const auto theirs = tell(what, from, 0, parts, branches);
        if (branches.size()) {
            // Each is one that was asked for, with a slot of its own that nobody uses.
            if (parts.size() != 1 || parts[0].tokens.size() != 1 || branches.size() > 4) { wrong("branches of another pass", passes); break; }
            std::vector<std::array<u32, 2>> seen;
            List taken;
            for (size_t i = 0; i < branches.size(); ++i) {
                const Branch &one = branches[i];
                const Part &own = parts[0];
                if (one.part.slot >= slots || running[one.part.slot] >= 0 || std::count(taken.begin(), taken.end(), one.part.slot)) wrong("a branch has a slot that is used", one.part.slot);
                taken.push_back(one.part.slot);
                if (one.depth >= own.drafts.size() || one.part.tokens.size() != 1 || one.part.from != own.from + 1 + one.depth) { wrong("a branch begins elsewhere", i); return 1; }
                if (own.drafts[one.depth] == one.part.tokens[0]) wrong("a branch has the draft's token", i);
                const std::array<u32, 2> what{one.depth, one.part.tokens[0]};
                if (std::count(seen.begin(), seen.end(), what)) wrong("a branch twice", i);
                seen.push_back(what);
                bool asked = false;
                for (const Try &its : tries)
                    asked |= its.depth == one.depth && its.token == what[1] && one.part.drafts.size() <= its.drafts.size()
                        && std::equal(one.part.drafts.begin(), one.part.drafts.end(), its.drafts.begin());
                if (!asked || one.part.drafts.size() > (i ? 0 : 2)) wrong("a branch that nobody asked for", i);
            }
            for (const auto &[to, those] : made) {
                ++copies;
                if (breaks == "copy" && below(20) == 0) { ++broken; continue; }
                page(0, to) = those;
            }
            branched += branches.size();
        }
        if (begun) {
            size_t its = 0;
            for (const Part &part : parts) its += part.slot == chunk.slot;
            if (its != last) wrong("the chunk runs in another pass, or not in its own", chunk.slot);
            between += !last;
        }
        ++passes;
        if (turns) {
            // Each request whose prompt is read has to be there, and something has to run if there is a request.
            size_t reading = 0, making = 0, made = 0;
            if (begun && !last && what != 1) wrong("a new turn before the chunk ends", passes);
            passed = what == 1 ? passed + 1 : 0;
            if (passed > 3) wrong("the prompts wait too long", passes);
            for (u32 slot = 0; slot < slots; ++slot) if (running[slot] >= 0) ++(requests[running[slot]].given.empty() ? reading : making);
            for (const Part &part : parts) if (part.slot < slots && holds[part.slot].donor >= 0) wrong("runs although it waits", part.slot);
            for (const Part &part : parts) made += part.slot < slots && running[part.slot] >= 0 && !requests[running[part.slot]].given.empty();
            if (last ? made || parts.size() != 1 : made != making) wrong("a request that makes tokens doesn't run, or runs with a chunk", passes);
            if (what == 1 && made != parts.size()) wrong("a prompt runs with the others", passes);
            if (parts.empty() && reading + making) wrong("nothing runs", passes);
        }
        // What rows wrote from this one on is garbage.
        auto spoil = [&](size_t i, u32 row) {
            for (int rank = 0; rank < kRanks; ++rank) {
                const Part &its = theirs[rank][i];
                for (u32 at = its.from + row; at < its.from + its.tokens.size() + its.drafts.size(); ++at)
                    for (int source = 0; source < 4; ++source)
                        if (source == 3 || at % 2) entry(rank, its, source, source < 3 ? at / 2 : at) = random();
            }
        };
        std::vector<List> given(parts.size());
        std::vector<size_t> order(parts.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), random);
        for (size_t i : order) {
            const Part &part = parts[i];
            check_part(part);
            const List &text = texts[part.slot];
            const bool rest = last && part.slot == chunk.slot;
            if (!rest) check_first(part);
            if (rest && (part.from != chunk.from || part.tokens != chunk.tokens || !part.drafts.empty())) { wrong("another chunk ends", part.slot); return 1; }
            for (int source = 0; rest && source < 4; ++source) if (part.tables[source] != chunk.tables[source]) wrong("the chunk has other pages now", part.slot);
            std::vector<u64> sums;
            for (int rank = 0; rank < kRanks; ++rank) {
                const Part &its = theirs[rank][i];
                if (breaks == "cell" && its.from && below(800) == 0) { ++broken; entry(rank, its, 3, below(its.from)) ^= 1; }
                const std::vector<u64> share = run_part(rank, its, part.from ? text[part.from - 1] : 0, rest ? ran : 0);
                if (rank && share.size() != sums.size()) { wrong("a rank has other rows", rank); return 1; }
                sums.resize(share.size());
                for (size_t at = 0; at < share.size(); ++at) sums[at] += share[at];
            }
            for (u64 sum : sums) given[i].push_back(sum % words);
            if (breaks == "draft" && part.drafts.size() && part.drafts[0] != given[i][0] && below(20) == 0) { ++broken; given[i][0] = part.drafts[0]; }
            if (spoils && below(60) == 0) {
                const u32 row = below(part.tokens.size() + part.drafts.size());
                ++spoilt;
                spoil(i, row);
                for (u32 at = row < part.tokens.size() ? 0 : row + 1 - part.tokens.size(); at < given[i].size(); ++at) given[i][at] = kNone;
                if (breaks == "fault") { ++broken; for (u32 &token : given[i]) if (token == kNone) token = below(words); }
            }
        }
        std::vector<List> forked(branches.size());
        order.resize(branches.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), random);
        for (size_t i : order) {
            const Branch &one = branches[i];
            std::vector<u64> sums(1 + one.part.drafts.size());
            for (int rank = 0; rank < kRanks; ++rank) {
                const std::vector<u64> share = run_branch(rank, theirs[rank][0], one.depth, theirs[rank][parts.size() + i]);
                for (size_t at = 0; at < sums.size(); ++at) sums[at] += share[at];
            }
            for (u64 sum : sums) forked[i].push_back(sum % words);
            // After a bad row all are bad. It may also be the branch's own.
            u32 good = given[0][one.depth] == kNone ? 0 : sums.size();
            if (good && spoils && below(20) == 0) good = below(good), ++spoilt;
            for (int rank = 0; rank < kRanks; ++rank)
                for (u32 at = one.part.from + good; at < one.part.from + sums.size(); ++at)
                    for (int source = 0; source < 4; ++source)
                        if (source == 3 || at % 2) entry(rank, theirs[rank][parts.size() + i], source, source < 3 ? at / 2 : at) = random();
            for (u32 at = good; at < sums.size(); ++at) forked[i][at] = breaks == "fault" ? (++broken, below(words)) : kNone;
        }
        if (last) begun = false;
        message = {1 + below(200000), (u32)given.size()};
        for (const List &list : given) put(message, list);
        message.push_back(forked.size());
        for (const List &list : forked) put(message, list);
        send(message);
        answer = receive();
        Reader more{answer};
        if (more.one() != parts.size()) { wrong("not one answer for each part", 0); break; }
        int winner = -1;
        u32 stays = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            const Part &part = parts[i];
            u32 id = more.one();
            List got = more.list();
            u32 reason = more.one();
            ++parts_run; tokens += got.size(); drafted += part.drafts.size();
            if (id != (u32)running[part.slot]) { wrong("the answer of another request", running[part.slot]); return 1; }
            Request &one = requests[id];
            bool reaches = part.from + part.tokens.size() == texts[part.slot].size();
            // The tokens as long as they are the drafts, and the first one that isn't.
            List walked;
            bool lacks = !reaches && given[i][0] == kNone;
            for (size_t at = 0; reaches; ++at) {
                if (at >= given[i].size() || given[i][at] == kNone) { lacks = true; break; }
                walked.push_back(given[i][at]);
                if (one.has_stop && given[i][at] == one.stop) break;
                if (one.given.size() + walked.size() >= one.most) break;
                if (at >= part.drafts.size() || part.drafts[at] != given[i][at]) break;
            }
            // If it isn't over there, a branch that begins with the last token goes on.
            const auto over = [&] { return (one.has_stop && walked.back() == one.stop) || one.given.size() + walked.size() >= one.most; };
            for (size_t which = 0; reaches && !lacks && !over() && which < branches.size(); ++which) {
                const Branch &its = branches[which];
                if (its.depth + 1 != walked.size() || its.part.tokens[0] != walked.back()) continue;
                for (size_t at = 0;; ++at) {
                    if (forked[which][at] == kNone) { lacks = true; break; }
                    walked.push_back(forked[which][at]);
                    if (over() || at >= its.part.drafts.size() || its.part.drafts[at] != walked.back()) break;
                }
                if (!lacks) winner = which, stays = walked.size() - its.depth - 1;
                break;
            }
            if (got != walked) wrong("other tokens than those that count", id);
            kept_drafts += got.size() > 1 ? got.size() - 1 : 0;
            one.held = part.from + part.tokens.size() + (got.empty() ? 0 : got.size() - 1);
            one.given.insert(one.given.end(), got.begin(), got.end());
            texts[part.slot].insert(texts[part.slot].end(), got.begin(), got.end());
            if (one.given.size() > one.wanted.size() || !std::equal(one.given.begin(), one.given.end(), one.wanted.begin())) wrong("other tokens than the model's", id);
            bool ends = one.given.size() >= one.wanted.size();
            if (lacks) { ++faults; spoil(i, 0); }
            if (reason != (lacks ? 3 : ends ? one.reason : 0)) wrong("it ends for another reason", id);
            if (reason) { running[part.slot] = -1; one.done = true; ++done; }
        }
        const List won = more.one() ? List{more.one(), more.one()} : List{};
        if (won != (winner < 0 ? List{} : List{branches[winner].part.slot, stays})) { wrong("another branch wins", passes); break; }
        if (winner >= 0) {
            ++wins; won_rows += stays;
            const Branch &its = branches[winner];
            for (int rank = 0; rank < kRanks; ++rank) {
                u32 rows = stays;
                // If the request is over, nobody may read them again.
                if (breaks == "join" && running[parts[0].slot] >= 0 && below(8) == 0) ++broken, --rows;
                for (int source = 0; source < 4; ++source)
                    for (u32 at = entries_of(source, its.part.from); at < entries_of(source, its.part.from + rows); ++at)
                        entry(rank, theirs[rank][0], source, at) = entry(rank, theirs[rank][parts.size() + winner], source, at);
            }
        }
        if (passes > 400 * count + 100000) { wrong("it doesn't end", 0); break; }
    }
    int status = 0;
    for (Program &rank : ranks) status += !rank.ends();
    if (status) ++bad;
    printf("%zu requests in %u slots of %u tokens, %zu passes with %zu parts, %zu tokens, %zu of %zu drafts kept, %zu began "
           "with another's rows, %zu pages copied, %zu refused, %zu cancelled, %s, %zu waited, %zu went on, %zu chunks with %zu pieces and %zu passes between, %zu dropped, %zu words told, %zu parts with bad rows, %zu ended by them, %zu branches, %zu won with %zu rows, %zu broken on purpose, exit %d: %zu wrong\n",
           done, slots, capacity, passes, parts_run, tokens, kept_drafts, drafted, shared, copies, refused, cancelled,
           turns ? "rows by step" : "any rows", waited, went_on, begins, pieces, between, dropped, told, spoilt, faults, branched, wins, won_rows, broken, status, bad);
    return bad != 0;
}
