// Plays the GPU for the step loop, and checks that each request gets the model's tokens.
//
//   g++ -std=c++17 -O2 serve_check.cpp -o serve_check && ./serve_check REQUESTS SEED ./serve_run [copy|cell|draft]
//
// The model here is a toy, but it depends on all that a slot has: an entry of a page is a hash of the entries before it
// and of its own tokens, and a token is a hash of all entries. A part finds them only through the page tables that the
// engine gave it, and the parts of a pass run in any order. So a page that is wrong, stale, shared by mistake or not
// copied changes the tokens. What each request should get is computed apart from that, one token at a time.
//
// The last argument breaks something now and then, to see that this notices: it leaves a copy out, changes an entry that
// a slot has, or takes a draft that the model wouldn't give for the model's token.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct State {
    std::array<u64, 4> sums{1, 2, 3, 4};
    // Adds the token at `at`, and gives the entries that it completes.
    void add(u32 at, u32 before, u32 token, u64 entries[4]) {
        for (int source = 0; source < 4; ++source) {
            if (source < 3 && at % 2 == 0) continue;
            entries[source] = mix(mix(sums[source], source), source < 3 ? (u64)before << 32 | token : token);
            sums[source] = mix(sums[source], entries[source]);
        }
    }
    u32 next(u32 last, u32 words) const {
        return mix(mix(mix(sums[0], sums[1]), mix(sums[2], sums[3])), last) % words;
    }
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
    State state;
    u32 at = 0, before = 0;
    u64 entries[4];
    auto add = [&](u32 token) { state.add(at++, before, token, entries); before = token; };
    for (u32 token : one.prompt) add(token);
    while (true) {
        u32 token = state.next(before, words);
        one.wanted.push_back(token);
        if (one.has_stop && token == one.stop) { one.reason = 1; return; }
        if (one.wanted.size() == one.most) { one.reason = 2; return; }
        add(token);
    }
}

// ---- The engine

static int to_engine, from_engine;
static void all(bool out, void *data, size_t size) {
    char *p = (char *)data;
    while (size) {
        ssize_t n = out ? write(to_engine, p, size) : read(from_engine, p, size);
        if (n <= 0) { printf("the engine ended\n"); exit(1); }
        p += n; size -= n;
    }
}
static void send(const List &message) {
    u32 count = message.size();
    List framed{count};
    framed.insert(framed.end(), message.begin(), message.end());
    all(true, framed.data(), 4 * framed.size());
}
static List receive() {
    u32 count;
    all(false, &count, 4);
    List message(count);
    all(false, message.data(), 4 * (size_t)count);
    return message;
}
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

// ---- The GPU

static std::vector<std::array<u64, 64>> pages;
static std::array<u64, 64> &page(u32 id) {
    while (pages.size() <= id) {
        pages.emplace_back();
        for (u64 &x : pages.back()) x = mix(pages.size(), 77);
    }
    return pages[id];
}

struct Part { u32 slot, from; List tokens, drafts; List tables[4]; };

static u64 &entry(const Part &part, int source, u32 i) {
    if (i / 64 >= part.tables[source].size()) { printf("no page for entry %u of slot %u\n", i, part.slot); exit(1); }
    return page(part.tables[source][i / 64])[i % 64];
}

static List run_part(const Part &part, u32 before, u32 words) {
    State state;
    for (int source = 0; source < 4; ++source)
        for (u32 i = 0; i < (source < 3 ? part.from / 2 : part.from); ++i)
            state.sums[source] = mix(state.sums[source], entry(part, source, i));
    List rows = part.tokens, given;
    rows.insert(rows.end(), part.drafts.begin(), part.drafts.end());
    for (u32 row = 0; row < rows.size(); ++row) {
        u32 at = part.from + row;
        u64 entries[4];
        state.add(at, before, rows[row], entries);
        for (int source = 0; source < 4; ++source)
            if (source == 3 || at % 2) entry(part, source, source < 3 ? at / 2 : at) = entries[source];
        before = rows[row];
        if (row + 1 >= part.tokens.size()) given.push_back(state.next(before, words));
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
    int in[2], out[2];
    if (pipe(in) || pipe(out)) return 2;
    if (fork() == 0) {
        dup2(in[0], 0); dup2(out[1], 1);
        close(in[1]); close(out[0]);
        execl(argv[3], argv[3], (char *)nullptr);
        _exit(127);
    }
    close(in[0]); close(out[1]);
    to_engine = in[1]; from_engine = out[0];

    u32 slots = 1 + below(8), capacity = 60 + below(3000), words = 2 + below(40);
    // Half of the schedules leave it to `turn` which rows run.
    const bool turns = below(2);
    send({slots, capacity, below(2), below(12), below(100), 1 + below(6), 1 + below(150)});
    receive();
    std::vector<Request> requests;
    std::vector<List> texts(slots);
    std::vector<int> running(slots, -1);
    std::vector<Hold> holds(slots);
    size_t waited = 0, went_on = 0, passes = 0, parts_run = 0, tokens = 0, refused = 0, shared = 0, copies = 0, drafted = 0, kept_drafts = 0, broken = 0, bad = 0, done = 0, cancelled = 0;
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
        for (size_t i = 0; i < pairs.size(); i += 2) sources.push_back(page(pairs[i]));
        for (size_t i = 0; i < pairs.size(); i += 2) {
            ++copies;
            if (breaks == "copy" && below(20) == 0) { ++broken; continue; }
            page(pairs[i + 1]) = sources[i / 2];
        }
        running[slot] = id;
        holds[slot] = {};
        return slot;
    };
    auto computed = [&](const Request &one) { return one.seen ? one.held : 0; };
    while (done < count && bad < 100) {
        if (requests.size() < count && below(3) == 0) {
            Request one;
            u32 like = below(slots);
            if (below(4) && texts[like].size()) {
                u32 n = 1 + below(texts[like].size());
                one.prompt.assign(texts[like].begin(), texts[like].begin() + n);
            }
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
            send({3, slot, below(4) != 0});
            List answer = receive();
            if (answer != List{runs}) wrong("cancelled what doesn't run, or didn't", slot);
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
        List message{turns ? 2u : 1u, below(4) != 0};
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
        send(message);
        List answer = receive();
        Reader reader{answer};
        std::vector<Part> parts(reader.one());
        for (Part &part : parts) {
            part.slot = reader.one(); part.from = reader.one();
            part.tokens = reader.list(); part.drafts = reader.list();
            for (List &table : part.tables) table = reader.list();
        }
        ++passes;
        if (turns) {
            // Each request whose prompt is read has to be there, and something has to run if there is a request.
            size_t reading = 0, making = 0, made = 0;
            for (u32 slot = 0; slot < slots; ++slot) if (running[slot] >= 0) ++(requests[running[slot]].given.empty() ? reading : making);
            for (const Part &part : parts) if (part.slot < slots && holds[part.slot].donor >= 0) wrong("runs although it waits", part.slot);
            for (const Part &part : parts) made += part.slot < slots && running[part.slot] >= 0 && !requests[running[part.slot]].given.empty();
            if (made != making) wrong("a request that makes tokens doesn't run", passes);
            if (parts.empty() && reading + making) wrong("nothing runs", passes);
        }
        std::vector<List> given(parts.size());
        std::vector<size_t> order(parts.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), random);
        for (size_t i : order) {
            const Part &part = parts[i];
            if (part.slot >= slots || running[part.slot] < 0) { wrong("a part of no request", part.slot); return 1; }
            Request &one = requests[running[part.slot]];
            const List &text = texts[part.slot];
            if (one.seen && part.from != one.held) wrong("it has other rows than it ran", running[part.slot]);
            if (!one.seen) shared += part.from > 0;
            one.seen = true;
            if (part.from + part.tokens.size() > text.size() || !std::equal(part.tokens.begin(), part.tokens.end(), text.begin() + part.from)) {
                wrong("a part has other tokens than the text", running[part.slot]); return 1;
            }
            if (breaks == "cell" && part.from && below(200) == 0) { ++broken; entry(part, 3, below(part.from)) ^= 1; }
            given[i] = run_part(part, part.from ? text[part.from - 1] : 0, words);
            if (breaks == "draft" && part.drafts.size() && part.drafts[0] != given[i][0] && below(20) == 0) { ++broken; given[i][0] = part.drafts[0]; }
        }
        message = {(u32)given.size()};
        for (const List &list : given) put(message, list);
        send(message);
        answer = receive();
        Reader more{answer};
        if (more.one() != parts.size()) { wrong("not one answer for each part", 0); break; }
        for (const Part &part : parts) {
            u32 id = more.one();
            List got = more.list();
            u32 reason = more.one();
            ++parts_run; tokens += got.size(); drafted += part.drafts.size();
            if (id != (u32)running[part.slot]) { wrong("the answer of another request", running[part.slot]); return 1; }
            Request &one = requests[id];
            bool reaches = part.from + part.tokens.size() == texts[part.slot].size();
            if (reaches != !got.empty()) wrong("no tokens, or too early", id);
            kept_drafts += got.size() > 1 ? got.size() - 1 : 0;
            one.held = part.from + part.tokens.size() + (got.empty() ? 0 : got.size() - 1);
            one.given.insert(one.given.end(), got.begin(), got.end());
            texts[part.slot].insert(texts[part.slot].end(), got.begin(), got.end());
            if (one.given.size() > one.wanted.size() || !std::equal(one.given.begin(), one.given.end(), one.wanted.begin())) wrong("other tokens than the model's", id);
            bool ends = one.given.size() >= one.wanted.size();
            if (reason != (ends ? one.reason : 0)) wrong("it ends for another reason", id);
            if (reason) { running[part.slot] = -1; one.done = true; ++done; }
        }
        if (passes > 400 * count + 100000) { wrong("it doesn't end", 0); break; }
    }
    close(to_engine);
    int status = 0;
    wait(&status);
    if (status) ++bad;
    printf("%zu requests in %u slots of %u tokens, %zu passes with %zu parts, %zu tokens, %zu of %zu drafts kept, %zu began "
           "with another's rows, %zu pages copied, %zu refused, %zu cancelled, %s, %zu waited, %zu went on, %zu broken on purpose, exit %d: %zu wrong\n",
           done, slots, capacity, passes, parts_run, tokens, kept_drafts, drafted, shared, copies, refused, cancelled,
           turns ? "rows by turn" : "any rows", waited, went_on, broken, status, bad);
    return bad != 0;
}
