// Starts four ranks as processes that talk over loopback, and tries to get them to disagree.
//
//   g++ -std=c++17 -O2 -I$DS41/include -I$DS41/src tests/links_check.cpp -o links_check && ./links_check COUNT SEED ./links_run
//
// COUNT is how many clusters to start. In each, the ranks do rounds, some later than others, and one of these happens:
//
// - Nothing. Every round has to work, also if a proxy hands its bytes on in small pieces.
// - A rank is killed or halted, asked too late, or does another kind of round. The others have to answer by their
//   deadline, and those whose links aren't broken have to answer alike. A vote is yes only if all said yes.
// - The proxy cuts a connection, or goes on with garbage. The same holds then.
// - Somebody else connects to rank 0 first, or answers in its place: with garbage, with silence, or with the greeting of
//   another job, build or rank. The cluster has to start anyway.
// - One rank has another job, build, count of ranks or rank number, or is missing, or rank 0 doesn't get
//   its ports. Then no rank starts, and rank 0 says which rank is missing and why. Or one has another agreement, and all
//   four name it. If a rank is gone after it has said all that it has to, the others may start, and the first round fails.
// - Nobody says anything for a while, and then a rank is killed, or its computer is gone: a proxy lets the kernel drop
//   all that arrives, so nothing is answered any more. The ranks that wait for it have to notice, at once in the first
//   case, and within 10 seconds or so in the second.
//
// Before that it compares the reader of the list of ranks with `parse_peers_csv`.

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/filter.h>
#include <map>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <optional>
#include <poll.h>
#include <random>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define DS41_ENGINE_TU
namespace original {
#include "engine/04_net_helpers.cuh"
}

using u32 = uint32_t;
using u64 = uint64_t;
using List = std::vector<u32>;

static std::mt19937_64 rng;
static u32 below(u32 limit) { return (u32)(rng() % limit); }
static bool one_in(u32 count) { return below(count) == 0; }

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const char *doing = "";
static u64 cluster = 0;

static void fail(const std::string &what) {
    printf("[FAIL] cluster %lu, %s: %s\n", (unsigned long)cluster, doing, what.c_str());
    fflush(stdout);
    kill(0, SIGKILL);
    exit(1);
}

static std::string show(const List &list) {
    std::string text = "[";
    for (size_t i = 0; i < list.size() && i < 12; ++i) text += (i ? " " : "") + std::to_string(list[i]);
    return text + (list.size() > 12 ? " ...]" : "]");
}

// ---- The ranks

static const int kRanks = 4;
// How much later than its deadline a rank's answer may get here, on a busy computer.
static const double kSlack = 3000;
static std::vector<double> lateness;

struct Rank {
    pid_t pid = 0;
    int in = -1, out = -1;
    double deadline = 0;
    bool is_halted = false;
};

static const char *program;
static pid_t driver = 0;

// What a rank has written so far. The answers are read as they come, so that it is known when each came.
struct Inbox {
    int fd = -1;
    std::string bytes;
    double came = 0;
    bool is_closed = false;

    bool is_whole() const {
        u32 size = 0;
        if (bytes.size() < 4) return false;
        memcpy(&size, bytes.data(), 4);
        return bytes.size() >= 4 * ((size_t)size + 1);
    }
};
static std::map<pid_t, Inbox> inboxes;

// Waits for at most so long, or until somebody writes.
static void listen_to_all(double ms) {
    std::vector<pollfd> entries;
    std::vector<Inbox *> those;
    for (auto &[pid, inbox] : inboxes)
        if (!inbox.is_closed) entries.push_back({inbox.fd, POLLIN, 0}), those.push_back(&inbox);
    if (poll(entries.data(), entries.size(), ms > 0 ? (int)ms + 1 : 0) <= 0) return;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].revents) continue;
        char buffer[4096];
        ssize_t count = read(entries[i].fd, buffer, sizeof buffer);
        if (count <= 0) {
            those[i]->is_closed = true;
            continue;
        }
        those[i]->bytes.append(buffer, count);
        those[i]->came = now_ms();
    }
}

static void rest_ms(u32 ms) {
    if (getpid() != driver) {
        usleep(ms * 1000);
        return;
    }
    for (double end = now_ms() + ms; now_ms() < end;) listen_to_all(end - now_ms());
}

static Rank begin() {
    int in[2], out[2];
    if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC)) fail("no pipes");
    pid_t pid = fork();
    if (pid == 0) {
        dup2(in[0], 0);
        dup2(out[1], 1);
        execl(program, program, (char *)nullptr);
        _exit(127);
    }
    close(in[0]);
    close(out[1]);
    inboxes[pid].fd = out[0];
    return Rank{pid, in[1], out[0], 0, false};
}

static void end(Rank &rank) {
    if (!rank.pid) return;
    inboxes.erase(rank.pid);
    close(rank.in);
    close(rank.out);
    kill(rank.pid, SIGKILL);
    waitpid(rank.pid, nullptr, 0);
    rank.pid = 0;
}

static void put(int fd, const void *data, size_t size) {
    const char *at = (const char *)data;
    while (size) {
        ssize_t count = write(fd, at, size);
        if (count <= 0) return;
        at += count;
        size -= count;
    }
}

// `ms` is how long the rank has for it.
static void ask(Rank &rank, List message, u32 ms) {
    message.insert(message.begin(), (u32)message.size());
    rank.deadline = now_ms() + ms;
    put(rank.in, message.data(), 4 * message.size());
}

// Nothing if the rank is gone. It has to answer by its deadline.
static std::optional<List> answer(Rank &rank) {
    Inbox &inbox = inboxes[rank.pid];
    while (!inbox.is_whole()) {
        if (inbox.is_closed) return std::nullopt;
        double left = rank.deadline + kSlack - now_ms();
        if (left <= 0) fail("a rank didn't answer by its deadline");
        listen_to_all(left);
    }
    if (!rank.is_halted) lateness.push_back(inbox.came - rank.deadline);
    List words(inbox.bytes.size() / 4);
    memcpy(words.data(), inbox.bytes.data(), 4 * words.size());
    inbox.bytes.clear();
    return List(words.begin() + 1, words.end());
}

// ---- What they bring

struct Home {
    u32 low = 0, high = 0, transport = 1, rank = 0, ranks = kRanks, layers = 43, address = 1, port = 0;
    u32 binary = 9;
};

static List agreement(const Home &home) {
    return {1, 4 + 256 * 8 + 65536 * 64, 131072, 1048576, 0, 1073741824, 5, 0, 6, 0, 0, 0, home.binary, 0, 7, 0};
}

static List start_message(const Home &home, u32 ms) {
    List message{1, ms, home.low, home.high, home.transport, home.rank, home.ranks, home.layers, 127, 0, 0, home.address, home.port};
    List own = agreement(home);
    message.insert(message.end(), own.begin(), own.end());
    return message;
}

// What a rank with these settings says first.
static std::string greeting(const Home &home) {
    u32 words[] = {6, 0, 6, home.transport ? 0x4453534eu : 0x44535357u, home.rank, home.ranks, home.layers, home.low, home.high};
    return std::string((const char *)words, sizeof words);
}

static std::string garbage(size_t size) {
    std::string bytes(size, 0);
    for (char &byte : bytes) byte = (char)rng();
    return bytes;
}

static u32 port_base() { return 10000 + 120 * (u32)(cluster % 180); }

struct Cluster {
    std::vector<Rank> ranks;
    std::vector<pid_t> helpers;
    std::vector<Home> homes;
    Cluster() {
        Home home;
        home.low = (u32)rng(), home.high = (u32)rng(), home.port = port_base(), home.transport = below(2);
        for (int rank = 0; rank < kRanks; ++rank) {
            ranks.push_back(begin());
            home.rank = rank;
            homes.push_back(home);
        }
    }
    ~Cluster() {
        for (Rank &rank : ranks) end(rank);
        for (pid_t helper : helpers) kill(helper, SIGKILL), waitpid(helper, nullptr, 0);
    }
    std::vector<int> order() {
        std::vector<int> all;
        for (int rank = 0; rank < kRanks; ++rank) all.push_back(rank);
        std::shuffle(all.begin(), all.end(), rng);
        return all;
    }
    void start(u32 ms, u32 most_delay) {
        for (int rank : order()) {
            if (most_delay) rest_ms(below(most_delay));
            ask(ranks[rank], start_message(homes[rank], ms), ms);
        }
    }
    void all_start(u32 ms, u32 most_delay) {
        start(ms, most_delay);
        for (int rank = 0; rank < kRanks; ++rank) {
            auto got = answer(ranks[rank]);
            if (!got || *got != List{0}) fail("rank " + std::to_string(rank) + " didn't start: " + (got ? show(*got) : "gone"));
        }
    }
};

// ---- A stranger

static sockaddr_in address_of(u32 last, u32 port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)port);
    address.sin_addr.s_addr = htonl(0x7f000000u + last);
    return address;
}

static int listen_at(u32 last, u32 port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in address = address_of(last, port);
    if (bind(fd, (sockaddr *)&address, sizeof address) || listen(fd, 16)) return close(fd), -1;
    return fd;
}

static int connect_to(u32 last, u32 port) {
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in address = address_of(last, port);
    if (connect(fd, (sockaddr *)&address, sizeof address)) return close(fd), -1;
    return fd;
}

// What a wrong peer says. `home` is what the right one would.
static std::string strange_words(Home home) {
    switch (below(8)) {
    case 0: return garbage(1 + below(200));
    case 1: home.low ^= 1u << below(32); break;
    case 2: home.high ^= 1u << below(32); break;
    case 3: home.rank = (home.rank + 1 + below(3)) % 5; break;
    case 4: home.layers += 1; break;
    case 5: home.ranks += 1; break;
    case 6: home.transport ^= 1; break;
    default: return greeting(home).substr(0, below(36));
    }
    std::string words = greeting(home);
    return one_in(2) ? words + garbage(below(50)) : words;
}

// Connects to the place of a worker, again and again, until the cluster has started.
static pid_t stranger_as_worker(const Home &right, bool silent) {
    pid_t pid = fork();
    if (pid) return pid;
    rng.seed(rng() ^ getpid());
    bool was_silent = false;
    for (;;) {
        int fd = connect_to(1, right.port + 100 + right.rank);
        if (fd < 0) {
            usleep(200);
            continue;
        }
        if (silent && !was_silent) {
            was_silent = true;
            char byte;
            while (read(fd, &byte, 1) > 0) {}
        } else {
            std::string words = strange_words(right);
            put(fd, words.data(), words.size());
            if (one_in(2)) usleep(below(3000));
        }
        close(fd);
        usleep(below(20000));
    }
}

// Listens in the place of rank 0 for a while.
static pid_t stranger_as_root(const Home &right, u32 worker, u32 ms) {
    int listener = listen_at(1, right.port + 100 + worker);
    pid_t pid = fork();
    if (pid) return close(listener), pid;
    rng.seed(rng() ^ getpid());
    double until = now_ms() + ms;
    while (now_ms() < until) {
        pollfd entry{listener, POLLIN, 0};
        if (poll(&entry, 1, 20) <= 0) continue;
        int fd = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) continue;
        std::string words = strange_words(right);
        put(fd, words.data(), words.size());
        usleep(below(5000));
        close(fd);
    }
    _exit(0);
}

// ---- A proxy between rank 0 and a worker

enum class Harm { None, Cut, Garbage };

// From now on the kernel drops each packet that arrives at this socket, and answers none, as if the computer were gone.
static void go_silent(int fd) {
    sock_filter drop = BPF_STMT(BPF_RET | BPF_K, 0);
    sock_fprog all{1, &drop};
    if (setsockopt(fd, SOL_SOCKET, SO_ATTACH_FILTER, &all, sizeof all)) _exit(3);
}

static volatile sig_atomic_t is_silent = 0;

static pid_t proxy(u32 port, Harm harm, u32 after) {
    int listener = listen_at(2, port);
    if (listener < 0) fail("no listener for the proxy");
    pid_t pid = fork();
    if (pid) return close(listener), pid;
    rng.seed(rng() ^ getpid());
    struct sigaction action{};
    action.sa_handler = [](int) { is_silent = 1; };
    sigaction(SIGUSR1, &action, nullptr);
    for (;;) {
        int worker = accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
        if (worker < 0) continue;
        int root = connect_to(1, port);
        if (root < 0) {
            close(worker);
            continue;
        }
        int one = 1;
        setsockopt(worker, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        setsockopt(root, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        size_t passed = 0;
        bool open = true;
        while (open) {
            pollfd entries[2] = {{worker, POLLIN, 0}, {root, POLLIN, 0}};
            if (poll(entries, 2, -1) < 0) {
                if (!is_silent) continue;
                go_silent(worker);
                go_silent(root);
                for (;;) pause();
            }
            for (int side = 0; side < 2 && open; ++side) {
                if (!entries[side].revents) continue;
                char bytes[4096];
                ssize_t count = read(entries[side].fd, bytes, 1 + below(one_in(2) ? 16 : sizeof bytes));
                if (count <= 0) {
                    open = false;
                    break;
                }
                passed += count;
                if (harm == Harm::Cut && passed > after) {
                    put(entries[1 - side].fd, bytes, below((u32)count));
                    open = false;
                    break;
                }
                if (harm == Harm::Garbage && passed > after)
                    for (ssize_t i = 0; i < count; ++i) bytes[i] = (char)(rng() | 128); // This changes any vote to none.
                put(entries[1 - side].fd, bytes, count);
                if (one_in(8)) usleep(below(1500));
            }
        }
        close(worker);
        close(root);
        if (harm != Harm::None) after = 0;
    }
}

// ---- Rounds

static u64 passed_on = 0;
static u64 looked_late = 0;
static double noticed_kill = 0, noticed_gone = 0;
static u32 never_met = 0, met_without_one = 0;
static u64 votes_yes = 0, votes_no = 0, broken = 0, rounds = 0;

static const u32 kTime = 20000;

static List random_words(u32 count) {
    List words;
    for (u32 i = 0; i < count; ++i) words.push_back(one_in(3) ? below(4) : (u32)rng());
    return words;
}

static List join(List first, const List &second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

static void expect(Rank &rank, const List &right, const char *what) {
    auto got = answer(rank);
    if (!got || *got != right) fail(std::string(what) + ": got " + (got ? show(*got) : "nothing") + ", not " + show(right));
}

// Some of the short ones, of `WireCtrlHeader` alone. `tests/wire_diff.cpp` has all.
static List random_command() {
    const u32 magic = 1146307405;
    switch (below(6)) {
    case 0: return {magic, 0, 0, 0, 0};
    case 1: return {magic, 2, below(64), below(3), 0};
    case 2: return {magic, 14, below(1000), below(2), 0};
    case 3: return {magic, 20, 1 + below(1000000), 4 * below(500000), 0};
    case 4: return {magic, 9, below(64), 2, 0};
    default: return {magic, 3, 0, 0, 0};
    }
}

// A round in which nothing goes wrong. Some ranks begin later than others.
static void good_round(Cluster &c, u32 most_delay) {
    ++rounds;
    auto pause = [&] { if (one_in(3) && most_delay) rest_ms(below(most_delay)); };
    u32 kind = below(8);
    if (kind >= 5) {
        // Rank 0 passes words on, and each worker replies something else.
        bool with_ready = one_in(2);
        // Everything is there before a rank waits, and its deadline is over by then. It still has to see what is there.
        bool is_late = with_ready && one_in(3);
        List words = random_words(!is_late && one_in(30) ? below(300000) : below(60)), all{1};
        if (is_late) {
            ask(c.ranks[0], join({10, kTime}, words), kTime);
            expect(c.ranks[0], {1}, "words that go out before anybody waits");
            rest_ms(20);
            for (int rank = 1; rank < kRanks; ++rank) ask(c.ranks[rank], {14, 0}, kTime);
            for (int rank = 1; rank < kRanks; ++rank) expect(c.ranks[rank], join({1}, words), "words that came before the wait");
        } else {
            for (int rank : c.order()) {
                pause();
                ask(c.ranks[rank], rank ? with_ready ? List{14, kTime} : List{11, kTime, kTime} : join({10, kTime}, words), kTime);
            }
            for (int rank = 0; rank < kRanks; ++rank) expect(c.ranks[rank], rank ? join({1}, words) : List{1}, "words");
        }
        std::vector<List> own(1);
        for (int rank = 1; rank < kRanks; ++rank) {
            own.push_back(random_words(!is_late && one_in(30) ? below(100000) : below(8)));
            all.push_back((u32)own.back().size());
            all = join(all, own.back());
        }
        if (is_late) {
            for (int rank = 1; rank < kRanks; ++rank) ask(c.ranks[rank], join({12, kTime}, own[rank]), kTime);
            for (int rank = 1; rank < kRanks; ++rank) expect(c.ranks[rank], {1}, "a reply before anybody waits");
            rest_ms(20);
            ask(c.ranks[0], {14, 0}, kTime);
            expect(c.ranks[0], all, "replies that came before the wait");
            ++looked_late;
        } else {
            for (int rank : c.order()) {
                pause();
                ask(c.ranks[rank], rank ? join({12, kTime}, own[rank]) : List{with_ready ? 14u : 13u, kTime}, kTime);
            }
            for (int rank = 0; rank < kRanks; ++rank) expect(c.ranks[rank], rank ? List{1} : all, "the replies");
        }
        ++passed_on;
    } else if (kind <= 1) {
        List votes;
        bool all_yes = true;
        for (int rank = 0; rank < kRanks; ++rank) votes.push_back(one_in(8) ? 2 : 1), all_yes &= votes.back() == 1;
        for (int rank : c.order()) pause(), ask(c.ranks[rank], {2 + kind, kTime, votes[rank]}, kTime);
        for (Rank &rank : c.ranks) expect(rank, {all_yes ? 1u : 2u}, "a vote");
        ++(all_yes ? votes_yes : votes_no);
    } else if (kind == 2) {
        u32 count = one_in(20) ? below(65537) : below(40);
        List all{1};
        std::vector<List> own;
        for (int rank = 0; rank < kRanks; ++rank) own.push_back(random_words(count)), all = join(all, own.back());
        for (int rank : c.order()) pause(), ask(c.ranks[rank], join({4, kTime}, own[rank]), kTime);
        for (Rank &rank : c.ranks) expect(rank, all, "a gather");
    } else if (kind == 3) {
        List command = random_command();
        for (int rank : c.order()) {
            pause();
            ask(c.ranks[rank], rank ? List{6, kTime, kTime} : join({5, kTime}, command), kTime);
        }
        for (int rank = 0; rank < kRanks; ++rank) expect(c.ranks[rank], rank ? join({1}, command) : List{1}, "a command");
    } else {
        // Nothing comes, so the workers look for a while. Then they answer something.
        for (int rank = 1; rank < kRanks; ++rank) {
            u32 time = below(5), how = below(3);
            ask(c.ranks[rank], how == 0 ? List{6, time, kTime} : how == 1 ? List{11, time, kTime} : List{14, time}, 5);
        }
        for (int rank = 1; rank < kRanks; ++rank) expect(c.ranks[rank], {2}, "a look");
        u32 count = below(30);
        List all{1};
        std::vector<List> own(1);
        for (int rank = 1; rank < kRanks; ++rank) own.push_back(random_words(count)), all = join(all, own.back());
        for (int rank : c.order()) {
            pause();
            ask(c.ranks[rank], rank ? join({7, kTime}, own[rank]) : List{8, kTime, count}, kTime);
        }
        for (int rank = 0; rank < kRanks; ++rank) expect(c.ranks[rank], rank ? List{1} : all, "the answers");
    }
}

// Votes until the links are broken for everybody. `spoil` does something in each round from some round on.
template <class Spoil>
static void bad_rounds(Cluster &c, u32 ms, Spoil spoil) {
    u32 when = below(6);
    std::vector<bool> down(kRanks, false);
    for (u32 round = 0; round < 40; ++round) {
        ++rounds;
        List votes(kRanks, 0);
        std::vector<bool> asked(kRanks, false);
        bool spoilt = round >= when;
        std::vector<int> order = c.order();
        size_t place = spoilt ? below(kRanks + 1) : kRanks + 1;
        for (size_t i = 0; i <= order.size(); ++i) {
            if (i == place) spoil(c, order);
            if (i == order.size()) break;
            int rank = order[i];
            votes[rank] = one_in(10) ? 2 : 1;
            asked[rank] = true;
            ask(c.ranks[rank], {2, ms, votes[rank]}, ms);
            if (one_in(4)) usleep(below(1000));
        }
        List said;
        bool all_down = true;
        for (int rank = 0; rank < kRanks; ++rank) {
            auto got = answer(c.ranks[rank]);
            if (!got) continue;
            u32 word = got->size() == 1 ? (*got)[0] : 99;
            if (word == 3) {
                ++broken;
                down[rank] = true;
                continue;
            }
            if (down[rank]) fail("broken links work again");
            if (word != 1 && word != 2) fail("a strange answer to a vote: " + show(*got));
            all_down = false;
            said.push_back(word);
        }
        bool all_yes = std::all_of(votes.begin(), votes.end(), [](u32 vote) { return vote == 1; });
        for (u32 word : said) {
            if (word != (all_yes ? 1u : 2u)) fail("a vote says " + std::to_string(word) + " for " + show(votes));
            ++(all_yes ? votes_yes : votes_no);
        }
        if (!spoilt && said.size() != kRanks) fail("a vote broke before anything happened");
        if (all_down) {
            if (!spoilt) fail("all broke before anything happened");
            return;
        }
    }
    fail("the links still work after 40 rounds");
}

// ---- What may happen to a cluster

static void whole() {
    doing = "all is well";
    Cluster c;
    c.all_start(10000, below(3) * 60);
    u32 count = 10 + below(40);
    for (u32 round = 0; round < count; ++round) good_round(c, 1 + below(12));
    for (Rank &rank : c.ranks) ask(rank, {9, 1000}, 1000);
    for (Rank &rank : c.ranks) expect(rank, {1}, "the end");
}

static void in_pieces() {
    doing = "a proxy with small pieces";
    Cluster c;
    for (int rank = 1; rank < kRanks; ++rank) {
        if (one_in(3)) continue;
        c.helpers.push_back(proxy(c.homes[rank].port + 100 + rank, Harm::None, 0));
        c.homes[rank].address = 2;
    }
    c.all_start(10000, 30);
    for (u32 round = 0; round < 25; ++round) good_round(c, 4);
}

static void harmed(Harm harm) {
    doing = harm == Harm::Cut ? "a proxy that cuts" : "a proxy with garbage";
    Cluster c;
    int rank = 1 + below(kRanks - 1);
    // The start takes 36 + 36 + 76 + 268 bytes, and then a vote 16 + 28.
    c.helpers.push_back(proxy(c.homes[rank].port + 100 + rank, harm, 416 + below(300)));
    c.homes[rank].address = 2;
    c.all_start(10000, 10);
    std::vector<bool> down(kRanks, false);
    for (u32 round = 0; round < 40; ++round) {
        ++rounds;
        List votes;
        for (int rank = 0; rank < kRanks; ++rank) votes.push_back(one_in(10) ? 2 : 1);
        for (int rank : c.order()) ask(c.ranks[rank], {2, 400, votes[rank]}, 400);
        bool all_down = true, all_yes = std::all_of(votes.begin(), votes.end(), [](u32 vote) { return vote == 1; });
        for (int rank = 0; rank < kRanks; ++rank) {
            auto got = answer(c.ranks[rank]);
            if (!got || got->size() != 1) fail("no answer to a vote");
            u32 word = (*got)[0];
            if (word == 3) {
                ++broken;
                down[rank] = true;
                continue;
            }
            all_down = false;
            if (down[rank]) fail("broken links work again");
            if (word != (all_yes ? 1u : 2u)) fail("a vote says " + std::to_string(word) + " for " + show(votes));
            ++(all_yes ? votes_yes : votes_no);
        }
        if (all_down) return;
    }
    fail("the links still work after 40 rounds");
}

static void killed() {
    doing = "a rank is killed";
    Cluster c;
    c.all_start(10000, 10);
    int victim = below(kRanks);
    bad_rounds(c, 300, [&](Cluster &c, std::vector<int> &) {
        if (one_in(2)) usleep(below(400));
        kill(c.ranks[victim].pid, SIGKILL);
    });
}

static void halted() {
    doing = "a rank is halted";
    Cluster c;
    c.all_start(10000, 10);
    int victim = below(kRanks);
    pid_t pid = c.ranks[victim].pid;
    c.ranks[victim].is_halted = true;
    bad_rounds(c, 250, [&](Cluster &c, std::vector<int> &) {
        kill(pid, SIGSTOP);
        // It goes on later than all deadlines.
        pid_t waker = fork();
        if (waker == 0) {
            rest_ms(500 + below(300));
            kill(pid, SIGCONT);
            _exit(0);
        }
        c.helpers.push_back(waker);
    });
}

static void late() {
    doing = "a rank is asked too late";
    Cluster c;
    c.all_start(10000, 10);
    for (u32 round = below(4); round > 0; --round) good_round(c, 2);
    int victim = below(kRanks);
    for (int rank = 0; rank < kRanks; ++rank)
        if (rank != victim) ask(c.ranks[rank], {2, 150, 1}, 150);
    for (int rank = 0; rank < kRanks; ++rank)
        if (rank != victim) expect(c.ranks[rank], {3}, "a vote without all ranks");
    ask(c.ranks[victim], {2, 150, 1}, 150);
    auto got = answer(c.ranks[victim]);
    if (!got || got->size() != 1) fail("no answer to a vote");
    // Rank 0 has everybody's yes by then. A worker has nobody who tells it.
    if ((*got)[0] != 3 && !(victim == 0 && (*got)[0] == 1)) fail("a late rank got " + show(*got));
    for (int rank : c.order()) ask(c.ranks[rank], {2, 150, 1}, 150);
    for (Rank &rank : c.ranks) expect(rank, {3}, "a vote after that");
}

static void other_kind() {
    doing = "a rank does something else";
    Cluster c;
    c.all_start(10000, 10);
    for (u32 round = below(4); round > 0; --round) good_round(c, 2);
    int victim = below(kRanks);
    List other = one_in(2) ? List{4, 200, 1} : List{3, 200, 1};
    for (int rank : c.order()) ask(c.ranks[rank], rank == victim ? other : List{2, 200, 1}, 200);
    for (int rank = 0; rank < kRanks; ++rank) {
        auto got = answer(c.ranks[rank]);
        if (!got || *got != List{rank == victim && other[0] == 4 ? 0u : 3u}) fail("ranks in different rounds got " + (got ? show(*got) : "nothing"));
    }
}

static void strangers() {
    doing = "strangers at the start";
    Cluster c;
    bool silent = one_in(6), as_root = one_in(2);
    for (int rank = 1; rank < kRanks; ++rank) {
        if (as_root && one_in(2)) {
            c.helpers.push_back(stranger_as_root(c.homes[0], rank, 100 + below(200)));
        } else {
            c.helpers.push_back(stranger_as_worker(c.homes[rank], silent && rank == 1));
        }
    }
    // A stranger in rank 0's place has to be gone before rank 0 can listen.
    for (int rank = kRanks - 1; rank >= 0; --rank) {
        if (rank == 0 && as_root) rest_ms(600);
        ask(c.ranks[rank], start_message(c.homes[rank], 25000), 25000);
    }
    for (int rank = 0; rank < kRanks; ++rank) {
        auto got = answer(c.ranks[rank]);
        if (!got || *got != List{0}) fail("rank " + std::to_string(rank) + " didn't start: " + (got ? show(*got) : "gone"));
    }
    for (u32 round = 0; round < 5; ++round) good_round(c, 2);
}

// What the ranks say if they don't meet. The words are those of `of_apart` in tests/links_run.
enum Seen : u32 { Nobody, Unreached, Silent, Job, Transport, Ranks, Layers, OtherRank };

// A worker always gets a socket, so for it a rank 0 that isn't there is `Unreached`. Only rank 0 says `Nobody`.
static List missing(u32 rank, Seen seen, u32 number = 0) { return {2, 1, rank, seen, number}; }

static void expect_one_of(Rank &rank, int number, const std::vector<List> &right) {
    auto got = answer(rank);
    if (!got || std::find(right.begin(), right.end(), *got) == right.end())
        fail("rank " + std::to_string(number) + " got " + (got ? show(*got) : "nothing"));
}

// A worker before the missing one was in already. The others were never let in. Rank 0 may be gone when they try again.
static void expect_worker(Cluster &c, int rank, int missing_one) {
    std::vector<List> right{missing(0, Unreached), missing(0, Silent)};
    if (rank < missing_one) right = {{4}};
    expect_one_of(c.ranks[rank], rank, right);
}

static const u32 kSoon = 1500;

static void other_home() {
    doing = "a rank from elsewhere";
    Cluster c;
    static u32 turn = 0;
    const u32 kind = turn % 6;
    // In the first round it is rank 0.
    int victim = turn++ < 6 ? 0 : 1 + below(kRanks - 1);
    Home &home = c.homes[victim];
    // Rank 0 looks for rank 1 first. If rank 0 is the odd one, then what differs is rank 1's.
    int first = victim ? victim : 1;
    List right;
    switch (kind) {
    case 0: home.low ^= 1u << below(32), right = missing(first, Job); break;
    case 1: home.high ^= 1u << below(32), right = missing(first, Job); break;
    case 2: home.layers += 1 + below(3), right = missing(first, Layers, c.homes[first].layers); break;
    case 3: home.transport ^= 1, right = missing(first, Transport); break;
    case 4: home.ranks += 1, right = missing(first, Ranks, c.homes[first].ranks); break;
    // It has the place of another rank, so its own stays empty.
    default: home.rank = (home.rank + 1 + below(3)) % 4; break;
    }
    c.start(kSoon, 20);
    if (!right.empty()) {
        expect_one_of(c.ranks[0], 0, {right});
        for (int rank = 1; rank < kRanks; ++rank) expect_worker(c, rank, first);
        return;
    }
    const u32 taken = c.homes[0].port + 101;
    std::vector<List> all_said;
    for (Rank &rank : c.ranks) {
        auto got = answer(rank);
        if (!got) fail("a rank is gone");
        all_said.push_back(*got);
    }
    u32 roots = 0, no_port = 0, no_worker = 0;
    for (int rank = 0; rank < kRanks; ++rank) {
        const List &said = all_said[rank];
        if (c.homes[rank].rank == 0) {
            ++roots;
            no_port += said == List{2, 0, taken, 0};
            no_worker += said == missing(victim, Nobody);
        } else if (victim == 0) {
            if (said != missing(0, Unreached)) fail("without a rank 0, a rank got " + show(said));
        } else if (said != List{4} && said != missing(0, Unreached) && said != missing(0, Silent)) {
            fail("rank " + std::to_string(c.homes[rank].rank) + " got " + show(said));
        }
    }
    if (no_worker + no_port != roots || (roots && no_worker != 1))
        fail("rank 0 got " + show(all_said[0]) + ", and rank " + std::to_string(victim) + " got " + show(all_said[victim]));
}

// Which rank isn't there, and who else has a port of rank 0.
static void nobody_there() {
    Cluster c;
    const u32 port = c.homes[0].port + 100;
    static u32 turn = 0;
    const u32 kind = turn % 5;
    int victim = turn++ < 5 ? 0 : 1 + below(kRanks - 1);
    switch (kind) {
    case 0: {
        doing = "a rank isn't there";
        for (int rank : c.order())
            if (rank != victim) ask(c.ranks[rank], start_message(c.homes[rank], kSoon), kSoon);
        for (int rank = 0; rank < kRanks; ++rank) {
            if (rank == victim) continue;
            if (victim == 0) expect_one_of(c.ranks[rank], rank, {missing(0, Unreached)});
            else if (rank == 0) expect_one_of(c.ranks[0], 0, {missing(victim, Nobody)});
            else expect_worker(c, rank, victim);
        }
        break;
    }
    case 1: {
        doing = "somebody has a port of rank 0";
        u32 worker = 1 + below(kRanks - 1);
        int listener = listen_at(1, port + worker);
        if (listener < 0) fail("no port for the stranger");
        ask(c.ranks[0], start_message(c.homes[0], kSoon), kSoon);
        expect_one_of(c.ranks[0], 0, {{2, 0, port + worker, 0}});
        for (int rank = 1; rank < kRanks; ++rank) ask(c.ranks[rank], start_message(c.homes[rank], 300), 300);
        // If the computer is busy, the time may be over before that one has greeted.
        for (int rank = 1; rank < kRanks; ++rank) {
            if (rank == (int)worker) expect_one_of(c.ranks[rank], rank, {missing(0, Silent), missing(0, Unreached)});
            else expect_one_of(c.ranks[rank], rank, {missing(0, Unreached)});
        }
        close(listener);
        break;
    }
    case 2: {
        doing = "another computer's address";
        List message = start_message(c.homes[0], kSoon);
        // 192.0.2.1 is for examples, and no computer has it.
        message[8] = 192, message[9] = 0, message[10] = 2, message[11] = 1;
        ask(c.ranks[0], message, kSoon);
        expect_one_of(c.ranks[0], 0, {{2, 0, port + 1, 1}});
        break;
    }
    case 3: {
        doing = "a rank is gone before all met";
        victim = 1 + below(kRanks - 2);
        for (int rank = 0; rank < kRanks - 1; ++rank) ask(c.ranks[rank], start_message(c.homes[rank], 10000), 10000);
        rest_ms(500);
        kill(c.ranks[victim].pid, SIGKILL);
        rest_ms(100);
        ask(c.ranks[kRanks - 1], start_message(c.homes[kRanks - 1], 10000), 10000);
        // Rank 0 may have read all that this rank had to say, and what it sends to it is lost without a sign. So they may
        // well start, but in the first round they have to notice, and long before its deadline.
        std::vector<int> started;
        for (int rank = 0; rank < kRanks; ++rank) {
            if (rank == victim) continue;
            auto got = answer(c.ranks[rank]);
            if (!got || (*got != List{0} && *got != List{4})) fail("rank " + std::to_string(rank) + " got " + (got ? show(*got) : "nothing"));
            if (*got == List{0}) started.push_back(rank);
        }
        double begin = now_ms();
        for (int rank : started) ask(c.ranks[rank], {2, 10000, 1}, 10000);
        for (int rank : started) expect_one_of(c.ranks[rank], rank, {{3}});
        if (now_ms() - begin > 2000) fail("they noticed too late");
        ++(started.empty() ? never_met : met_without_one);
        break;
    }
    default: {
        doing = "no such rank";
        for (int rank = 0; rank < kRanks; ++rank) {
            Home home = c.homes[rank];
            switch ((victim + rank) % 4) {
            case 0: home.rank = home.ranks + below(3); break;
            case 1: home.ranks = 65 + below(3); break;
            case 2: home.ranks = 1, home.rank = 0; break;
            default: home.port = 65372 + below(100); break;
            }
            ask(c.ranks[rank], start_message(home, kSoon), kSoon);
            expect_one_of(c.ranks[rank], rank, {{5}});
        }
    }
    }
}

// The connections of this cluster, as Linux lists them, and those of them that it watches.
static void see_timers(u32 port) {
    FILE *file = fopen("/proc/net/tcp", "r");
    char line[512];
    u32 all = 0;
    while (file && fgets(line, sizeof line, file)) {
        unsigned from = 0, to = 0, state = 0, timer = 0;
        unsigned long when = 0;
        if (sscanf(line, " %*d: %*8x:%4x %*8x:%4x %2x %*8x:%*8x %2x:%8lx", &from, &to, &state, &timer, &when) != 5) continue;
        if (state != 1 || ((from < port + 101 || from > port + 103) && (to < port + 101 || to > port + 103))) continue;
        ++all;
        if (timer != 2 || when > 510) fail("a connection without a timer: " + std::string(line));
    }
    if (file) fclose(file);
    if (all != 6) fail("there are " + std::to_string(all) + " connections");
}

// All wait for each other, and nobody says anything. Then a rank is gone.
static void quiet(bool is_computer) {
    doing = is_computer ? "a computer is gone" : "a rank is killed while all are quiet";
    Cluster c;
    int victim = below(kRanks);
    if (is_computer) {
        victim = 1 + below(kRanks - 1);
        c.helpers.push_back(proxy(c.homes[victim].port + 100 + victim, Harm::None, 0));
        c.homes[victim].address = 2;
    }
    c.all_start(10000, 10);
    for (u32 round = below(4); round > 0; --round) good_round(c, 2);
    bool is_sending = is_computer && one_in(2);
    const u32 long_time = 60000;
    for (int rank = 0; rank < kRanks; ++rank)
        if (rank || !is_sending) ask(c.ranks[rank], {14, long_time}, long_time);
    rest_ms(150);
    if (!is_computer) see_timers(c.homes[0].port);
    double begin = now_ms();
    kill(is_computer ? c.helpers[0] : c.ranks[victim].pid, is_computer ? SIGUSR1 : SIGKILL);
    if (is_sending) {
        // More than the sockets hold.
        rest_ms(50);
        ask(c.ranks[0], join({10, long_time}, random_words(3000000)), long_time);
    }
    // Once rank 0 has noticed, it closes the links of the others.
    for (int rank = 0; rank < kRanks; ++rank) {
        if (!is_computer && rank == victim) continue;
        auto got = answer(c.ranks[rank]);
        bool may_have_come = is_sending && rank && rank != victim;
        if (!got || got->empty() || ((*got)[0] != 0 && !may_have_come)) fail("rank " + std::to_string(rank) + " got " + (got ? show(*got) : "nothing"));
        double took = now_ms() - begin;
        double &most = is_computer ? noticed_gone : noticed_kill;
        most = std::max(most, took);
        if (took > (is_computer ? 16000 : 2000)) fail("rank " + std::to_string(rank) + " noticed after " + std::to_string(took) + " ms");
    }
}

static void other_agreement() {
    doing = "a rank with another agreement";
    Cluster c;
    int victim = below(kRanks);
    c.homes[victim].binary = 10;
    c.start(10000, 20);
    List right = victim ? List{1, (u32)victim} : List{1, 1, 2, 3};
    for (Rank &rank : c.ranks) expect(rank, right, "another agreement");
}

// ---- The list of ranks

static std::string printed(const std::vector<original::PeerEndpoint> &peers) {
    std::string text;
    for (const auto &peer : peers) text += (text.empty() ? "" : ",") + peer.ip + ":" + std::to_string(peer.port);
    return text;
}

static void compare_lists(u32 count) {
    doing = "the list of ranks";
    Rank rank = begin();
    u32 both = 0, neither = 0, stricter = 0;
    for (u32 i = 0; i < count; ++i) {
        std::string text;
        for (u32 left = 1 + below(5); left > 0; --left) {
            for (int part = 0; part < 4; ++part) text += std::to_string(one_in(12) ? below(1000) : below(256)) + (part < 3 ? "." : ":");
            text += std::to_string(one_in(12) ? below(100000) : one_in(12) ? 0 : 1 + below(65535)) + (left > 1 ? "," : "");
        }
        for (u32 left = one_in(2) ? 0 : 1 + below(3); left > 0; --left) {
            size_t at = below((u32)text.size() + 1);
            const char *some = "0123456789.:, \tax-+";
            if (one_in(3) && at < text.size()) text.erase(at, 1);
            else if (one_in(2)) text.insert(at, 1, some[below(19)]);
            else if (at < text.size()) text[at] = some[below(19)];
        }
        if (one_in(200)) text = "";
        List message{0};
        for (char letter : text) message.push_back((unsigned char)letter);
        ask(rank, message, 5000);
        std::vector<original::PeerEndpoint> peers;
        bool takes = original::parse_peers_csv(text.c_str(), peers);
        List right{0};
        if (takes && printed(peers) == text) {
            right = {1};
            for (const auto &peer : peers) {
                in_addr address{};
                inet_pton(AF_INET, peer.ip.c_str(), &address);
                u32 number = ntohl(address.s_addr);
                right = join(right, {number >> 24, number >> 16 & 255, number >> 8 & 255, number & 255, (u32)peer.port});
            }
            ++both;
        } else {
            ++(takes ? stricter : neither);
        }
        auto got = answer(rank);
        if (!got || *got != right) fail("\"" + text + "\" gives " + (got ? show(*got) : "nothing"));
    }
    end(rank);
    printf("%u lists of ranks: both take %u, neither %u, and only the C++ %u\n", count, both, neither, stricter);
    fflush(stdout);
}

int main(int count_of_args, char **args) {
    if (count_of_args < 4) return fprintf(stderr, "links_check COUNT SEED PROGRAM\n"), 2;
    u64 count = strtoull(args[1], nullptr, 10);
    rng.seed(strtoull(args[2], nullptr, 10));
    program = args[3];
    driver = getpid();
    setpgid(0, 0);
    signal(SIGPIPE, SIG_IGN);
    compare_lists((u32)count * 100);
    u64 done[12] = {};
    for (cluster = 0; cluster < count; ++cluster) {
        u32 what = (u32)(cluster % 12);
        ++done[what];
        switch (what) {
        case 0: whole(); break;
        case 1: in_pieces(); break;
        case 2: killed(); break;
        case 3: halted(); break;
        case 4: late(); break;
        case 5: other_kind(); break;
        case 6: strangers(); break;
        case 7: other_home(); break;
        case 8: harmed(one_in(2) ? Harm::Cut : Harm::Garbage); break;
        case 10: nobody_there(); break;
        case 9: quiet(done[9] % 8 == 1); break;
        default: other_agreement(); break;
        }
    }
    printf("%lu clusters, %lu rounds: %lu ranks heard yes, %lu no, and %lu broke\n", (unsigned long)count,
           (unsigned long)rounds, (unsigned long)votes_yes, (unsigned long)votes_no, (unsigned long)broken);
    printf("%lu times words were passed on, %lu of them to ranks that waited too late. A killed rank was noticed after %.0f ms at most, "
           "and a computer that was gone after %.0f\n",
           (unsigned long)passed_on, (unsigned long)looked_late, noticed_kill, noticed_gone);
    printf("A rank was gone before all met: %u times the others started without it and noticed in the first round, and %u times they didn't start\n",
           met_without_one, never_met);
    std::sort(lateness.begin(), lateness.end());
    size_t late = lateness.end() - std::upper_bound(lateness.begin(), lateness.end(), 0.0);
    printf("%zu answers, of which %zu came after their deadline: by %.1f ms at most, and all but 1 in 100 by %.1f ms\n[PASS]\n",
           lateness.size(), late, lateness.back(), late ? lateness[lateness.size() - 1 - late / 100] : 0.0);
}
