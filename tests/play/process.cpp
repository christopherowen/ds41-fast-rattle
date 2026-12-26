// The stand-in for a mover as a process of its own, for whoever starts the real program without a GPU.
//
//     g++ -std=c++17 -O2 tests/play/process.cpp -o mover
//     ./mover RING [HASH FOLDER]
//
// As `mover/README.md` says, orders come in through the standard input and answers go out through the standard output.
// RING is the path of a socket that the four ranks of one engine have in common. It takes the place of the network:
// what has to be added up over all ranks goes to rank 0 through it, and the sums come back. The pack of `Load` is the
// text `toy WORDS FEW MEMORY BAD CHANCE IMAGE`, as in `Mover::load`, or a file whose first line that is.
//
// `Open` or the order with a map of the cables, `Connect` and `Start` may come after `Load`, in this order. Then the
// ranks meet at `Connect`, and else when they have to add something up. The offers have made-up addresses, but each
// says whose it is.
//
// The launcher gives a real mover two arguments: the Engram's hash file, and the folder of its tables. If they come
// after RING, the files of this rank have to be there.
//
// With LAST in its environment it needs so many seconds for the last order. A real one closes its network cards then.

#include "mover.hpp"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

using namespace play;

namespace {

// Another rank is gone, or says nothing for so long.
constexpr int kDeadline = 60000;

// All of it, or nothing if the other side has gone away before the first byte.
bool take(int from, void *data, size_t size, bool may_end) {
    char *to = (char *)data;
    for (size_t at = 0; at < size;) {
        const ssize_t count = read(from, to + at, size - at);
        if (count < 0 && errno == EINTR) continue;
        if (count == 0 && at == 0 && may_end) return false;
        need(count > 0, "the other side has gone away in the middle of a message");
        at += count;
    }
    return true;
}
void give(int to, const void *data, size_t size) {
    const char *from = (const char *)data;
    for (size_t at = 0; at < size;) {
        const ssize_t count = write(to, from + at, size - at);
        if (count < 0 && errno == EINTR) continue;
        need(count > 0, "the other side has gone away");
        at += count;
    }
}
void wait_for(int one) {
    pollfd all{one, POLLIN, 0};
    need(poll(&all, 1, kDeadline) > 0, "another rank says nothing");
}

class Ring {
public:
    explicit Ring(const char *path) : path_(path) {}

    void join(u32 rank) {
        if (joined_) return;
        joined_ = true;
        rank_ = rank;
        sockaddr_un name{};
        name.sun_family = AF_UNIX;
        need(path_.size() < sizeof name.sun_path, "the path of the ring is too long");
        memcpy(name.sun_path, path_.c_str(), path_.size());
        if (rank == 0) {
            const int door = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            need(door >= 0 && bind(door, (sockaddr *)&name, sizeof name) == 0 && listen(door, kRanks) == 0,
                "no ring at " + path_ + ": " + strerror(errno));
            for (u32 left = kRanks - 1; left > 0; --left) {
                wait_for(door);
                const int one = accept4(door, nullptr, nullptr, SOCK_CLOEXEC);
                need(one >= 0, "no other rank");
                u32 other;
                wait_for(one);
                take(one, &other, 4, false);
                need(0 < other && other < kRanks && others_[other] < 0, "two movers have one rank");
                others_[other] = one;
            }
            close(door);
            unlink(path_.c_str());
            return;
        }
        // Rank 0 may still be on its way.
        for (int tries = 0;; ++tries) {
            const int one = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
            if (one >= 0 && connect(one, (sockaddr *)&name, sizeof name) == 0) { others_[0] = one; break; }
            close(one);
            need(tries < kDeadline / 10, "no rank 0 at " + path_);
            usleep(10000);
        }
        give(others_[0], &rank, 4);
    }

    // What all ranks have, added up. It takes a round for each order that has something to add.
    std::vector<u64> add(std::vector<u64> mine) {
        need(joined_, "the ranks haven't met");
        const u64 count = mine.size();
        std::vector<u64> other(count);
        for (u32 rank = 0; rank < kRanks; ++rank) {
            if (others_[rank] < 0) continue;
            if (rank_ != 0) { give(others_[0], &count, 8); give(others_[0], mine.data(), 8 * count); }
            u64 found;
            wait_for(others_[rank]);
            take(others_[rank], &found, 8, false);
            need(found == count, "two ranks want other sums");
            take(others_[rank], other.data(), 8 * count, false);
            if (rank_ != 0) return other;
            for (size_t at = 0; at < count; ++at) mine[at] += other[at];
        }
        for (u32 rank = 1; rank < kRanks; ++rank) {
            give(others_[rank], &count, 8);
            give(others_[rank], mine.data(), 8 * count);
        }
        return mine;
    }

private:
    std::string path_;
    bool joined_ = false;
    u32 rank_ = 0;
    std::array<int, kRanks> others_{-1, -1, -1, -1};
};

// ---- The set-up of the ring

constexpr u32 kOpen = 33, kConnect = 34, kStart = 35, kCables = 36, kNobody = ~0u;
// How many words a rank offers if all reach each other through a switch, and how many if cables connect them.
constexpr size_t kBySwitch = 105, kByCables = 207;

// An offer of a rank: its number, ten sizes, two addresses, and the keys of its buffers. `tests/ranks_check.py` has the
// same.
List offer_of(u32 rank, size_t count) {
    List offer{rank};
    offer.insert(offer.end(), 10, 7);
    offer.insert(offer.end(), 2, 0);
    for (int rail = 0; rail < 2; ++rail) offer.insert(offer.end(), {10, 0, 0, rank});
    offer.resize(count, rank);
    return offer;
}

bool is_there(const std::string &path) { return (bool)std::ifstream(path); }

class Rails {
public:
    // The answer to an order of the set-up, or nothing if it is another one. All come once, right after `Load`.
    List obey(u32 rank, const List &order, Ring &ring) {
        const u32 kind = order[0];
        if (kind < kOpen || kind > kCables) { over_ = over_ || kind != kLoad; return {}; }
        need(!over_ && rank < kRanks && (kind == kCables ? kOpen : kind) == next_,
            "the set-up of the ring comes in another order");
        ++next_;
        Words from(order);
        from.at = 2;
        if (kind == kOpen) {
            need(from.one() < 256, "an index that no address has");
            const std::string first = from.letters(), second = from.letters();
            need(!first.empty() && !second.empty() && first != second, "two network cards that aren't two");
            from.end();
            return message(kOpen, offer_of(rank, offer_));
        }
        if (kind == kCables) {
            const std::string map = from.letters();
            need(is_there(map), "there is no map of the cables at " + map);
            from.end();
            offer_ = kByCables;
            return message(kCables, offer_of(rank, offer_));
        }
        if (kind == kConnect) {
            for (u32 other = 0; other < kRanks; ++other) for (u32 word : offer_of(other, offer_)) {
                need(from.one() == word, "rank " + std::to_string(other) + " has offered something else");
            }
            from.end();
            ring.join(rank);
            List heard;
            for (u32 other = 0; other < kRanks; ++other) heard.push_back(other != rank);
            return message(kConnect, heard);
        }
        const u32 all = from.one(), cpu = from.one();
        need(all == 1 && (cpu < 1024 || cpu == kNobody), "a ring without some rank, or a CPU that isn't one");
        from.end();
        return message(kStart, {});
    }

private:
    u32 next_ = kOpen;
    size_t offer_ = kBySwitch;
    bool over_ = false;
};

// What the pack says, if it is a file.
List with_pack(List order) {
    Words from(order);
    from.at = 2 + 5;
    const std::string name = from.letters();
    if (name.rfind("toy ", 0) == 0) return order;
    std::ifstream file(name);
    const std::string all{std::istreambuf_iterator<char>(file), {}};
    need(all.rfind("toy ", 0) == 0, name + " isn't the pack of a toy");
    List words(order.begin() + 2, order.begin() + 2 + 5);
    words.push_back(all.size());
    words.resize(words.size() + (all.size() + 3) / 4);
    memcpy(&words[6], all.data(), all.size());
    return message(kLoad, words);
}

void answer_with(const List &answer) { give(1, answer.data(), 4 * answer.size()); }

// `hash` and `folder` are null if nobody has said them.
void serve(Mover &mover, Ring &ring, const char *hash, const char *folder) {
    Rails rails;
    u32 rank = kNobody;
    while (!mover.ended()) {
        List order(2);
        if (!take(0, order.data(), 8, true)) return;
        need(order[1] <= 1u << 24, "an order that is too long");
        order.resize(2 + (size_t)order[1]);
        if (order[1] > 0) take(0, &order[2], 4 * (size_t)order[1], false);
        if (order[0] == kLoad) order = with_pack(order);
        const List said = rails.obey(rank, order, ring);
        if (!said.empty()) { answer_with(said); continue; }
        if (const char *last = getenv("LAST"); last && order[0] == kStop) sleep(atoi(last));
        for (const List &one : in_a_row(order)) {
            std::vector<u64> shares = mover.obey(one);
            if (one[0] == kLoad) {
                rank = one[2];
                for (const char *layer : {"1", "14"}) need(!hash || is_there(std::string(folder) + "/engram_L" + layer
                    + "_rank" + std::to_string(rank) + ".bin"), "the Engram's table isn't there");
            }
            if (!shares.empty()) ring.join(rank);
            while (!shares.empty()) shares = mover.hear(ring.add(shares));
        }
        answer_with(mover.answer());
    }
}

}  // namespace

int main(int count, char **words) {
    if (count != 2 && count != 4) { fprintf(stderr, "%s RING [HASH FOLDER]\n", words[0]); return 2; }
    const char *hash = count == 4 ? words[2] : nullptr, *folder = count == 4 ? words[3] : nullptr;
    signal(SIGPIPE, SIG_IGN);
    Mover mover;
    Ring ring(words[1]);
    try {
        need(!hash || is_there(hash), "the Engram's hash file isn't there");
        serve(mover, ring, hash, folder);
    } catch (const Refused &refused) {
        fprintf(stderr, "mover: %s\n", refused.why.c_str());
        List all{(u32)refused.why.size()};
        all.resize(1 + (refused.why.size() + 3) / 4);
        memcpy(&all[1], refused.why.data(), refused.why.size());
        try { answer_with(message(kFailed, all)); } catch (const Refused &) {}
        return 1;
    }
    return 0;
}
