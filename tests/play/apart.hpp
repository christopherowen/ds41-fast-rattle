// The movers of four ranks as four processes (`process.cpp`), which get the same orders through pipes.

#pragma once

#include "ring.hpp"

#include <csignal>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace play {

class Apart {
public:
    Apart(const char *program, const std::string &ring) {
        for (One &one : all_) {
            int in[2], out[2];
            fail_unless(pipe2(in, O_CLOEXEC) == 0 && pipe2(out, O_CLOEXEC) == 0, "no pipes");
            one.child = fork();
            if (one.child == 0) {
                dup2(in[0], 0); dup2(out[1], 1);
                execl(program, program, ring.c_str(), (char *)nullptr);
                _exit(127);
            }
            close(in[0]); close(out[1]);
            one.to = in[1]; one.from = out[0];
        }
    }
    Apart(const Apart &) = delete;
    ~Apart() {
        for (One &one : all_) { close(one.to); close(one.from); kill(one.child, SIGKILL); }
        for (One &one : all_) waitpid(one.child, nullptr, 0);
    }

    void load(const std::vector<List> &orders) {
        for (int rank = 0; rank < kRanks; ++rank) send(rank, orders[rank]);
        for (int rank = 0; rank < kRanks; ++rank) fail_unless(receive(rank)[0] == kDone, "a process can't load");
    }
    // The answer of the first of these ranks.
    List obey(u32 ranks, const List &order) {
        List first;
        for (int rank = 0; rank < kRanks; ++rank) if (ranks >> rank & 1) send(rank, order);
        for (int rank = 0; rank < kRanks; ++rank) {
            if (!(ranks >> rank & 1)) continue;
            const List answer = receive(rank);
            if (first.empty()) first = answer;
            fail_unless(answer[0] == first[0], "two processes answer in other ways");
        }
        return first;
    }

private:
    struct One { int to = -1, from = -1; pid_t child = 0; };
    std::array<One, kRanks> all_;

    void send(int rank, const List &order) {
        const char *data = (const char *)order.data();
        for (size_t at = 0; at < 4 * order.size();) {
            const ssize_t count = write(all_[rank].to, data + at, 4 * order.size() - at);
            fail_unless(count > 0, text("the process of rank %d is gone", rank));
            at += count;
        }
    }
    void take(int rank, u32 *to, size_t words) {
        for (size_t at = 0; at < 4 * words;) {
            const ssize_t count = read(all_[rank].from, (char *)to + at, 4 * words - at);
            fail_unless(count > 0, text("the process of rank %d has ended", rank));
            at += count;
        }
    }
    List receive(int rank) {
        List answer(2);
        take(rank, answer.data(), 2);
        answer.resize(2 + (size_t)answer[1]);
        take(rank, answer.data() + 2, answer[1]);
        if (answer[0] == kFailed) throw Failure{text("the process of rank %d refuses: ", rank)
            + std::string((const char *)&answer[3], answer.at(2))};
        return answer;
    }
};

}  // namespace play
