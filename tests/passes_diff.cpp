// Compares the program `passes` with the C++ that it replaces, byte for byte. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   c++ -std=c++17 -O2 -I$DS41/include tests/passes_diff.cpp -o passes_diff && ./passes_diff COUNT SEED PROGRAM [ARG...]
#include "ds41_sched.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;

void put(Bytes& out, uint64_t value, int size) {
    for (int i = 0; i < size; ++i) out.push_back(uint8_t(value >> (8 * i)));
}

struct Answer { int status; Bytes output; };

Answer run(char** command, const Bytes& input) {
    char in[] = "/tmp/passes-in-XXXXXX", out[] = "/tmp/passes-out-XXXXXX";
    const int in_file = mkstemp(in), out_file = mkstemp(out);
    if (in_file < 0 || out_file < 0) { std::perror("mkstemp"); std::exit(2); }
    unlink(in); unlink(out);
    if (write(in_file, input.data(), input.size()) != ssize_t(input.size())) { std::perror("write"); std::exit(2); }
    lseek(in_file, 0, SEEK_SET);
    const pid_t child = fork();
    if (child == 0) {
        dup2(in_file, 0); dup2(out_file, 1);
        const int none = open("/dev/null", O_WRONLY); dup2(none, 2);
        execvp(command[0], command); _exit(127);
    }
    int status = 0;
    waitpid(child, &status, 0);
    Answer answer{WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status), Bytes(size_t(lseek(out_file, 0, SEEK_END)))};
    if (pread(out_file, answer.output.data(), answer.output.size(), 0) != ssize_t(answer.output.size())) std::exit(2);
    close(in_file); close(out_file);
    return answer;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s COUNT SEED PROGRAM [ARG...]\n", argv[0]); return 2; }
    std::mt19937_64 rng(std::strtoull(argv[2], nullptr, 10));
    const auto any = [&](int64_t low, int64_t high) { return std::uniform_int_distribution<int64_t>(low, high)(rng); };
    uint64_t passes = 0, batched = 0, refused = 0;
    const int count = std::atoi(argv[1]);
    for (int turn = 0; turn < count; ++turn) {
        const int chunk = int(any(0, 9) ? any(1, 4096) : any(1, INT32_MAX));
        const int batch = int(any(0, 9) ? any(0, 1024) : any(0, INT32_MAX));
        const int slice = int(any(0, 9) ? any(0, 600) : any(0, INT32_MAX));
        const bool batching = any(0, 7) != 0;
        const size_t size = size_t(any(0, 19) ? any(0, 40) : any(0, 20000));
        const int64_t most = any(0, 2) == 0 ? 20 : any(0, 1) ? 700 : 5000;
        std::vector<ds41::PrefillSlicePlan> plan(size);
        std::vector<uint8_t> solo(size);
        Bytes input;
        put(input, uint32_t(chunk), 4); put(input, uint32_t(batch), 4); put(input, uint32_t(slice), 4);
        put(input, batching ? uint32_t(any(1, UINT32_MAX)) : 0, 4);
        for (size_t i = 0; i < size; ++i) {
            plan[i].chunk_tokens = any(0, 5) ? int(any(0, most)) : any(0, 3) ? 0 : INT32_MAX;
            solo[i] = any(0, 11) == 0;
            put(input, uint32_t(plan[i].chunk_tokens), 4);
            put(input, solo[i] ? uint32_t(any(1, UINT32_MAX)) : 0, 4);
        }
        Bytes expected;
        int status = 0;
        if (any(0, 24) == 0) {  // The end of the input is missing, or there is no room for a token.
            if (any(0, 1)) { const size_t left = size_t(any(0, int64_t(input.size()) - 1)); input.resize(left); status = left >= 16 && left % 8 == 0 ? -1 : 2; }
            else { input[0] = input[1] = input[2] = input[3] = 0; status = 2; }
            if (status < 0) { --turn; continue; }
            ++refused;
        } else {
            // The caller caps `batch` for `batch_invariant`, so this compares the grouping itself.
            for (const auto& group : ds41::group_prefill_slices(plan, chunk, batching, batch, slice, &solo, false)) {
                put(expected, group.start_idx, 8); put(expected, group.count, 8);
                put(expected, uint32_t(group.total_tokens), 4); put(expected, group.is_batched, 4);
                ++passes; batched += group.is_batched;
            }
        }
        const Answer answer = run(argv + 3, input);
        if (answer.status != status || answer.output != expected) {
            std::printf("[FAIL] request %d: status %d for %d, %zu bytes for %zu\n", turn, answer.status, status,
                        answer.output.size(), expected.size());
            return 1;
        }
    }
    std::printf("[PASS] %d requests, %llu passes, %llu of them batches, %llu requests refused\n", count,
                (unsigned long long)passes, (unsigned long long)batched, (unsigned long long)refused);
}
