// Compares `drafts` with the C++ that it replaces, by way of the program `drafts_run`. DS41 is a checkout of ds41-fast
// at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/drafts_diff.cpp -o drafts_diff && ./drafts_diff PLAYS SEED ./drafts_run
//
// A play is some hundreds of passes with 1 to 64 slots, whose requests keep what they learn. The functions are the C++
// itself: `plan_depths`, `predraft_slot_cap`, `compute_predraft_compaction_plan`, `copy_cap`, `PromptLookup`,
// `AdaptiveWideCopyPolicy`, `accept_probability`, `copy_survival`, `profiled_budget::plan`, `RunScore` and
// `StaticSpecCostTable`. What `step_locked_tp4` does between them is written here again, line by line, for the settings
// that it has without any switch. The C++ counts in floats, so a tie may be broken another way: a play ends for the
// comparison where that happens, and it is counted. A tie is a copy of another length, another share of the rows, or
// another depth where the mean run is within 0.0003 of a bound, as the means are up to 0.00014 apart. Where the drafter
// gives no number for a slot, its chance is 0 here, as in `drafts`: the C++ uses an older estimate there.
#include "drafts_play.hpp"

namespace {
void begin(Words& in, std::vector<Request>& all, size_t slot, const Limits& limits) {
    Request r;
    r.temperature = below(2) ? 0.0f : below(2) ? 0.6f : 1.0f;
    const int kinds[] = {2, 5, 50, 5000};
    r.kinds = kinds[below(4)], r.again = below(100), r.right = 30 + below(71);
    for (int left = below(5) ? below(400) : below(4); left; --left) r.text.push_back(next_token(r));
    r.next_pos = below(30) ? int(r.text.size()) + (below(3) ? 0 : below(limits.places)) : 0;
    r.left = below(4) ? 1 + below(400) : 1 + below(10);
    r.index->append_batch(reinterpret_cast<const int32_t*>(r.text.data()), r.text.size());
    in.insert(in.end(), {1, uint32_t(slot), bits(r.temperature), uint32_t(r.next_pos), uint32_t(r.left)});
    put(in, r.text);
    all[slot] = std::move(r);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const size_t plays = std::strtoull(argv[1], nullptr, 10);
    rng.seed(std::strtoull(argv[2], nullptr, 10));
    Words in;
    std::vector<Pass> passes;
    size_t requests = 0;
    for (size_t play = 0; play < plays; ++play) {
        const int many = below(3) ? 2 + below(15) : 2 + below(63);
        const int places[] = {600, 4096, 32768, 1 << 20};
        const int rows[] = {64, 100, 192, 512, 4096}, heads[] = {0, 48, 64, 192, 1024};
        const Limits limits{places[below(4)], rows[below(3) ? 4 : below(5)], heads[below(3) ? 4 : below(5)]};
        std::vector<Request> all(size_t(std::min(many, limits.rows)));
        in.insert(in.end(), {0, uint32_t(limits.places), uint32_t(limits.rows), uint32_t(limits.heads)});
        for (size_t slot = 0; slot < all.size(); ++slot) begin(in, all, slot, limits), ++requests;
        uint64_t steps = below(4) ? uint64_t(below(1000)) : rng() >> 33;
        uint64_t epoch = uint64_t(below(1000));
        for (int left = 100 + below(300); left; --left) {
            std::vector<int> who;
            const int often = below(5) ? 100 : 30 + below(70);
            for (int slot = 0; slot < int(all.size()); ++slot) if (below(100) < often) who.push_back(slot);
            if (below(20) == 0) who.resize(std::min<size_t>(1, who.size())); // the others wait
            if (who.empty()) continue;
            ++steps, ++epoch;
            in.insert(in.end(), {2, uint32_t(steps), uint32_t(who.size())});
            in.insert(in.end(), who.begin(), who.end());
            for (const int slot : who) {
                Request& r = all[size_t(slot)];
                // How the text goes on, or nearly so. A request without a temperature of 0 hears nothing.
                r.certain.clear();
                if (r.temperature <= 0 && below(3) == 0)
                    for (int left = below(9); left; --left) r.certain.push_back(uint32_t(below(r.kinds)));
                put(in, r.certain);
            }
            std::vector<Slot> slots = plan(all, who, limits, steps);
            const int deepest = deepest_of(slots);
            std::vector<float> pi, sure;
            const int numbers = below(10);
            for (const Slot& slot : slots) {
                if (slot.neural < 0) continue;
                const Request& r = all[size_t(who[size_t(&slot - slots.data())])];
                const bool none = below(100) == 0;
                for (int j = 0; j < deepest; ++j) {
                    const float p = below(100) < r.right ? 1 - some() * some() * 0.3f : some();
                    sure.push_back(none ? below(2) ? -1.0f : NAN : below(200) ? p : below(3) ? some() * 1e-5f : 1.0f);
                    const float near = std::min(1.0f, std::max(0.0f, p + (some() - 0.5f) * 0.3f));
                    pi.push_back(below(50) ? near : below(2) ? some() : NAN);
                }
            }
            if (numbers < 2) pi.clear();
            if (numbers == 2) sure.clear();
            in.insert(in.end(), {3, uint32_t(epoch)});
            Words pi_bits, sure_bits;
            for (const float p : pi) pi_bits.push_back(bits(p));
            for (const float p : sure) sure_bits.push_back(bits(p));
            put(in, pi_bits), put(in, sure_bits);
            Pass pass = cut(all, who, slots, pi, sure, limits, epoch);
            pass.play = play;
            for (size_t i = 0; i < who.size(); ++i) {
                Request& r = all[size_t(who[i])];
                Slot& slot = slots[i];
                slot.k = std::min(slot.k, pass.counts[i]);
                const int base_pos = r.next_pos;
                Words tokens;
                int accepted = 0;
                const bool fails = below(300) == 0; // a pass that gives this request nothing
                while (!fails) {
                    const uint32_t token = next_token(r);
                    r.text.push_back(token), tokens.push_back(token);
                    const bool same = accepted < slot.k &&
                        (!slot.told.empty() ? slot.told[size_t(accepted)] == token : slot.copy ? uint32_t(slot.is.tokens[accepted]) == token : below(100) < r.right);
                    if (!same || int(tokens.size()) >= r.left) { accepted += same; break; }
                    ++accepted;
                }
                const int emitted = int(tokens.size());
                // Rows that weren't its drafts: tokens of the text that followed the drafter's, and branches.
                const int after = below(4) ? 0 : below(5), branches = below(4) ? 0 : below(5);
                for (const uint32_t token : tokens) r.index->append(int32_t(token));
                // 5691 to 5782
                r.last_accepted = slot.k > 0 && emitted > 0 ? accepted : 0;
                if (slot.neural >= 0 && slot.survivals > 0 && emitted > 0)
                    r.score.observe(slot.survival, slot.survivals, slot.k, std::min(accepted, slot.k));
                if (slot.k > 0 && emitted > 0) {
                    if (slot.copy) r.copies.observe_wide(slot.k, accepted);
                    else if (slot.told.empty()) r.copies.observe_narrow(
                        emitted, ds41::StaticSpecCostTable{}.step_ms(slot.k + 1 + after, branches, base_pos));
                }
                r.next_pos += emitted, r.left -= emitted;
                in.insert(in.end(), {4, uint32_t(i), uint32_t(slot.k), uint32_t(accepted),
                                     uint32_t(1750 * after + 1200 * branches)});
                put(in, tokens);
            }
            passes.push_back(std::move(pass));
            for (const int slot : who)
                if (all[size_t(slot)].left <= 0 || all[size_t(slot)].next_pos >= limits.places)
                    begin(in, all, size_t(slot), limits), ++requests;
        }
    }
    const std::string name = "/tmp/drafts_diff." + std::to_string(getpid());
    FILE* file = std::fopen(name.c_str(), "wb");
    if (!file || std::fwrite(in.data(), 4, in.size(), file) != in.size() || std::fclose(file)) return 2;
    FILE* program = popen((std::string(argv[3]) + " < " + name).c_str(), "r");
    if (!program) return 2;
    Words got(1);
    size_t have = 0, at = 0;
    while (const size_t more = std::fread(got.data() + have, 4, got.size() - have, program))
        if ((have += more) == got.size()) got.resize(2 * have);
    got.resize(have);
    const int status = pclose(program);
    std::remove(name.c_str());

    // For each slot: 0, 1 for the drafter, 2 for a copy or 3 for what is certain, how many, and how many tokens were the same. Then for each
    // how many are checked, and its eight chances.
    size_t wrong = status != 0, slots = 0, copies = 0, tables = 0, drafts = 0, checked = 0;
    size_t compared = 0, alone = 0, others = 0, skipped = 0;
    size_t lost = size_t(-1);
    double off = 0;
    for (const Pass& pass : passes) {
        const size_t many = pass.planned.size();
        const size_t words = many == 1 ? 3 : 12;
        if (at + words * many > got.size()) { ++wrong; break; }
        const uint32_t* sources = got.data() + at;
        const uint32_t* counts = sources + 3 * many;
        const uint32_t* chances = counts + many;
        at += words * many;
        if (pass.play == lost) { ++skipped; continue; }
        ++compared, slots += many, alone += many == 1;
        for (size_t i = 0; i < many; ++i) {
            const Slot& slot = pass.planned[i];
            const uint32_t kind = slot.k == 0 ? 0 : slot.copy ? 2 : slot.told.empty() ? 1 : 3;
            copies += kind == 2, tables += kind == 3, drafts += size_t(slot.k), checked += size_t(pass.counts[i]);
            const bool same = sources[3 * i] == kind && int(sources[3 * i + 1]) == slot.k
                && (kind != 2 || int(sources[3 * i + 2]) == slot.matched);
            if (!same) {
                const bool tie = slot.copy || sources[3 * i] == 2 || pass.near;
                lost = pass.play;
                (tie ? others : wrong)++;
                if (wrong && wrong < 6)
                    std::printf("pass %zu, slot %zu of %zu: %u with %u, not %u with %d\n", compared, i, many,
                                sources[3 * i], sources[3 * i + 1], kind, slot.k);
                break;
            }
            if (many == 1) continue;
            for (size_t j = 0; j < pass.chances[i].size(); ++j)
                off = std::max(off, std::fabs(chances[8 * i + j] / 1073741824.0 - double(pass.chances[i][j])));
            for (size_t j = pass.chances[i].size(); j < 8; ++j) wrong += chances[8 * i + j] != 0;
        }
        if (lost == pass.play) continue;
        for (size_t i = 0; i < many && many > 1; ++i) {
            if (int(counts[i]) == pass.counts[i]) continue;
            lost = pass.play;
            (pass.tied ? others : wrong)++;
            if (!pass.tied && wrong < 6)
                std::printf("pass %zu, slot %zu of %zu: %u of its drafts are checked, not %d\n", compared, i, many, counts[i],
                            pass.counts[i]);
            break;
        }
    }
    wrong += at != got.size();
    wrong += off > 5e-5; // a single chance of the C++ is up to 2.3e-5 from its own formula, see chances_diff.cpp
    std::printf("%zu requests, %zu passes, %zu of them compared, %zu with one slot; %zu slots, %zu copies, "
                "%zu times certain, "
                "%zu drafts, %zu checked; chances off by %.1e at most; %zu plays with another choice, %zu passes "
                "after it; exit %d: %zu wrong\n",
                requests, passes.size(), compared, alone, slots, copies, tables, drafts, checked, off, others, skipped,
                status, wrong);
    return wrong != 0;
}
