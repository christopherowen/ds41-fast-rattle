// The production loop over a pass's rows, for one slot with a grammar and without a packet, a fork or a block check.
// prefix.inc, guard.inc and loop.inc are lines of 12_step_tp4.cuh, unchanged. Everything around them is a stand-in.
#include "ds41_grammar_mask.hpp"
// Both only with experts on a disk: rows that are cut, and drafts that end an answer.
#include "ds41_draft_end.hpp"
#include "ds41_tp2_cold_shield.hpp"
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
using namespace ds41::grammar;
extern "C" ds41_grammar_hooks_t session(uint32_t);
using V = std::vector<int32_t>;
namespace ds41::runtime {
#include "output.inc"
}
using Row = ds41::runtime::TokenSampleOutput;
#define need(x) do { if (!(x)) { std::fprintf(stderr, "FAILED line %d, record %d: %s\n", __LINE__, records + 1, #x); std::exit(1); } } while (0)
static int records = 0;
constexpr int n = 128, eos = 1, BEFORE = 3;
static_assert(eos == ds41::kEosTokenId);

// What the loop feeds beside the grammar. It only counts here.
struct Kv { size_t count = 0; void append_token(int32_t, uint64_t) { ++count; } };
struct Sam { size_t count = 0; void append_tokens(const int32_t*, size_t more) { count += more; } };
struct Copies { size_t count = 0; void add_source_tokens(const int32_t*, size_t more) { count += more; } };
struct ActiveReq {
    ds41_req_params_t params{};
    int32_t slot_id = 1, next_pos = 272, last_token = 77, generated = 0;
    bool ignore_eos = false;
    Kv kv; Sam sam; Copies copy_drafter;
    std::unique_ptr<int> pld_index;
    V committed;
    void on_committed_token(int32_t token) { committed.push_back(token); }
    GrammarController grammar;
#include "state.inc"
};
#include "check.inc"
#include "advance.inc"

struct Engine { bool use_tp4_runtime = true; };
struct Packet { int emitted; uint8_t reason; };
struct Verified { int accepted_drafts; int32_t final_token; };
struct Output { std::vector<Row> sampled; };
struct Slot {
    uint64_t req_id = 9;
    int slot_id = 1, base_pos = 272, batch_offset = 0, k_slot = 0, k_neural = 0, bv_idx = -1;
    bool used_copy_draft = false, end_draft = false;
    int32_t rows() const { return k_slot + 1; }
    int32_t draft_token_at(int at, const V& drafts, int) const { return drafts.at(at); }
};

// The hooks of the request that runs, observed from outside.
static ds41_grammar_hooks_t real;
static int calls, last;
static int32_t observe(void* own, const int32_t* tokens, size_t count) {
    ++calls;
    return last = real.advance_committed(own, tokens, count);
}
static void install(ActiveReq& r, unsigned kind, const V& before, int budget, int prior) {
    auto hooks = session(kind);
    real = hooks;
    hooks.advance_committed = observe;
    need(r.grammar.install(&hooks));
    for (int32_t token : before) need(r.grammar.advance_committed(&token, 1) == kAdvanceContinue);
    r.generated = BEFORE;
    r.params.max_tokens = BEFORE + budget;
    r.fault = static_cast<ds41::numeric_guard::Fault>(prior);
}

struct Got { V emitted; int accepted, primary, reason, cause, stop; std::string mask; };
static Got pass(ActiveReq& r, const V& draft_toks, const std::vector<Row>& rows) {
    need(rows.size() == draft_toks.size() + 1 && rows.size() <= 16);
    const int before = r.generated;
    const size_t known = r.committed.size();
    calls = last = 0;
    Engine own, *engine = &own;
    const Packet* packet = nullptr;
    const bool used_bv = false, used_fork_exact_fp64 = false;
    const int max_k_neural = static_cast<int>(draft_toks.size());
    std::vector<Verified> bv_outs;
    // Bad rows of other slots stand around this slot's own ones.
    const Row bad{31, ds41::numeric_guard::fault_score()};
    Output fout;
    fout.sampled = {bad, bad};
    fout.sampled.insert(fout.sampled.end(), rows.begin(), rows.end());
    fout.sampled.push_back(bad);
    Slot sds;
    sds.batch_offset = 2;
    sds.k_slot = sds.k_neural = max_k_neural;
    std::vector<ds41_step_token_t> produced;
    std::vector<uint64_t> finished_ids;
    int32_t step_emit_toks[16]{};
    int step_emit_n = 0, accepted_primary = 0;
    bool took_sibling = false;
    const int32_t live_rows = INT32_MAX, slot_live = sds.rows();
    int32_t cut_hit = 0, end_hit = 0;
#include "prefix.inc"
    need(cut_hit == 0 && end_hit == 0);
#include "guard.inc"
    need(grammar_inc_check);
#include "loop.inc"
    Got got{{}, accepted_drafts, accepted_primary, 0, static_cast<int>(r.fault), 0, "-"};
    for (const auto& one : produced) {
        need(got.reason == 0 && one.request_id == sds.req_id && one.is_finished == (one.finish_reason != 0));
        got.emitted.push_back(one.token_id);
        got.reason = one.finish_reason;
    }
    need(emitted == static_cast<int>(got.emitted.size()) && r.generated == before + emitted);
    need(V(r.committed.begin() + known, r.committed.end()) == got.emitted);
    need(last_emitted_tok == (emitted ? got.emitted.back() : r.last_token));
    need(req_done == (got.reason != 0) && finished_ids.size() == size_t(req_done));
    need(!(req_done && r.faulted()));
    need(accepted_primary == accepted_drafts);
    const bool dead = calls > 0 && last == kAdvanceDeadEnd;
    need(calls == emitted + dead);
    got.stop = got.reason ? got.reason : dead ? 5 : got.cause == 3 ? 3 : got.cause ? 4 : 0;
    if (got.stop == 0) {
        // What the session that goes on allows next.
        uint32_t mask[4]{};
        uint8_t active = 0;
        need(r.grammar.build_verify_masks(nullptr, 0, 4, mask, &active) && active);
        got.mask.clear();
        for (uint32_t word : mask) got.mask += (got.mask.empty() ? "" : ",") + std::to_string(word);
    }
    return got;
}

static std::string list(const V& all) {
    std::string text;
    for (int32_t one : all) text += (text.empty() ? "" : ",") + std::to_string(one);
    return text.empty() ? "-" : text;
}
static std::string spaced(const V& all) {
    std::string text = "[";
    for (int32_t one : all) text += (text == "[" ? " " : ", ") + std::to_string(one);
    return text + (all.empty() ? "]" : " ]");
}
static std::string results(const Got& got) {
    std::string text = list(got.emitted);
    for (int one : {got.accepted, got.primary, got.reason, got.cause, got.stop}) text += "\t" + std::to_string(one);
    return text + "\t" + got.mask;
}
static void put(const char* group, unsigned kind, const V& before, int budget, int prior, const V& draft,
                const std::vector<Row>& rows, const Got& got) {
    std::string given;
    for (const Row& row : rows) {
        given += (given.empty() ? "" : ",") + std::to_string(row.faulted() ? -1 : row.token_id) + ":"
            + std::to_string(std::bit_cast<uint64_t>(row.best_score));
    }
    std::cout << ++records << "\t" << group << "\t" << kind << "\t" << list(before) << "\t" << budget << "\t" << prior
              << "\t" << list(draft) << "\t" << given << "\t" << results(got) << "\n";
}

// A case of follow_diff.cpp: the same rows go through the production loop and through run_spec_verify_step_reference.
static std::ofstream cases("cases.log");
static int primary = 0;
static void test(unsigned kind, V draft, V wanted, int budget) {
    std::string prior;
    for (int world : {1, 2, 4}) {
        ds41::SampleParams sp{};
        sp.temperature = 0;
        auto logits = [&](const V& seq, std::vector<float>& v) {
            const int t = wanted.at(seq.size() - 1);
            v.assign(n, -20.f);
            if (t < 0) v.at(-t) = std::numeric_limits<float>::quiet_NaN();
            else v.at(t) = 4.f;
        };
        GrammarController reference;
        auto hooks = session(kind);
        need(reference.install(&hooks));
        const auto want = run_spec_verify_step_reference(reference, {0}, draft, n, sp, budget, eos, world, logits);

        ActiveReq r;
        install(r, kind, {}, budget, 0);
        std::vector<uint32_t> masks(wanted.size() * 4);
        std::vector<uint8_t> active(wanted.size());
        need(r.grammar.build_verify_masks(draft.data(), draft.size(), 4, masks.data(), active.data()));
        std::vector<Row> rows;
        V seq = {0}, inputs;
        for (size_t i = 0; i < wanted.size(); ++i) {
            if (i) seq.push_back(draft[i - 1]);
            std::vector<float> v;
            logits(seq, v);
            const auto got = sample_masked_token_exact(v.data(), n, i, sp, active[i] ? masks.data() + i * 4 : nullptr, 4, world);
            rows.push_back({got.token_id, got.score});
            need(rows.back().faulted() == got.faulted);
            inputs.push_back(got.faulted ? -1 : got.token_id);
        }
        const Got got = pass(r, draft, rows);
        need(got.emitted == want.emitted);
        need(got.accepted == want.accepted_drafts);
        // The reference says 4 at once. In production the next step does, and this pass only leaves the cause.
        need(want.finish_reason == (got.cause ? 4 : got.reason) && want.finished == (want.finish_reason != 0));
        const std::string now = spaced(inputs) + results(got);
        if (prior.empty()) prior = now;
        need(prior == now);
        if (world != 4) continue;
        const char* const why[] = {"Again", "End", "Limit", "Masked", "Numbers", "Stuck"};
        cases << "CASE " << kind << " " << budget << " " << spaced(draft) << " " << spaced(inputs) << " "
              << spaced(got.emitted) << " " << got.accepted << " " << why[got.stop];
        for (const auto& row : rows) cases << " " << std::bit_cast<uint64_t>(row.best_score);
        cases << "\n";
        put("primary", kind, {}, budget, 0, draft, rows, got);
        ++primary;
    }
}

// Rows and causes that follow_diff.cpp can't have. What should come out is written by hand from the source.
static Row bits(int32_t token, uint64_t score) { return {token, std::bit_cast<double>(score)}; }
static Row good(int32_t token) { return {token, 4.0}; }
constexpr uint64_t LOW = 0xfe37e43c8800759cULL, INF = 0x7ff0000000000000ULL, NOT = 0x7ff8000000000000ULL;
static Got raw(V before, int budget, int prior, V draft, std::vector<Row> rows, V emitted, int accepted, int cause, int stop) {
    ActiveReq r;
    install(r, 0, before, budget, prior);
    const Got got = pass(r, draft, rows);
    need(got.emitted == emitted);
    need(got.accepted == accepted);
    need(got.cause == cause);
    need(got.stop == stop);
    put("raw", 0, before, budget, prior, draft, rows, got);
    return got;
}
static void by_hand() {
    const V all{31, 64, 96};
    // Only rows that the walk reaches count, and the first fault stays.
    raw({}, 6, 0, all, {good(31), good(64), good(96), bits(31, INF)}, all, 3, 0, 1);
    raw({}, 2, 0, all, {good(31), good(64), bits(96, INF), bits(31, LOW)}, {31, 64}, 2, 0, 2);
    raw({}, 6, 0, {95, 64}, {good(31), bits(64, INF), bits(0, LOW)}, {31}, 0, 0, 0);
    raw({}, 6, 0, all, {good(31), bits(0, LOW), bits(96, INF), good(31)}, {31}, 1, 3, 3);
    raw({}, 6, 0, all, {good(31), bits(64, INF), bits(0, LOW), good(31)}, {31}, 1, 1, 4);
    raw({}, 6, 0, all, {good(31), bits(64, NOT), good(96), good(31)}, {31}, 1, 1, 4);
    raw({}, 6, 0, {31}, {bits(31, LOW), good(64)}, {}, 0, 3, 3);
    raw({}, 6, 0, {31}, {bits(31, INF), good(64)}, {}, 0, 1, 4);
    raw({}, 6, 0, {}, {bits(-1, LOW)}, {}, 0, 3, 3);
    raw({}, 6, 0, {}, {bits(-1, INF)}, {}, 0, 1, 4);
    // A bad score goes before a token that the grammar refuses, and that token before a bad later row.
    raw({}, 6, 0, {31}, {bits(65, INF), good(64)}, {}, 0, 1, 4);
    raw({}, 6, 0, {31, 65}, {good(31), good(65), bits(96, INF)}, {31}, 1, 3, 5);
    // No token with a sound score is no numerical fault here.
    raw({}, 6, 0, {}, {bits(-1, 0)}, {}, 0, 3, 5);
    // The limits of the score.
    raw({}, 6, 0, {}, {bits(31, 0xfe031cfd3999f7afULL)}, {31}, 0, 0, 0);
    raw({}, 6, 0, {}, {bits(31, 0xfe031cfd3999f7b0ULL)}, {}, 0, 3, 3);
    raw({}, 6, 0, {}, {bits(31, 0x7e37e43c8800759bULL)}, {31}, 0, 0, 0);
    raw({}, 6, 0, {}, {bits(31, 0x7e37e43c8800759cULL)}, {}, 0, 1, 4);
    raw({}, 6, 0, {}, {bits(31, 0xfff0000000000000ULL)}, {}, 0, 1, 4);
    // A request that is bad already gets nothing, and keeps its cause.
    for (int prior : {1, 2, 3}) {
        raw({}, 6, prior, all, {good(31), good(64), good(96), good(31)}, {}, 0, prior, prior == 3 ? 3 : 4);
        raw({}, 6, prior, {31}, {bits(31, prior == 3 ? INF : LOW), good(64)}, {}, 0, prior, prior == 3 ? 3 : 4);
    }
    // The end of the text goes before the limit, and the limit before a grammar that could go on.
    raw({31, 64}, 1, 0, {}, {good(96)}, {96}, 0, 0, 1);
    raw({31}, 1, 0, {}, {good(64)}, {64}, 0, 0, 2);
}
// Two passes of one live request. The second one only fits the session and the budget that the first one left.
static void carry(V draft, std::vector<Row> rows, V emitted, int accepted) {
    const Got alone = raw({}, 3, 0, draft, rows, emitted, accepted, 0, 0);
    ActiveReq r;
    install(r, 0, {}, 3, 0);
    const Got first = pass(r, draft, rows);
    need(results(first) == results(alone));
    const int left = r.params.max_tokens - r.generated;
    need(left == 3 - static_cast<int>(emitted.size()));
    const V next = emitted.size() == 1 ? V{64} : V{};
    const std::vector<Row> more = next.empty() ? std::vector<Row>{good(96)} : std::vector<Row>{good(64), good(96)};
    const Got second = pass(r, next, more);
    need(second.emitted == (next.empty() ? V{96} : V{64, 96}) && second.accepted == int(next.size()) && second.stop == 1);
    put("carry", 0, emitted, left, 0, next, more, second);
}

int main() {
    std::cout << "id\tgroup\tkind\tbefore\tbudget\tprior\tdraft\trows\temitted\taccepted\tprimary\treason\tcause\tstop\tmask\n";
#include "list.inc"
    by_hand();
    carry({95}, {good(31), bits(64, INF)}, {31}, 0);
    carry({}, {good(31)}, {31}, 0);
    carry({31}, {good(31), good(64)}, {31, 64}, 1);
    need(primary == 235 && records == 267);
    test(0, {31,64,96}, {31,-127,96,65}, 4);
    test(0, {31,64,96}, {31,64,96,-127}, 4);
    need(primary == 237 && records == 269);
    cases.close();
    need(cases.good() && std::cout.flush().good());
    std::cerr << primary << " primary cases with three partitions each, " << records - primary << " others\n";
}
