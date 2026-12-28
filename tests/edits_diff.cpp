// Compares `edits` with the C++ that it replaces, by way of the program `edits_run`, which is the tokenizer of both.
// DS41 is a checkout of ds41-fast at the commit in upstreams.json.
//   g++ -std=c++17 -O2 -I$DS41/include tests/edits_diff.cpp -o edits_diff && ./edits_diff COUNT SEED ./edits_run
//
// Each request has a prompt and an answer that repeats parts of it with changes: records in another form, code with
// other names, numbered lines, lists that count on, or noise. Behind each token of the answer both make drafts, some of
// them behind tokens of the drafter, and these have to have the same tokens, reasons and chances.
#include "edits_play.hpp"

#include <cmath>

namespace {
using namespace edits_play;
using ds41::edit_copy::Draft;
using ds41::edit_copy::EditCopy;
struct Totals { uint64_t tokens = 0, drafts = 0, drafted = 0, right = 0, ahead = 0, ties = 0, waits = 0, longest = 0; } all;
std::map<int, uint64_t> reasons;
double most_off = 0;
void compare(const EditCopy& theirs, const Ids& ahead, int most, const Ids& answer, size_t at) {
    const Draft is = theirs.propose(most, ahead.data(), int(ahead.size()));
    std::string question;
    put(question, 4); put(question, uint32_t(most)); put(question, ahead);
    const std::string ours = ask(question);
    const int n = int(number(ours, 0));
    if (ours.size() != 4 + 12 * size_t(n)) fail("a wrong answer");
    bool same = n == is.n;
    for (int i = 0; i < std::min(n, is.n); ++i) {
        const int32_t token = int32_t(number(ours, size_t(4 + 12 * i)));
        const double chance = number(ours, size_t(8 + 12 * i)) / 1073741824.0;
        const int reason = int(number(ours, size_t(12 + 12 * i)));
        const int why = is.why[i] == ds41::edit_copy::kInside ? 254 : is.why[i] == ds41::edit_copy::kSure ? 255 : is.why[i];
        const double off = std::fabs(chance - double(is.p[i]));
        most_off = std::max(most_off, off);
        same &= token == is.token[i] && reason == why && off < 1e-4;
        ++reasons[why];
        if (at + ahead.size() + size_t(i) < answer.size() && token == answer[at + ahead.size() + size_t(i)]) ++all.right;
    }
    ++all.drafts; all.drafted += uint64_t(is.n); all.ahead += !ahead.empty(); all.longest = std::max(all.longest, uint64_t(is.n));
    if (same) return;
    std::printf("token %zu, %zu ahead, at most %d:\n", at, ahead.size(), most);
    for (int i = 0; i < is.n; ++i) std::printf(" %d '%s' %.5f %d;", is.token[i], std::string(text_of(nullptr, is.token[i])).c_str(), double(is.p[i]), is.why[i]);
    std::printf("\nand here:\n");
    for (int i = 0; i < n; ++i) { const auto id = int32_t(number(ours, size_t(4 + 12 * i))); std::printf(" %d '%s' %.5f %u;", id, std::string(text_of(nullptr, id)).c_str(), number(ours, size_t(8 + 12 * i)) / 1073741824.0, number(ours, size_t(12 + 12 * i))); }
    const std::string text(theirs.view(0, theirs.size()));
    std::printf("\nbehind:\n%s\n", text.substr(text.size() - std::min<size_t>(text.size(), 1500)).c_str());
    fail("different drafts");
}
void run() {
    const Request q = request();
    EditCopy theirs(ds41::edit_copy::Tokenizer{nullptr, text_of, encode});
    theirs.store_prompt(q.prompt.data(), q.prompt.size());
    theirs.catch_up();
    std::string question;
    put(question, 2); put(question, q.prompt);
    all.waits += number(ask(question), 0) > 1;
    const size_t end = std::min<size_t>(q.answer.size(), size_t(60 + below(1200)));
    for (size_t at = 0; at < end;) {
        if (below(10)) compare(theirs, {}, below(4) ? 15 : 1 + below(15), q.answer, at);
        if (below(3) == 0) {
            Ids ahead(q.answer.begin() + std::ptrdiff_t(at), q.answer.begin() + std::ptrdiff_t(std::min(q.answer.size(), at + size_t(1 + below(8)))));
            if (below(5) == 0) ahead[size_t(below(int(ahead.size())))] = below(2) ? below(129280) : specials[size_t(below(int(specials.size())))];
            compare(theirs, ahead, 15 - int(ahead.size()), q.answer, at);
        }
        Ids next;
        for (int i = below(3) ? 1 : 1 + below(9); i > 0 && at < end; --i) next.push_back(q.answer[at++]);
        for (const int32_t id : next) theirs.append(id);
        question.clear(); put(question, 3); put(question, next);
        all.waits += number(ask(question), 0) > 1;
        all.tokens += next.size();
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) fail("COUNT SEED PROGRAM");
    start(argv[3]);
    const long count = std::atol(argv[1]);
    const uint64_t seed = std::strtoull(argv[2], nullptr, 10);
    for (long i = 0; i < count; ++i) { rng.seed(seed * 1000003 + uint64_t(i)); try { run(); } catch (...) { std::printf("request %ld\n", i); throw; } }
    std::printf("%ld requests, %llu tokens, %llu drafts with %llu tokens, %llu of them right, the longest %llu, %llu behind tokens of the drafter\n", count, (unsigned long long)all.tokens, (unsigned long long)all.drafts, (unsigned long long)all.drafted, (unsigned long long)all.right, (unsigned long long)all.longest, (unsigned long long)all.ahead);
    std::printf("%llu texts turned into tokens, chances at most %.1e apart; reasons:", (unsigned long long)encoded, most_off);
    for (const auto& [why, times] : reasons) std::printf(" %d: %llu", why, (unsigned long long)times);
    std::printf("\nkinds:");
    for (const auto& [kind, times] : kinds) std::printf(" %s %d", kind.c_str(), times);
    std::printf("\n");
    // 4 and 8 are rules that others nearly always outdo until they were right.
    if (count >= 200) for (int why = 0; why < 20; ++why) if (why != 4 && why != 8 && !reasons.count(why)) { std::printf("no draft for reason %d\n", why); return 1; }
    return 0;
}
