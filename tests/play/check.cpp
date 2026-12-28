// Tries the stand-ins for the movers with a small engine of its own, which uses all orders.
//
//   g++ -std=c++17 -O2 play/check.cpp -o play_check && ./play_check SCHEDULES SEED
//
// Each slot writes a text in pages of its own. Prompts run in chunks, also some layers at a time. Then come tokens,
// alone or with drafts, and slots with branches. Texts are kept and restored, also in other slots, with copies of their
// pages. Slabs get memory and lose it, and now and then there is none. All tokens have to be those that the model gives
// one at a time.
//
// At the end of each schedule comes an order that no mover may take, and all four have to refuse it.

#include "ring.hpp"

#include <cinttypes>
#include <cstdlib>
#include <set>

using namespace play;

namespace {

struct Text {
    List prompt, wanted;  // what the model gives after the prompt
    Sample sample{};
    bool used = false;
    u32 length = 0;       // rows that ran
    u32 layer = 0, rows = 0;
    std::array<List, kSources> pages;
    // The token at a place, as far as the engine may know it.
    u32 at(u32 place) const { return place < prompt.size() ? prompt[place] : wanted[place - prompt.size()]; }
    u32 end() const { return prompt.size() + wanted.size() - 1; }
};
struct Checkpoint { Text text; };

class Small {
public:
    explicit Small(u64 seed) : rng_(seed), ring_(nullptr) {}

    void play() {
        slab_ = rng_.within(1, 40);
        slabs_ = rng_.within(1500 / slab_ + 1, 3000 / slab_ + 1);
        const u32 memory = rng_.within(slabs_ / 5, slabs_) + 1;
        words_ = rng_.within(2, 30);
        const u32 few = rng_.within(3, 40);
        ring_.load(Ring::loads(8192, slab_ * slabs_, slab_, text("toy %u %u %u", words_, few, memory)));
        few_ = few;
        obey(message(kWarm, {}));
        texts_.resize(rng_.within(2, 9));
        for (u32 step = 0; step < 400; ++step) {
            const u32 number = rng_.below(texts_.size());
            Text &one = texts_[number];
            if (!one.used) begin(number);
            else if (one.layer > 0 && rng_.once_in(10)) end(number);
            else if (one.layer > 0 || one.length < one.prompt.size()) prompt(number);
            else if (one.length >= one.end() || rng_.once_in(40)) end(number);
            else if (rng_.once_in(12)) keep(number);
            else if (rng_.once_in(5)) branch(number);
            else decode();
            if (rng_.once_in(30)) give_back();
        }
        refuse();
    }
    static u64 tokens, drafts, firsts, right, forks, kept, full, refused, rows, longest;

private:
    Rng rng_;
    Ring ring_;
    u32 slab_ = 1, slabs_ = 1, words_ = 2, few_ = 1, names_ = 0;
    std::set<u32> have_, free_;  // slabs with memory, and pages of these that nobody has
    std::vector<Text> texts_;
    std::map<u32, Checkpoint> kept_;
    std::array<std::array<List, kSources>, kSlots> told_;  // the tables of each slot in its last pass

    std::vector<List> held_;  // orders that go out in a row with the next one, since nobody needs their answer

    void send_held() {
        std::vector<List> all;
        all.swap(held_);
        if (all.empty()) return;
        fail_unless(ring_.obey(all.size() == 1 ? all[0] : row(all))[0] == kDone, "a row of quiet orders got another answer");
    }
    static List row(const std::vector<List> &all) {
        List words{(u32)all.size()};
        for (const List &one : all) words.insert(words.end(), one.begin(), one.end());
        return message(kRow, words);
    }
    List send(const List &order) {
        if (held_.empty()) return ring_.obey(order);
        held_.push_back(order);
        std::vector<List> all;
        all.swap(held_);
        ++rows;
        longest = std::max<u64>(longest, all.size());
        return ring_.obey(row(all));
    }

    List obey(const List &order, u32 wanted = kDone) {
        if (order[0] == kUnmap || order[0] == kWarm) send_held();
        else if (wanted == kDone && rng_.below(2)) { held_.push_back(order); return message(kDone, {}); }
        const List answer = send(order);
        fail_unless(answer[0] == wanted, text("order %u got answer %u", order[0], answer[0]));
        return answer;
    }

    // ---- Pages

    bool page(List &to) {
        if (free_.empty()) {
            List some;
            for (u32 slab = 0; slab < slabs_ && some.size() < 3; ++slab) if (!have_.count(slab)
                && rng_.below(2)) some.push_back(slab);
            if (some.empty()) return false;
            List words;
            put(words, some);
            send_held();
            if (ring_.obey(message(kMap, words))[0] == kFull) { ++full; return false; }
            for (u32 slab : some) { have_.insert(slab); for (u32 at = 0; at < slab_;
                ++at) free_.insert(slab * slab_ + at); }
        }
        auto found = free_.lower_bound(rng_.below(slab_ * slabs_));
        if (found == free_.end()) found = free_.begin();
        to.push_back(*found);
        free_.erase(found);
        return true;
    }
    bool grow(Text &one, u32 tokens) {
        for (int source = 0; source < kSources; ++source) {
            while (one.pages[source].size() * kPage < entries_of(source,
                tokens + 1)) if (!page(one.pages[source])) return false;
        }
        return true;
    }
    void drop(std::array<List, kSources> &pages) {
        for (List &list : pages) { free_.insert(list.begin(), list.end()); list.clear(); }
    }
    // Slabs that nobody uses lose their memory.
    void give_back() {
        List some;
        for (u32 slab : have_) {
            bool unused = true;
            for (u32 at = 0; at < slab_; ++at) unused &= free_.count(slab * slab_ + at) == 1;
            if (unused && rng_.below(2)) some.push_back(slab);
        }
        if (some.empty()) return;
        List words;
        put(words, some);
        obey(message(kUnmap, words));
        for (u32 slab : some) { have_.erase(slab); for (u32 at = 0; at < slab_; ++at) free_.erase(slab * slab_ + at); }
    }

    // ---- Passes

    struct Piece { u32 slot, from; List tokens, drafts; const std::array<List, kSources> *pages; u32 prompt;
        Sample sample; };
    List run(u32 kind, u32 from, u32 to, const std::vector<std::pair<u32, u32>> &copies,
        const std::vector<Piece> &pieces) {
        List words{0, (u32)pieces.size()}, work{kind, from, to, (u32)copies.size(), (u32)pieces.size()};
        for (const auto &[of, to] : copies) { work.push_back(of); work.push_back(to); }
        for (const Piece &one : pieces) {
            words.push_back(one.prompt);
            words.insert(words.end(), one.sample.begin(), one.sample.end());
            work.push_back(one.slot);
            work.push_back(one.from);
            put(work, one.tokens);
            put(work, one.drafts);
            for (int source = 0; source < kSources; ++source) {
                const List &next = (*one.pages)[source];
                List &old = told_[one.slot][source];
                u32 same = 0;
                while (same < old.size() && same < next.size() && old[same] == next[same]) ++same;
                work.push_back(same);
                put(work, List(next.begin() + same, next.end()));
                old = next;
            }
        }
        put(words, work);
        const List answer = obey(message(kRun, words), kTokens);
        return List(answer.begin() + 3, answer.end());
    }

    void begin(u32 number) {
        Text &one = texts_[number];
        // Some go on from a checkpoint, in pages of their own.
        if (!kept_.empty() && rng_.below(2)) {
            const auto &[name, checkpoint] = *std::next(kept_.begin(), rng_.below(kept_.size()));
            Text next = checkpoint.text;
            next.pages = {};
            if (!grow(next, next.length)) { drop(next.pages); return; }
            obey(message(kReset, {1, number}));
            obey(message(kRestore, {number, next.length, name}));
            // The state after its last row is there.
            List words{1, number, next.length - 1};
            words.insert(words.end(), next.sample.begin(), next.sample.end());
            const List got = obey(message(kChoose, words), kTokens);
            fail_unless(got[3] == next.at(next.length), "a restored slot has another state");
            std::vector<std::pair<u32, u32>> copies;
            for (int source = 0; source < kSources; ++source) for (size_t at = 0; at < next.pages[source].size()
                && at < checkpoint.text.pages[source].size();
                ++at) copies.push_back({checkpoint.text.pages[source][at], next.pages[source][at]});
            const List token = run(kDecode, 0, kLayers, copies,
                {{number, next.length, {next.at(next.length)}, {}, &next.pages, 0, next.sample}});
            one = next;
            took(one, token);
            return;
        }
        one = Text();
        one.used = true;
        const u32 count = rng_.once_in(4) ? rng_.within(2000, 7000) : rng_.scaled(900);
        for (u32 at = 0; at < count; ++at) one.prompt.push_back(rng_.below(rng_.once_in(3) ? 2 : kImage));
        one.sample = {(u32)rng_(), (u32)rng_(), rng_.below(2) ? as_word(0.5f) : 0, as_word(1), 3};
        Alone alone;
        for (u32 token : one.prompt) alone.add(token);
        for (u32 left = rng_.within(2, 60); left > 0; --left) {
            one.wanted.push_back(alone.next(one.sample, words_));
            alone.add(one.wanted.back());
        }
        obey(message(kReset, {1, number}));
    }

    // Checks the token after the last row, and counts the row.
    void took(Text &one, const List &tokens, u32 rows = 1) {
        one.length += rows;
        fail_unless(tokens.back() == one.at(one.length),
            text("token %u at %u, and it should be %u", tokens.back(), one.length, one.at(one.length)));
        Small::tokens += rows;
    }

    void prompt(u32 number) {
        Text &one = texts_[number];
        if (one.layer == 0) one.rows = std::min<u32>(one.prompt.size() - one.length, rng_.scaled(3000));
        const u32 rows = one.rows, end = one.length + rows;
        if (!grow(one, end)) { this->end(number); return; }
        u32 to = kLayers;
        if (rows > few_ && one.layer < 20 && rng_.below(2)) {
            to = rng_.within(std::max(2u, one.layer + 1), 20);
            if (to == 14) to = 15;
        }
        const u32 kind = end == one.prompt.size() ? kPromptEnd : kPrompt;
        const List tokens = run(kind, one.layer, to, {},
            {{number, one.length, List(one.prompt.begin() + one.length, one.prompt.begin() + end), {}, &one.pages,
            (u32)one.prompt.size(), one.sample}});
        one.layer = to % kLayers;
        if (to != kLayers) return;
        if (kind == kPromptEnd) took(one, tokens, rows); else one.length = end;
    }

    bool writes(const Text &one) const { return one.used && one.layer == 0 && one.length >= one.prompt.size()
        && one.length < one.end(); }

    // The next token of some slots, with drafts for some of these.
    void decode() {
        std::vector<u32> all;
        for (u32 at = 0; at < texts_.size(); ++at) if (writes(texts_[at]) && rng_.below(3)
            && grow(texts_[at], texts_[at].length + kUnsure)) all.push_back(at);
        if (all.empty()) return;
        const u32 depth = rng_.within(1, kDrafted);
        const bool guesses = rng_.below(2);
        List drafts;
        if (guesses) drafts = draft(all, depth);
        std::vector<Piece> pieces;
        for (u32 at = 0; at < all.size(); ++at) {
            const Text &one = texts_[all[at]];
            const u32 left = one.end() - one.length - 1;
            Piece next{all[at], one.length, {one.at(one.length)}, {}, &one.pages, 0, one.sample};
            if (guesses && rng_.below(5)) next.drafts.assign(drafts.begin() + at * depth,
                drafts.begin() + at * depth + std::min(left, rng_.within(0, depth)));
            // Tokens of the text may follow the drafter's.
            const u32 most = guesses && rng_.once_in(4) ? std::min(left, kUnsure - 1) : 0;
            while (next.drafts.size() < most && rng_.below(12))
                next.drafts.push_back(one.at(one.length + 1 + next.drafts.size()));
            pieces.push_back(next);
        }
        const List got = run(kDecode, 0, kLayers, {}, pieces);
        if (rng_.once_in(3)) ask_experts(got.size());
        List cuts;
        u32 first = 0, count = 0;
        const bool waits = std::any_of(pieces.begin(), pieces.end(), [](const Piece &one) { return !one.drafts.empty(); });
        for (const Piece &piece : pieces) {
            Text &one = texts_[piece.slot];
            u32 right = 0;
            while (right < piece.drafts.size() && piece.drafts[right] == got[first + right]) ++right;
            const List tokens(got.begin() + first, got.begin() + first + right + 1);
            for (u32 at = 0; at <= right; ++at) fail_unless(tokens[at] == one.at(one.length + 1 + at),
                text("token %u of a pass with drafts is wrong", at));
            Small::drafts += right;
            took(one, tokens, right + 1);
            first += 1 + piece.drafts.size();
            if (piece.drafts.empty()) {
                // The drafter waits for its row too.
                if (waits) { ++count; cuts.insert(cuts.end(), {piece.slot, one.length, 1}); }
                continue;
            }
            ++firsts;
            Small::right += right > 0;
            ++count;
            // Now and then all of the pass goes, and its first rows run again.
            const u32 stay = rng_.once_in(8) ? 0 : right + 1;
            one.length -= right + 1 - stay;
            cuts.insert(cuts.end(), {piece.slot, one.length, stay});
        }
        if (count > 0) { cuts.insert(cuts.begin(), count); obey(message(kCut, cuts)); }
    }

    List draft(const std::vector<u32> &all, u32 depth) {
        List words{depth, (u32)all.size()};
        for (u32 at : all) {
            const Text &one = texts_[at];
            words.insert(words.end(), {at, one.at(one.length), one.length, depth});
            words.insert(words.end(), one.sample.begin(), one.sample.end());
        }
        const List got = obey(message(kDraft, words), kDrafts);
        fail_unless(got[2] == all.size() * depth, "drafts of another number");
        // Five lists. The last two are only for a slot that is alone, and have two words for each choice.
        u32 at = 2;
        std::vector<u32> sizes;
        for (int list = 0; list < 5 && at < got.size(); ++list) { sizes.push_back(got[at]); at += 1 + got[at]; }
        const u32 others = all.size() == 1 ? 4 * depth : 0, after = others && got[2 + 3 * (1 + got[2]) + 1] != kAbsent
            ? 2 * std::min(depth - 1, 2u) : 0;
        fail_unless(at == got.size() && sizes == std::vector<u32>{got[2], got[2], got[2], others, after},
            "lists of drafts that don't fit");
        return List(got.begin() + 3, got.begin() + 3 + got[2]);
    }
    void ask_experts(u32 rows) {
        const List got = send(message(kExperts, {}));
        fail_unless(got[0] == kExpertsOf && got[2] == 12 * rows, "the experts of other rows");
        for (u32 at = 0; at < got[2]; ++at) fail_unless((got[3 + at] & 0xffff) < got[3 + at] >> 16
            && got[3 + at] >> 16 < 384, "experts out of order");
    }

    // A slot runs drafts, and others run other tokens after some of these.
    void branch(u32 number) {
        Text &one = texts_[number];
        const u32 left = one.end() - one.length;
        std::vector<u32> others;
        for (u32 at = texts_.size(); at < texts_.size() + kBranches; ++at) others.push_back(at);
        const u32 count = rng_.within(1, kBranches), depth = std::min(left - 1, rng_.within(0, 5));
        if (left < 12 || !grow(one, one.length + 12)) return;
        // The drafts are right up to some place.
        List drafts;
        for (u32 at = 0; at < depth; ++at) drafts.push_back(rng_.once_in(5)
            ? (one.at(one.length + 1 + at) + 1) % words_ : one.at(one.length + 1 + at));
        struct Way { u32 slot, depth; List tokens; std::array<List, kSources> pages; };
        std::vector<Way> ways;
        List words{number, one.length, count};
        std::vector<std::pair<u32, u32>> copies;
        for (u32 at = 0; at < count; ++at) {
            Way way{others[at], rng_.within(0, depth), {}, {}};
            // It goes another way than the drafts, and may be right.
            const u32 length = at == 0 ? rng_.within(1, kBranch) : 1;
            for (u32 next = 0; next < length; ++next) way.tokens.push_back(rng_.once_in(3) ? rng_.below(words_)
                : one.at(one.length + 1 + way.depth + next));
            words.insert(words.end(), {way.slot, way.depth, length});
            // It has the slot's pages, but for those that it writes.
            for (int source = 0; source < kSources; ++source) {
                const u32 first = entries_of(source, one.length + way.depth + 1), old = entries_of(source, one.length);
                const u32 last = entries_of(source, one.length + way.depth + 1 + length);
                List &pages = way.pages[source];
                pages = one.pages[source];
                pages.resize(std::min<size_t>(pages.size(), (std::max(last, first) + kPage - 1) / kPage));
                for (u32 place = first / kPage; place < pages.size(); ++place) {
                    List own;
                    if (!page(own)) { for (Way &all : ways) drop_own(all.pages, one.pages);
                        drop_own(way.pages, one.pages); return; }
                    if (place * kPage < old) copies.push_back({pages[place], own[0]});
                    pages[place] = own[0];
                }
            }
            ways.push_back(way);
        }
        obey(message(kBranchOff, words));
        std::vector<Piece> pieces{{number, one.length, {one.at(one.length)}, drafts, &one.pages, 0, one.sample}};
        for (const Way &way : ways) pieces.push_back({way.slot, one.length + way.depth + 1, way.tokens, {}, &way.pages,
            0, one.sample});
        const List got = run(kDecode, 0, kLayers, copies, pieces);
        ++forks;
        u32 right = 0;
        while (right < depth && drafts[right] == got[right]) ++right;
        // A branch wins if the slot's drafts are right up to it, and its first token is the one that comes next.
        u32 winner = kAbsent, kept = 0, first = 1 + depth, best = 0;
        List next(got.begin(), got.begin() + right + 1);
        for (const Way &way : ways) {
            u32 good = 0;
            if (way.depth <= right && way.tokens[0] == got[way.depth]) {
                good = 1;
                while (good < way.tokens.size() && way.tokens[good] == got[first + good - 1]) ++good;
            }
            if (good > 0 && way.depth + 1 + good > std::max(best, right + 1)) {
                winner = way.slot;
                kept = good;
                best = way.depth + 1 + good;
                next.assign(got.begin(), got.begin() + way.depth + 1);
                next.insert(next.end(), got.begin() + first, got.begin() + first + good);
            }
            first += way.tokens.size();
        }
        for (u32 at = 0; at < next.size(); ++at) fail_unless(next[at] == one.at(one.length + 1 + at),
            text("token %u of a pass with branches is wrong", at));
        obey(message(kJoin, {number, winner, kept}));
        if (winner == kAbsent) {
            if (depth > 0) obey(message(kCut, {1, number, one.length + right + 1, right + 1}));
            took(one, next, right + 1);
        } else {
            took(one, next, best);
        }
        for (Way &way : ways) drop_own(way.pages, one.pages);
    }
    void drop_own(std::array<List, kSources> &pages, const std::array<List, kSources> &others) {
        for (int source = 0; source < kSources; ++source) for (size_t at = 0; at < pages[source].size();
            ++at) if (at >= others[source].size()
            || pages[source][at] != others[source][at]) free_.insert(pages[source][at]);
    }

    void keep(u32 number) {
        Text &one = texts_[number];
        if (kept_.size() >= 3) {
            const auto old = std::next(kept_.begin(), rng_.below(kept_.size()));
            obey(message(kForget, {1, old->first}));
            drop(old->second.text.pages);
            kept_.erase(old);
        }
        // The checkpoint takes the pages, and the slot goes on in it later, or not at all.
        obey(message(kKeep, {number, one.length, ++names_}));
        kept_[names_].text = one;
        ++kept;
        one = Text();
        for (u32 at = 0; at < 3 && !texts_[number].used; ++at) begin(number);
    }

    void end(u32 number) {
        Text &one = texts_[number];
        if (one.layer > 0 && rng_.below(2)) obey(message(kCut, {1, number, one.length, 0}));
        drop(one.pages);
        one = Text();
    }

    // ---- What no mover may take

    void refuse() {
        std::vector<List> wrong{
            message(kLoad, {0, 8192, slab_ * slabs_, slab_, 1, 0}),
            message(kMap, {0}),
            message(kMap, {2, 1, 0}),
            message(kMap, {1, slabs_}),
            message(kUnmap, {1, slabs_ - 1}),
            message(kRestore, {0, 1, names_ + 1}),
            message(kForget, {1, names_ + 1}),
            message(kReset, {2, 1, 1}),
            message(kReset, {1, kSlots}),
            message(kJoin, {0, kAbsent, 0}),
            message(kKeep, {63, 0, 77}),
            message(kReplay, {63, 128, 192}),
            message(kReplay, {63, 0, 128}),
            message(kExperts, {1}),
            message(18, {}),
            message(kRow, {0}),
            message(kRow, {1, kForget, 1, 0}),
            message(kRow, {2, kForget, 1, 0}),
            message(kRow, {2, kExperts, 0, kForget, 1, 0}),
            message(kRow, {2, kForget, 1, 0, kWarm, 0}),
            message(kRow, {2, kForget, 1, 0, kStop, 0}),
            message(kRow, {2, kForget, 1, 0, kRow, 7, 2, kForget, 1, 0, kForget, 1, 0}),
            row({message(kForget, {0}), message(kReset, {1, kSlots}), message(kForget, {0})}),
            {kReset, 3, 1, 1},
        };
        if (have_.count(slabs_ - 1)) wrong[4] = message(kMap, {1, slabs_ - 1});
        u32 gone = 0;
        while (have_.count(gone)) ++gone;
        for (u32 at = 0; at < texts_.size(); ++at) {
            const Text &one = texts_[at];
            if (!writes(one)) continue;
            const Piece piece{at, one.length, {one.at(one.length)}, {}, &one.pages, 0, one.sample};
            wrong.push_back(message(kKeep, {at, one.length + 1, 77}));
            wrong.push_back(message(kReplay, {at, 128, 256}));
            wrong.push_back(message(kCut, {1, at, one.length + 1, 0}));
            wrong.push_back(message(kAhead, {at, one.length - 1, 1, one.at(one.length - 1) + 1}));
            // Slots that lose their window can't go on, and neither can one whose drafts nobody decided on.
            const u32 kind = rng_.below(6);
            if (kind == 0) { obey(message(kCut, {1, at, one.length - 1, 0}));
                refused_run({{at, one.length - 1, {one.at(one.length - 1)}, {}, &one.pages, 0, one.sample}}); return; }
            if (kind == 1 && gone < slabs_) { Piece other = piece; std::array<List, kSources> pages = one.pages;
                pages[3][(one.length - 1) / kPage] = gone * slab_; other.pages = &pages; refused_run({other}); return; }
            if (kind == 2) { refused_run({piece, piece}); return; }
            if (kind == 3) { Piece other = piece; other.from += 1; refused_run({other}); return; }
            if (kind == 4 && one.length + 2 < one.end() && grow(texts_[at], one.length + 3)) {
                run(kDecode, 0, kLayers, {}, {{at, one.length, {one.at(one.length)}, {1}, &one.pages, 0, one.sample}});
                refused_run({{at, one.length + 2, {1}, {}, &one.pages, 0, one.sample}}); return; }
        }
        refused_order(wrong[rng_.below(wrong.size())]);
    }
    void refused_run(const std::vector<Piece> &pieces) {
        try { run(kDecode, 0, kLayers, {}, pieces); } catch (const Failure &) { ++refused; return; }
        throw Failure{"a pass that no mover may take was run"};
    }
    void refused_order(const List &order) {
        send_held();
        for (Mover &rank : ring_.ranks) {
            bool taken = true;
            try { for (const List &one : in_a_row(order)) rank.obey(one); } catch (const Refused &) { taken = false; }
            fail_unless(!taken, text("order %u with %u words was taken", order[0], order[1]));
        }
        ++refused;
    }
};
u64 Small::tokens = 0, Small::drafts = 0, Small::firsts = 0, Small::right = 0, Small::forks = 0,
    Small::kept = 0, Small::full = 0, Small::refused = 0, Small::rows = 0, Small::longest = 0;

}  // namespace

int main(int count, char **words) {
    if (count < 3) { fprintf(stderr, "%s SCHEDULES SEED\n", words[0]); return 2; }
    const u32 schedules = atoi(words[1]);
    const u64 seed = strtoull(words[2], nullptr, 10);
    u32 failed = 0;
    for (u64 at = seed; at < seed + schedules && failed < 10; ++at) {
        try { Small(at).play(); } catch (const Failure &failure) {
            printf("schedule %" PRIu64 ": %s\n", at, failure.why.c_str()); ++failed; }
    }
    printf("%u schedules, %" PRIu64 " tokens, %" PRIu64 " of them drafts; %" PRIu64 " times branches, %" PRIu64 " "
        "checkpoints, %" PRIu64 " times no memory, %" PRIu64 " wrong orders refused\n",
           schedules, Small::tokens, Small::drafts, Small::forks, Small::kept, Small::full, Small::refused);
    printf("%" PRIu64 " times orders went out in a row, and up to %" PRIu64 " together\n", Small::rows, Small::longest);
    // The drafter knows three of four tokens, and makes a mistake on purpose in the others.
    const double known = (double)Small::right / std::max<u64>(1, Small::firsts);
    printf("%.1f%% of %" PRIu64 " first drafts were right\n", 100 * known, Small::firsts);
    if (Small::firsts > 1000 && (known < 0.7 || known > 0.8)) ++failed;
    printf("%s\n", failed ? "failed" : "all is as it should be");
    return failed != 0;
}
