// A stand-in for the mover of one rank, with the toy model of `model.hpp`.
//
// It gets the words of the engine's orders and nothing else, and answers in the real format. It keeps what a real mover
// keeps: the pages of the slabs that have memory, the page tables of each slot from its last pass, and beside the pages
// what a slot needs to go on. That is the rows of its windows, the first halves of entries for two tokens, the state
// after its last row, its last 32 tokens, the drafts that nobody has decided on, a chunk that stopped between two
// layers, and copies of all this under numbers. It also keeps pictures, and where the prompts of the slots have them.
//
// It is strict. What `mover/README.md` forbids is refused, and so is what a real mover couldn't notice: an entry that
// nobody wrote, that belongs to another text, or that another part writes in the same pass. For this each entry knows
// after which text it comes. A row that needs a window which isn't there is refused too.
//
// A mover can't finish a token alone, since each rank has a share of it. `obey` takes an order and returns what has to
// be added up over all ranks. `hear` takes the sums, and may want more. When nothing is left to add, `answer` has the
// answer.

#pragma once

#include "forms.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>

namespace play {

constexpr u32 kSlots = 64, kTable = 16384, kDecodes = 192, kUnsure = 16, kAgain = 8, kRemembered = 32, kBranches = 4, kBranch = 3;
constexpr u32 kDrafted = 8;  // what the drafter makes at most, and a branch starts after fewer

enum Kind : u32 {
    kLoad = 1, kMap, kUnmap, kWarm, kRun, kDraft, kCut, kBranchOff, kJoin, kKeep, kRestore, kForget, kReset, kReplay,
    kChoose, kAhead, kStop, kExperts = 32, kLook = 40, kPlace, kDrop, kRedraw = 50, kWeigh, kFollow = 56, kRow,
};
enum Heard : u32 { kDone = 1, kFull, kTokens, kDrafts, kFailed, kExpertsOf = 32, kWeighed = 51 };
enum Pass : u32 { kPrompt, kPromptEnd, kDecode };

inline std::string text(const char *format, ...) {
    char line[400];
    va_list all;
    va_start(all, format);
    vsnprintf(line, sizeof line, format, all);
    va_end(all);
    return line;
}

// Why an order can't be obeyed.
struct Refused { std::string why; };

inline void need(bool so, const std::string &why) { if (!so) throw Refused{why}; }
#define PLAY_NEED(so, ...) do { if (!(so)) throw ::play::Refused{::play::text(__VA_ARGS__)}; } while (0)

// ---- Words

struct Words {
    const List &all;
    size_t at = 0;
    explicit Words(const List &words) : all(words) {}
    u32 one() { PLAY_NEED(at < all.size(), "an order ends too soon"); return all[at++]; }
    List list() {
        const u32 count = one();
        PLAY_NEED(count <= all.size() - at, "an order ends in a list");
        List found(all.begin() + at, all.begin() + at + count);
        at += count;
        return found;
    }
    // How many items a list has whose items have so many words each.
    u32 count(u32 words) {
        const u32 count = one();
        PLAY_NEED((u64)count * words <= all.size() - at, "an order ends in a list");
        return count;
    }
    Sample sample() { Sample found; for (u32 &word : found) word = one(); return found; }
    std::string letters() {
        const u32 count = one(), words = count / 4 + (count % 4 != 0);
        PLAY_NEED(words <= all.size() - at, "an order ends in a text");
        std::string found((const char *)&all[at], count);
        at += words;
        return found;
    }
    void end() const { PLAY_NEED(at == all.size(), "an order has %zu words too many", all.size() - at); }
};

inline void put(List &to, const List &list) {
    to.push_back(list.size());
    to.insert(to.end(), list.begin(), list.end());
}
inline List message(u32 kind, const List &words) {
    List all{kind, (u32)words.size()};
    all.insert(all.end(), words.begin(), words.end());
    return all;
}
// The orders that go out as one message: the only one, or those of a row, whose last one gives the answer. All others are such that
// only ever get `Done`.
inline std::vector<List> in_a_row(const List &order) {
    if (order.empty() || order[0] != kRow) return {order};
    PLAY_NEED(order.size() >= 2 && order[1] == order.size() - 2, "a row whose length isn't right");
    Words from(order);
    from.at = 2;
    const u32 count = from.count(2);
    PLAY_NEED(count > 1, "a row of %u orders", count);
    std::vector<List> all;
    for (u32 at = 0; at < count; ++at) {
        const u32 kind = from.one();
        const bool quiet = (kCut <= kind && kind <= kReplay) || kind == kAhead || kind == kPlace || kind == kDrop;
        const bool last = kind == kRun || kind == kDraft || kind == kChoose || kind == kExperts || kind == kFollow
            || kind == kRedraw || kind == kWeigh;
        PLAY_NEED(quiet || (last && at + 1 == count), "order %u is at place %u of %u in a row", kind, at, count);
        all.push_back(message(kind, from.list()));
    }
    from.end();
    return all;
}
inline float as_float(u32 word) { float one; memcpy(&one, &word, 4); return one; }
inline u32 as_word(float one) { u32 word; memcpy(&word, &one, 4); return word; }

// ---- What is broken on purpose

// One thing of a kind goes wrong, the one with number `which`. The others are only counted.
struct Breaker {
    std::string kind;
    u64 which = ~0ull, seen = 0;
    bool done = false;
    u32 slot = kSlots, page = ~0u;  // where it went wrong, if that is one slot or page
    u32 who = 0;                    // whose token it was, or the first that ran there from then on: the low half of a seed
    u32 drafted = kSlots, place = 0;  // the slot and the place in its text, if the changed word is a draft or a row's token
    bool gone = false;              // whether that draft or row was taken back, on all ranks
    std::array<u32, 2> swapped{};   // the requests of two rows that got each other's token
    bool same = false;              // whether all that an order says otherwise is a copy of what was there already
    u32 beside = kSlots;            // the slot of a branch, if only that one has it
    std::string what;               // what is missing after a copy that didn't happen, or which word changed
    bool now(const char *what, u32 where = kSlots) {
        if (kind != what || seen++ != which) return false;
        slot = where;
        return done = true;
    }
    void runs(u32 where, u32 whose) {
        if (done && who == 0 && slot == where) who = whose;
    }
    void reads(u32 number, u32 whose) {
        if (done && who == 0 && page == number) who = whose;
    }
};

// ---- The memory of a rank

// The text up to a token is a hash. `kStart` is no text at all.
constexpr u64 kStart = 0x5bd1e995;
inline u64 text_with(u64 text, u32 token) { return mix(text, token + 1); }
// The same with a row of a picture.
inline u64 text_with(u64 text, u64 picture, u32 row) { return mix(mix(text, picture), row); }

// ---- Pictures

constexpr u32 kSide = 3072, kPictureRows = 1024, kPlaces = 128, kPlacedRows = 26214, kLong = 1024;
constexpr u64 kRowBytes = 10240, kMostHeld = 256ull << 20;

// The rows of a slot's text that have a picture.
struct Place { u32 from, end, number; };

struct Entry {
    u64 value = 0;
    u64 before = 0, after = 0;  // the text before the entry, and with it
    u32 pass = 0, by = 0;       // when it was written, and for which request: the low half of the seed
    u8 slot = 0;
    bool bad = false;           // whether it comes from numbers that aren't any
    bool usual = false;         // whether the kernels wrote it that run a whole chunk
    bool shown = false;         // whether these were the kernels for a chunk with a picture
};

struct Page {
    std::array<Entry, kPage> entries;
    void write(u32 at, const Entry &entry) { entries[at] = entry; known_ = false; }
    // What a reader needs of a whole page.
    struct Sum { u64 value; u64 before, after; u32 chained, newest; bool bad; };
    const Sum &sum() {
        if (!known_) { sum_ = sum(kPage); known_ = true; }
        return sum_;
    }
    // The same of its first entries.
    Sum sum(u32 count) const {
        Sum all{0, entries[0].before, entries[0].before, 0, 0, false};
        for (u32 at = 0; at < count; ++at) {
            const Entry &one = entries[at];
            if (one.pass == 0 || one.before != all.after) break;
            all.value += one.value * power(at);
            all.after = one.after;
            all.newest = std::max(all.newest, one.pass);
            all.bad |= one.bad;
            ++all.chained;
        }
        return all;
    }

private:
    Sum sum_{};
    bool known_ = false;
};

// Rows of a window that can be taken back.
class Rows {
public:
    struct Old { u64 row, sum; };
    Old push(u64 row) {
        u64 &oldest = rows_[at_];
        const Old old{oldest, sum_};
        sum_ = sum_ * kBase + row - oldest * power(kReach);
        oldest = row;
        at_ = (at_ + 1) % kReach;
        return old;
    }
    void pop(const Old &old) {
        at_ = (at_ + kReach - 1) % kReach;
        rows_[at_] = old.row;
        sum_ = old.sum;
    }
    u64 sum() const { return sum_; }

private:
    std::vector<u64> rows_ = std::vector<u64>(kReach, 0);
    u64 sum_ = 0;
    u32 at_ = 0;
};

// What a slot has beside its pages.
struct State {
    Rows low, high;
    std::array<u64, 3> waits{};
    std::array<u64, kSources> sums{};    // of all entries of each source, for the drafter
    u64 text = kStart, text_before = 0;  // the text up to its last row, and without that row
    u64 last = 0;                        // the state after the last row
    bool ends = false;                   // whether that is there
    bool bad = false;                    // whether a row had numbers that aren't any
};
// The same before one row.
struct Before {
    Rows::Old low{}, high{};
    std::array<u64, 3> waits{};
    std::array<u64, kSources> sums{};
    u64 text = 0, text_before = 0, last = 0;
    bool ends = false, bad = false;
};

struct Slot {
    u32 length = 0;
    State now;
    List tokens;                   // the last ones that it knows
    bool whole = true;             // whether its window is there
    bool found = true;             // whether it knows its text, or has to find it in its pages
    bool unsure = false;           // whether nobody has said which rows of the last pass stay
    bool unheard = false;          // whether the drafter waits to hear of its rows in the last pass
    u32 from = 0, rows = 0;        // the rows of its last pass
    std::vector<Before> back;      // what was before each of them, if there were few
    u32 again = 0;                 // rows before this one run again, and write nothing
    std::array<List, kSources> tables;
    // A chunk that stopped.
    u32 layer = 0, stopped = 0;
    List chunk;
    std::vector<u64> hidden;
    std::vector<u64> texts;
    bool as_shown = false;
    std::vector<Place> places;     // the pictures that haven't run as a whole
    void learn(const List &more) {
        tokens.insert(tokens.end(), more.begin(), more.end());
        if (tokens.size() > kRemembered) tokens.erase(tokens.begin(), tokens.end() - kRemembered);
    }
    // It starts over. Its tables stay.
    void clear() {
        const std::array<List, kSources> old = std::move(tables);
        *this = Slot();
        tables = old;
    }
};

struct Kept {
    u32 length = 0;
    State state;
    List tokens;
    bool whole = true;
};

// ---- A pass

struct Part {
    u32 slot = 0, from = 0, prompt = 0;
    Sample sample{};
    List tokens, drafts;
    std::array<List, kSources> tables;
    u32 rows() const { return tokens.size() + drafts.size(); }
};
struct Work {
    bool as_many = false, as_shown = false;
    u32 kind = 0, from = 0, to = 0;
    std::vector<std::pair<u32, u32>> copies;
    u32 wrong = ~0u;                // a copy that was changed on purpose, and what it was
    std::pair<u32, u32> meant;
    std::vector<Part> parts;
    u32 rows() const { u32 all = 0; for (const Part &part : parts) all += part.rows(); return all; }
};
// What rank 0 tells about a part, for whoever knows what it should be. A real mover has none of this.
struct Seen {
    const Work &work;
    const Part &part;
    u64 text, before;               // the text up to its last row, and up to its drafts
    bool starts;                    // whether it is the slot's first pass since it started over or got a checkpoint
    const std::vector<u32> &others; // the requests that wrote what it reads or runs again, but only if it starts
    u32 spoiled;                    // one of these whose rows had no numbers, or 0
    u32 unusual;                    // one of these whose entries come from other kernels than a whole chunk's, or 0
    u32 unlike;                     // one of these whose entries come from a chunk with a picture and shouldn't, or the
                                    // other way round, or 0
    bool as_shown;                  // whether it ran the kernels for a chunk with a picture
    bool struck;                    // whether one of its own rows had none now, and not only what it read
    bool beside;                    // whether it is a branch
};

class Mover {
public:
    explicit Mover(Breaker *breaker = nullptr) : breaker_(breaker) {}

    // How often a row has numbers that aren't any, once in so many parts.
    u32 bad_once = 0;
    u64 chance = 0;
    // How many of 100 drafts are the token that the model chooses, how many are missing, and how the drafter says how
    // sure it is: 0 for higher if it is right, 1 for anything, 2 for lower, and 3 for numbers that make no sense.
    u32 right = 75, missing = 0, manner = 0;
    std::function<void(const Seen &)> watch;
    // Whether a part runs the kernels that a whole chunk does.
    std::function<bool(const Work &, const Part &)> is_usual;
    // Whether a row of a request's prompt is in a chunk with a picture when nothing is reused.
    std::function<bool(u32, u32)> is_shown;
    // For each token that is asked for: the low half of its sample's seed, after how many tokens it comes, what all
    // ranks say about it, whether the row had no numbers, and the slot of the branch that it is for, or `kSlots`.
    std::function<void(u32, u32, u64, bool, u32)> told;
    // For the rows that draw again or are weighed, and as the first two of these: which tokens may come, or nothing if all
    // may, and which ones the filter lets come, or nothing if there is none.
    std::function<void(u32, u32, const u32 *, const Filter *)> limited;
    // How many slabs have memory, and whether this one has.
    u32 slabs() const { return mapped_; }
    // The pages that a slot had in its last pass.
    List pages_of(u32 slot) const {
        List all;
        for (const List &table : slots_[slot].tables) all.insert(all.end(), table.begin(), table.end());
        return all;
    }
    // Whether it has a picture with these patches.
    bool holds(u64 hash) const {
        return std::any_of(pictures_.begin(), pictures_.end(), [&](const auto &it) { return it.second.hash == hash; });
    }
    // The rows of all pictures, how many pictures there are, and how many of these are in no text now.
    u64 rows_shown() const { u64 all = 0; for (const auto &[number, one] : pictures_) all += one.rows; return all; }
    u32 pictures() const { return pictures_.size(); }
    // Those in `claimed` aren't idle either, and those with patches in `counted`.
    u32 idle_pictures(const std::set<u32> &claimed, const std::set<u64> &counted) const {
        u32 all = 0;
        for (const auto &[number, one] : pictures_) {
            all += !placed(number) && !claimed.count(number) && !counted.count(one.hash);
        }
        return all;
    }
    bool has(u32 slab) const { return (u64)slab * slab_ < count_ && pages_[slab * slab_] != nullptr; }
    // The slots whose checkpoints there are, if they go by the slot's number, and the first page of a slot.
    List kept() const { List all; for (const auto &[name, one] : kept_) all.push_back(name); return all; }
    u32 first_page(u32 slot) const { return slots_[slot].tables[3].empty() ? ~0u : slots_[slot].tables[3][0]; }
    // Counts for whoever wants to know what happened.
    u64 passes = 0, runs = 0, copies = 0, stops = 0, replays = 0, restores = 0, keeps = 0, cuts = 0, forks = 0, follows = 0;
    u64 looks = 0, places = 0, drops = 0, with_one = 0, like_one = 0, redrawn = 0, weighed = 0;

    std::vector<u64> obey(const List &order) {
        need(order.size() >= 2 && order[1] == order.size() - 2, "an order whose length isn't right");
        const List words(order.begin() + 2, order.end());
        Words from(words);
        const u32 kind = order[0];
        need(loaded_ != (kind == kLoad), "the first order loads the model, and no other does");
        need(!ended_, "an order after the last one");
        answer_ = message(kDone, {});
        rounds_ = 0;
        std::vector<u64> shares;
        // Only orders about memory and experts, and more of the same, may come between.
        limits_.clear();
        ways_.clear();
        const bool between = kind == kMap || kind == kUnmap || kind == kExperts || kind == kFollow || kind == kRedraw
            || kind == kWeigh;
        if (!between) { alone_.reset(); states_.clear(); }
        switch (kind) {
            case kLoad: load(from); break;
            case kMap: map(from); break;
            case kUnmap: unmap(from); break;
            case kWarm: break;
            case kRun: shares = run(from); break;
            case kDraft: shares = draft(from); break;
            case kFollow: shares = follow(from); break;
            case kCut: cut(from); break;
            case kBranchOff: branch_off(from); break;
            case kJoin: join(from); break;
            case kKeep: keep(from); break;
            case kRestore: restore(from); break;
            case kForget: forget(from); break;
            case kReset: reset(from); break;
            case kReplay: replay(from); break;
            case kChoose: shares = choose(from); break;
            case kAhead: ahead(from); break;
            case kStop: ended_ = true; break;
            case kExperts: experts(); break;
            case kLook: look(from); break;
            case kPlace: place(from); break;
            case kDrop: drop(from); break;
            case kRedraw: shares = again(from, false); break;
            case kWeigh: shares = again(from, true); break;
            default: throw Refused{text("order %u isn't one", kind)};
        }
        from.end();
        return shares;
    }

    std::vector<u64> hear(const std::vector<u64> &sums) {
        if (rounds_ > 0) return draft_on(sums);
        List tokens;
        for (size_t at = 0; at < sums.size(); ++at) {
            if (rank_ == 0 && told) told(asked_[at], asked_at_[at], sums[at], bad_rows_[at], beside_[at]);
            if (rank_ == 0 && limited && draws_again_) limited(asked_[at], asked_at_[at], limit(at),
                ways_.empty() ? nullptr : &ways_[at].filter);
            PLAY_NEED(!draws_again_ || !ways_.empty() || !may_say(limit(at), token_for(sums[at])),
                "row %zu draws again, and the token that it gave may stay", at);
        }
        if (!ways_.empty()) return say_ways(sums);
        for (size_t at = 0; at < sums.size(); ++at) tokens.push_back(bad_rows_[at] ? kAbsent : token_for(sums[at], limit(at)));
        if (rank_ == 0 && breaker_) say_anything(tokens, sums);
        if (rank_ == 0 && breaker_ && !tokens.empty()) { wrong_row(tokens); agree(tokens); }
        List words;
        put(words, tokens);
        answer_ = message(kTokens, words);
        return {};
    }

    const List &answer() const { return answer_; }
    bool ended() const { return ended_; }

private:
    int rank_ = 0;
    bool loaded_ = false, ended_ = false;
    u32 most_ = 0, slab_ = 1, words_ = 2, image_ = 0, few_ = kDecodes, memory_ = ~0u, mapped_ = 0, count_ = 0;
    u32 pass_ = 0, running_ = 0;  // passes until now, and the one that runs, or 0
    std::vector<std::unique_ptr<Page>> pages_;
    std::set<u32> lost_;  // the slabs that lost their memory after the last pass
    std::array<Slot, kSlots> slots_;
    std::map<u32, Kept> kept_;
    std::map<u32, Looked> pictures_;
    u32 album_ = ~0u;  // for how many rows of pictures there is memory
    struct Branch { u32 slot, depth, length; };
    struct Branched { u32 slot, base; std::vector<Branch> all; bool ran; };
    std::optional<Branched> branched_;
    // The rows of the last decode pass, for `Experts`: a slot's place in the pass, and its position.
    std::vector<u64> decoded_;
    bool ran_decode_ = false;
    Breaker *breaker_;
    std::map<u32, State> old_;  // what slots had before they started over, if that is to go wrong
    List answer_;
    std::map<u64, u32> says_;  // tokens that the model is to say, by the sums of all ranks
    u32 token_for(u64 sum, const u32 *mask = nullptr) const {
        const auto told = says_.find(sum);
        const u32 best = told == says_.end() ? token_of(sum, words_, image_) : told->second;
        return mask ? *say_one_of(sum, best, mask) : best;
    }
    // The rows of the last decode pass, which can give a token again until an order that does anything else.
    struct Old { u64 state; u32 slot, at; bool bad; };
    std::vector<Old> states_;
    // Whether rows give a token again in this order, their masks, and what those that are weighed ask for.
    struct Way { u32 slot, at, own; Filter filter; };
    bool draws_again_ = false;
    List limits_;
    std::vector<Way> ways_;
    const u32 *limit(size_t row) const { return limits_.empty() ? nullptr : &limits_[row * kMaskWords]; }
    std::vector<u64> again(Words &from, bool weighs) {
        const u32 count = from.count(weighs ? 10 : 6);
        PLAY_NEED(0 < count && count <= kAgain, "%u rows give a token again", count);
        std::vector<u64> shares;
        ask_nobody();
        draws_again_ = true;
        for (u32 at = 0; at < count; ++at) {
            const u32 row = from.one(), number = from.one(), position = from.one();
            const Sample sample = from.sample();
            Old old;
            if (row == kAbsent) {
                const Slot &one = whole_slot(number, "give a token again");
                PLAY_NEED(one.whole && one.now.ends && position + 1 == one.length,
                    "slot %u has %u tokens, and no state after token %u", number, one.length, position);
                old = {one.now.last, number, position, one.now.bad};
            } else {
                PLAY_NEED(row < states_.size(), "row %u gives a token again, and %zu can", row, states_.size());
                old = states_[row];
                PLAY_NEED(old.slot == number && old.at == position, "row %u is that of slot %u at %u, and not of slot %u at %u",
                    row, old.slot, old.at, number, position);
            }
            if (weighs) {
                Way way{number, position, from.one(), {}};
                for (u32 &word : way.filter) word = from.one();
                need(sample[2] << 1, "a row without a temperature is weighed");
                ways_.push_back(way);
            }
            shares.push_back(share_of(rank_, old.state, position, sample));
            ask(sample[0], position + 1, kAbsent, kSlots, old.bad);
        }
        limits_ = from.list();
        PLAY_NEED(limits_.size() == count * kMaskWords || (weighs && limits_.empty()), "%zu words for the masks of %u rows",
            limits_.size(), count);
        for (u32 at = 0; at < count && !limits_.empty(); ++at) {
            PLAY_NEED(std::any_of(limit(at), limit(at) + kMaskWords, [](u32 word) { return word != 0; }), "row %u may say nothing", at);
        }
        (weighs ? weighed : redrawn) += count;
        return shares;
    }
    // Only rank 0 knows what is likely.
    std::vector<u64> say_ways(const std::vector<u64> &sums) {
        List words{(u32)sums.size()};
        for (size_t at = 0; at < sums.size(); ++at) {
            Said said;
            const u32 own = token_for(sums[at]);
            PLAY_NEED(ways_[at].own == own, "row %zu gave token %u, and not %u", at, own, ways_[at].own);
            if (rank_ == 0 && bad_rows_[at]) said.words[0] = 1;
            else if (rank_ == 0) {
                said = weigh(sums[at], own, limit(at), ways_[at].filter, words_, image_);
                // It says of a token that may not come that it is the likeliest.
                const bool refused = limit(at) && !may_say(limit(at), own);
                if (breaker_ && !said.keeps && breaker_->now(refused ? "mask" : "filter")) {
                    said.words[0] |= 2;
                    said.words[3] = said.words[4] = 0;
                    breaker_->who = asked_[at];
                    // It doesn't matter if this row follows a draft that isn't kept.
                    breaker_->drafted = ways_[at].slot, breaker_->place = ways_[at].at;
                }
            }
            words.insert(words.end(), said.words.begin(), said.words.end());
        }
        answer_ = message(kWeighed, words);
        return {};
    }
    void ask_nobody() {
        bad_rows_.clear();
        asked_.clear();
        asked_at_.clear();
        drafted_.clear();
        beside_.clear();
        draws_again_ = false;
    }
    void ask(u32 who, u32 after, u32 draft, u32 slot, bool bad) {
        asked_.push_back(who);
        asked_at_.push_back(after);
        drafted_.push_back(draft);
        beside_.push_back(slot);
        bad_rows_.push_back(bad);
    }
    // The rows whose tokens are asked for: which have no numbers, and whose they are.
    std::vector<bool> bad_rows_;
    List asked_, asked_at_, drafted_;  // and the draft that comes after each, or none
    List beside_;                      // the slot of the branch that has it, or `kSlots`

    // ---- Loading, and memory

    // The name of the pack says how many tokens the model has, from how many rows on a pass can stop, and for how many
    // slabs there is memory, as in `toy 17 192 40`.
    void load(Words &from) {
        rank_ = from.one();
        most_ = from.one();
        count_ = from.one();
        slab_ = from.one();
        const u32 checks = from.one();
        const std::string pack = from.letters();
        need(rank_ < kRanks && checks <= 1, "a rank or a switch that isn't one");
        need(most_ == 8192 || most_ == 16384, "a pass has up to 8,192 or 16,384 rows");
        PLAY_NEED(slab_ > 0 && count_ > 0, "%u pages, and %u in a slab", count_, slab_);
        // How many tokens there are, how many rows a chunk may have that can't stop, how many slabs have
        // memory, how often a row has no numbers and by what that is decided, three numbers for the drafter, which
        // part of the tokens is 129264, and for how many rows of pictures there is memory.
        unsigned long long chance = this->chance;
        need(sscanf(pack.c_str(), "toy %u %u %u %u %llu %u %u %u %u %u", &words_, &few_, &memory_, &bad_once, &chance,
            &right, &missing, &manner, &image_, &album_) >= 1 && words_ > 0 && manner < 4, "no such model: " + pack);
        this->chance = chance;
        // More lines have a sum and the token that it means, for texts that the model is to say.
        std::istringstream more(pack.substr(std::min(pack.size(), pack.find('\n'))));
        for (u64 sum; more >> sum;) more >> says_[sum];
        pages_.resize(count_);
        loaded_ = true;
    }

    List some_slabs(Words &from, bool have) {
        const List slabs = from.list();
        need(!slabs.empty(), "no slabs");
        for (size_t at = 0; at < slabs.size(); ++at) {
            PLAY_NEED(slabs[at] < (count_ + slab_ - 1) / slab_ && (at == 0 || slabs[at - 1] < slabs[at]),
                "slab %u isn't in order",
                slabs[at]);
            PLAY_NEED((pages_[slabs[at] * slab_] != nullptr) == have, "slab %u has %s memory", slabs[at], have ? "no"
                : "its");
        }
        return slabs;
    }
    // The last slab may have fewer pages.
    u32 end_of(u32 slab) const { return std::min<u64>(count_, ((u64)slab + 1) * slab_); }
    void map(Words &from) {
        const List slabs = some_slabs(from, false);
        if (slabs.size() > memory_ - mapped_) { answer_ = message(kFull, {}); return; }
        mapped_ += slabs.size();
        for (u32 slab : slabs) {
            for (u32 at = slab * slab_; at < end_of(slab); ++at) pages_[at] = std::make_unique<Page>();
        }
    }
    void unmap(Words &from) {
        for (u32 slab : some_slabs(from, true)) {
            --mapped_;
            for (u32 at = slab * slab_; at < end_of(slab); ++at) pages_[at] = nullptr;
            lost_.insert(slab);
        }
    }
    Page &page(u32 number, const char *what) {
        PLAY_NEED(number < count_, "%s page %u, and there are %u", what, number, count_);
        PLAY_NEED(pages_[number] != nullptr, "%s page %u, which has no memory", what, number);
        return *pages_[number];
    }

    // ---- Slots

    Slot &slot(u32 number) { PLAY_NEED(number < kSlots, "there is no slot %u", number); return slots_[number]; }
    const Branch *branch(u32 number) const {
        if (branched_) for (const Branch &one : branched_->all) if (one.slot == number) return &one;
        return nullptr;
    }
    // A slot with nothing left open.
    Slot &whole_slot(u32 number, const char *what) {
        Slot &one = slot(number);
        PLAY_NEED(!one.unsure, "%s slot %u, and nobody has said which of its drafts stay", what, number);
        PLAY_NEED(!branch(number) && !(branched_ && branched_->slot == number),
            "%s slot %u, which has branches or is one", what, number);
        PLAY_NEED(one.layer == 0, "%s slot %u, whose chunk has stopped before layer %u", what, number, one.layer);
        return one;
    }
    static void once(u64 &seen, u32 number) {
        PLAY_NEED(number < kSlots && !(seen >> number & 1), "slot %u twice, or it isn't one", number);
        seen |= 1ull << number;
    }

    void reset(Words &from) {
        const List all = from.list();
        need(!all.empty(), "no slots");
        u64 seen = 0;
        for (u32 number : all) {
            once(seen, number);
            Slot &one = slot(number);
            PLAY_NEED(!branch(number) && !(branched_ && branched_->slot == number),
                "slot %u starts over, and has branches or is one", number);
            PLAY_NEED(!one.unsure, "slot %u starts over, and nobody has said which of its drafts stay", number);
            if (breaker_ && breaker_->kind == "reset" && one.now.low.sum() != 0) old_[number] = one.now;
            if (breaker_) breaker_->runs(number, ~0u);  // nobody ran there
            one.clear();
        }
    }

    void replay(Words &from) {
        const u32 number = from.one(), first = from.one(), kept = from.one();
        Slot &one = whole_slot(number, "run again in");
        PLAY_NEED(one.length == 0, "slot %u has %u tokens, and gets those of another one", number, one.length);
        PLAY_NEED(0 < first && first < kept && kept < kLongest && first % 128 == 0 && kept % 128 == 0,
                  "slot %u runs again from %u on, and has the entries up to %u", number, first, kept);
        one.now = State();
        one.length = first;
        one.again = kept;
        one.found = false;
        ++replays;
    }

    void keep(Words &from) {
        const u32 number = from.one(), length = from.one(), name = from.one();
        const Slot &one = whole_slot(number, "keep");
        PLAY_NEED(length > 0 && length == one.length, "slot %u has %u tokens, and is kept with %u", number, one.length,
            length);
        PLAY_NEED(one.whole && one.found, "slot %u is kept, and its window isn't there", number);
        PLAY_NEED(!kept_.count(name), "there is a checkpoint %u already", name);
        kept_[name] = {length, one.now, one.tokens, one.whole};
        ++keeps;
    }

    void restore(Words &from) {
        const u32 number = from.one(), length = from.one(), name = from.one();
        Slot &one = whole_slot(number, "restore");
        const auto found = kept_.find(name);
        PLAY_NEED(found != kept_.end(), "there is no checkpoint %u", name);
        PLAY_NEED(length > 0 && found->second.length == length, "checkpoint %u is after %u tokens, and not after %u",
            name, found->second.length, length);
        const Kept *kept = &found->second;
        // A window that is wrong is gone with this, before anything ran on it.
        if (breaker_ && breaker_->kind == "cut") breaker_->runs(number, ~0u);
        // Another one's rows, if there is another one.
        for (const auto &[other, all] : kept_) {
            if (breaker_ && all.state.text != found->second.state.text && breaker_->now("checkpoint", number)) {
                kept = &all;
                break; }
        }
        one.clear();
        one.length = length;
        one.now = kept->state;
        one.now.text = found->second.state.text;
        one.now.text_before = found->second.state.text_before;
        one.tokens = found->second.tokens;
        ++restores;
    }

    void forget(Words &from) {
        const List all = from.list();
        need(!all.empty(), "no checkpoints");
        for (u32 name : all) PLAY_NEED(kept_.erase(name), "there is no checkpoint %u", name);
    }

    // ---- Pictures

    bool placed(u32 number) const {
        for (const Slot &one : slots_) for (const Place &place : one.places) if (place.number == number) return true;
        return false;
    }
    void look(Words &from) {
        const u32 number = from.one(), high = from.one(), wide = from.one();
        const List patches = from.list();
        PLAY_NEED(!pictures_.count(number), "there is a picture %u already", number);
        PLAY_NEED(1 <= high && high <= kSide && 1 <= wide && wide <= kSide && picture_rows(high, wide) <= kPictureRows,
            "a picture of %u by %u patches", high, wide);
        PLAY_NEED(patches.size() == (u64)high * wide * kPatch, "%zu words for %u by %u patches", patches.size(), high, wide);
        for (u32 word : patches) PLAY_NEED((word & 0x7f800000) != 0x7f800000, "%08x in a picture is no number", word);
        const u32 rows = picture_rows(high, wide);
        if (rows_shown() + rows > album_) { answer_ = message(kFull, {}); return; }
        pictures_[number] = {rows, picture_hash(high, wide, patches)};
        ++looks;
    }
    void place(Words &from) {
        const u32 number = from.one(), first = from.one(), picture = from.one();
        Slot &one = whole_slot(number, "place a picture in");
        const auto found = pictures_.find(picture);
        PLAY_NEED(found != pictures_.end(), "there is no picture %u", picture);
        const u32 end = first + found->second.rows;
        PLAY_NEED(first < kLongest && end <= kLongest && end > one.length, "slot %u gets a picture at %u to %u, and has "
            "%u tokens", number, first, end, one.length);
        u32 rows = end - first;
        for (const Place &other : one.places) {
            PLAY_NEED(other.end <= first, "slot %u gets a picture at %u, and has one up to %u", number, first, other.end);
            rows += other.end - other.from;
        }
        PLAY_NEED(one.places.size() < kPlaces && rows <= kPlacedRows, "slot %u gets too many pictures", number);
        // Another picture with as many rows, if there is one.
        for (const auto &[other, all] : pictures_) {
            if (breaker_ && all.rows == end - first && all.hash != found->second.hash && breaker_->now("picture", number)) {
                one.places.push_back({first, end, other});
                ++places;
                return;
            }
        }
        one.places.push_back({first, end, picture});
        ++places;
    }
    void drop(Words &from) {
        const List all = from.list();
        need(!all.empty(), "no pictures");
        for (u32 number : all) {
            PLAY_NEED(!placed(number), "picture %u goes, and some slot has it", number);
            PLAY_NEED(pictures_.erase(number), "there is no picture %u", number);
        }
        ++drops;
    }
    // The place that has this row.
    static const Place *place_at(const Slot &one, u32 at) {
        for (const Place &place : one.places) if (place.from <= at && at < place.end) return &place;
        return nullptr;
    }
    static bool shows(const Slot &one, const Part &part) {
        for (const Place &place : one.places) if (place.from < part.from + part.rows() && part.from < place.end) return true;
        return false;
    }

    // `Known::learn`.
    void ahead(Words &from) {
        const u32 number = from.one(), first = from.one();
        const List tokens = from.list();
        Slot &one = slot(number);
        PLAY_NEED(first <= kLongest && tokens.size() <= kLongest - first && !tokens.empty(),
            "tokens of slot %u from %u on, %zu of them", number, first, tokens.size());
        for (u32 token : tokens) PLAY_NEED(token < kVocabulary, "%u isn't a token", token);
        const u32 ran = std::min<size_t>(one.length > first ? one.length - first : 0, tokens.size());
        if (first + ran != one.length) return;
        const u32 both = std::min<size_t>(ran, one.tokens.size());
        PLAY_NEED(std::equal(tokens.begin() + ran - both, tokens.begin() + ran, one.tokens.end() - both),
            "slot %u has other tokens before %u", number, one.length);
        if (ran > both) {
            one.tokens.clear();
            one.learn(List(tokens.begin(), tokens.begin() + ran));
        }
    }

    // ---- Drafts that don't stay

    static void take_back(State &now, const Before &old) {
        now.low.pop(old.low);
        now.high.pop(old.high);
        now.waits = old.waits;
        now.sums = old.sums;
        now.text = old.text;
        now.text_before = old.text_before;
        now.last = old.last;
        now.ends = old.ends;
        now.bad = old.bad;
    }
    // `Slots::go_back`.
    void go_back(Slot &one, u32 number, u32 length) {
        PLAY_NEED(length <= one.length, "slot %u goes back to %u, and has %u tokens", number, length, one.length);
        const u32 lost = one.length - length;
        if (breaker_ && breaker_->drafted == number) {
            breaker_->gone = length <= breaker_->place;
            breaker_->drafted = kSlots;
        }
        if (lost > 0) {
            if (one.unsure && one.from <= length) {
                const Rows low = one.now.low;
                for (u32 at = one.length; at > length; --at) take_back(one.now, one.back[at - 1 - one.from]);
                if (breaker_ && breaker_->now("cut", number)) one.now.low = low;
            } else {
                one.whole = false;
            }
            one.tokens.resize(one.tokens.size() - std::min<size_t>(lost, one.tokens.size()));
        }
        one.length = length;
        one.unsure = false;
    }
    void cut(Words &from) {
        const u32 count = from.count(3);
        need(count > 0, "nothing to cut");
        u64 seen = 0;
        for (u32 at = 0; at < count; ++at) {
            const u32 number = from.one(), length = from.one(), rows = from.one();
            once(seen, number);
            Slot &one = slot(number);
            PLAY_NEED(!branch(number) && !(branched_ && branched_->slot == number),
                "slot %u is cut, and has branches or is one", number);
            one.places.clear();
            if (one.layer != 0) {
                one.layer = 0;
                one.chunk.clear();
                one.whole = false;
            }
            PLAY_NEED(rows <= one.rows, "%u rows of slot %u stay, and its last pass had %u", rows, number, one.rows);
            PLAY_NEED(rows == 0 || one.from + rows == length, "slot %u goes back to %u, and %u rows stay from %u on",
                number, length, rows, one.from);
            PLAY_NEED(one.unsure || rows == 0 || rows == one.rows,
                "%u rows of slot %u stay, and it had %u and no drafts", rows, number, one.rows);
            go_back(one, number, length);
            one.rows = 0;
            one.unheard = false;
            ++cuts;
        }
    }

    // ---- Branches

    void branch_off(Words &from) {
        const u32 number = from.one(), base = from.one(), count = from.count(3);
        need(!branched_, "a slot gets branches, and there are some already");
        const Slot &one = whole_slot(number, "branch off");
        PLAY_NEED(base == one.length && one.whole, "slot %u gets branches at %u, and has %u tokens", number, base,
            one.length);
        PLAY_NEED(1 <= count && count <= kBranches, "slot %u gets %u branches", number, count);
        PLAY_NEED(one.places.empty(), "slot %u gets branches, and a picture of it hasn't run", number);
        Branched all{number, base, {}, false};
        u64 seen = 1ull << number;
        for (u32 at = 0; at < count; ++at) {
            const Branch next{from.one(), from.one(), from.one()};
            once(seen, next.slot);
            PLAY_NEED(next.depth < kDrafted && 1 <= next.length && next.length <= (at == 0 ? kBranch : 1)
                && base < kLongest - kDrafted - kBranch,
                      "a branch of slot %u at %u after %u drafts, with %u tokens", number, base, next.depth,
                          next.length);
            PLAY_NEED(whole_slot(next.slot, "make a branch of").places.empty(), "slot %u becomes a branch, and has a "
                "picture", next.slot);
            all.all.push_back(next);
        }
        for (const Branch &next : all.all) {
            // A window that is wrong is gone with this, before anything ran on it.
            if (breaker_ && breaker_->kind == "cut") breaker_->runs(next.slot, ~0u);
            slots_[next.slot].clear();
            slots_[next.slot].length = base + next.depth + 1;
        }
        branched_ = all;
        ++forks;
    }

    void join(Words &from) {
        const u32 number = from.one(), winner = from.one(), kept = from.one();
        PLAY_NEED(branched_ && branched_->slot == number, "slot %u has no branches", number);
        const Branched all = *branched_;
        Slot &one = slot(number);
        if (breaker_ && breaker_->beside != kSlots) {
            breaker_->gone = winner != breaker_->beside;
            breaker_->beside = kSlots;
        }
        if (winner != kAbsent) {
            const Branch *own = branch(winner);
            PLAY_NEED(own && all.ran, "slot %u is no branch of slot %u, or didn't run", winner, number);
            Slot &other = slots_[winner];
            const u32 first = all.base + own->depth + 1;
            PLAY_NEED(1 <= kept && kept <= own->length && other.from == first && kept <= other.rows,
                "%u tokens of slot %u stay from %u on", kept, winner, first);
            PLAY_NEED(one.from == all.base && own->depth + 1 <= one.rows, "slot %u has no row before %u", number,
                first);
            for (u32 at = other.rows; at > kept; --at) take_back(other.now, other.back[at - 1]);
            // The slot's drafts from there on are gone.
            if (breaker_ && breaker_->drafted == number) {
                breaker_->gone = first <= breaker_->place;
                breaker_->drafted = kSlots;
            }
            const u32 end = first + kept;
            for (int source = 0; source < kSources; ++source) {
                for (u32 at = entries_of(source, first); at < entries_of(source, end); ++at) {
                    PLAY_NEED(at / kPage < one.tables[source].size(), "slot %u has no page for entry %u of a branch",
                        number, at);
                    const Entry &entry = page(other.tables[source][at / kPage], "read").entries[at % kPage];
                    Page &to = page(one.tables[source][at / kPage], "write");
                    if (breaker_ && breaker_->now("join", number)) continue;
                    to.write(at % kPage, entry);
                }
            }
            one.now = other.now;
            one.length = end;
            one.tokens = other.tokens;
            one.tokens.resize(one.tokens.size() - std::min<size_t>(other.rows - kept, one.tokens.size()));
            one.unsure = false;
            one.unheard = false;
            one.rows = 0;
        } else {
            need(kept == 0, "tokens of no branch stay");
        }
        for (const Branch &next : all.all) slots_[next.slot].clear();
        branched_.reset();
    }

    // ---- Passes

    Work read_work(Words &from) {
        Work work;
        const u32 as_many = from.one(), asked = from.count(4);
        need(as_many <= 3, "a switch that isn't one");
        work.as_many = as_many & 1;
        work.as_shown = as_many & 2;
        std::vector<std::pair<u32, Sample>> wants;
        for (u32 at = 0; at < asked; ++at) {
            const u32 prompt = from.one();
            wants.push_back({prompt, from.sample()});
            const float heat = as_float(wants.back().second[2]);
            need(heat >= 0 && heat < 1e30, "a sample that isn't one");
            PLAY_NEED(prompt <= kLongest, "a prompt of %u tokens", prompt);
        }
        List words = from.list();
        // A bit changes on the way from rank 0 to another one.
        size_t changed = ~size_t{0};
        u32 was = 0;
        if (rank_ != 0 && breaker_ && breaker_->now("word", words.at(4) == 1 ? words.at(5 + 2 * words[3]) : kSlots)) {
            const u64 which = mix(breaker_->which, 8);
            changed = which % words.size();
            was = words[changed];
            words[changed] ^= 1u << (which >> 32) % 32;
            breaker_->what = text("word %zu of %zu is %u and was %u, in a pass of %u parts with %u copies", changed, words.size(),
                words[changed], was, words[4], words[3]);
        }
        Words in(words);
        work.kind = in.one();
        work.from = in.one();
        work.to = in.one();
        const u32 copies = in.one(), parts = in.one();
        PLAY_NEED(copies <= words.size() && parts <= kSlots, "%u copies and %u parts", copies, parts);
        for (u32 at = 0; at < copies; ++at) { const u32 of = in.one(); work.copies.push_back({of, in.one()}); }
        if (changed >= 5 && changed < in.at) {
            work.wrong = (changed - 5) / 2;
            work.meant = work.copies[work.wrong];
            (changed % 2 ? work.meant.first : work.meant.second) = was;
        }
        for (u32 at = 0; at < parts; ++at) {
            Part part;
            part.slot = in.one();
            part.from = in.one();
            part.tokens = in.list();
            part.drafts = in.list();
            if (!branch(part.slot) && changed < in.at && changed >= in.at - part.drafts.size()) {
                breaker_->drafted = part.slot;
                breaker_->place = part.from + part.tokens.size() + (changed - (in.at - part.drafts.size()));
            }
            const size_t began = in.at;
            const Slot &old = slot(part.slot);
            for (int source = 0; source < kSources; ++source) {
                const u32 same = in.one();
                const List more = in.list();
                const List &before = old.tables[source];
                PLAY_NEED(same <= before.size() && (more.empty() || same == before.size() || more[0] != before[same]),
                          "slot %u keeps %u pages of a table of %zu", part.slot, same, before.size());
                part.tables[source].assign(before.begin(), before.begin() + same);
                part.tables[source].insert(part.tables[source].end(), more.begin(), more.end());
                need(part.tables[source].size() <= kTable, "a table that is too long");
            }
            if (branch(part.slot) && changed >= began - part.rows() - 1 && changed < in.at) breaker_->beside = part.slot;
            work.parts.push_back(part);
        }
        in.end();
        PLAY_NEED(asked == parts, "%u samples for %u parts", asked, parts);
        for (u32 at = 0; at < parts; ++at) { work.parts[at].prompt = wants[at].first;
            work.parts[at].sample = wants[at].second; }
        return work;
    }

    // The next pass writes over what the drafter would get of the last one, and a draft reads it.
    void all_heard() {
        for (u32 number = 0; number < kSlots; ++number) PLAY_NEED(!slots_[number].unheard,
            "the drafter never got the last rows of slot %u", number);
    }

    void check(const Work &work) {
        all_heard();
        PLAY_NEED(work.kind <= kDecode, "a pass of kind %u", work.kind);
        PLAY_NEED(work.from < work.to && work.to <= kLayers, "a pass from layer %u to %u", work.from, work.to);
        PLAY_NEED(!work.parts.empty() && work.rows() <= most_, "a pass of %zu parts with %u rows", work.parts.size(),
            work.rows());
        const bool whole = work.from == 0 && work.to == kLayers, decodes = work.kind == kDecode;
        PLAY_NEED(!decodes || (whole && work.rows() <= kDecodes), "a decode pass of %u rows from layer %u to %u",
            work.rows(), work.from, work.to);
        PLAY_NEED(whole || work.parts.size() == 1, "%zu parts run only some layers", work.parts.size());
        need(!decodes || !work.as_shown, "a decode pass runs as if it had a picture");
        // What the kernels for few rows do can't stop.
        PLAY_NEED(whole || work.rows() > few_, "a chunk of %u rows stops", work.rows());
        need(work.to != 14 && (work.to == kLayers || work.to <= 20), "a chunk stops where no layer can go on");
        u64 seen = 0;
        for (const Part &part : work.parts) {
            once(seen, part.slot);
            const Slot &one = slots_[part.slot];
            PLAY_NEED(!part.tokens.empty(), "slot %u has nothing to run", part.slot);
            PLAY_NEED(part.from + part.rows() <= kLongest, "slot %u gets too long", part.slot);
            PLAY_NEED(part.from == one.length, "slot %u has %u tokens, and goes on at %u", part.slot, one.length,
                part.from);
            PLAY_NEED(!one.unsure, "slot %u runs, and nobody has said which of its drafts stay", part.slot);
            PLAY_NEED(one.whole, "slot %u goes on at %u, and its window isn't there", part.slot, part.from);
            PLAY_NEED(decodes || part.drafts.empty(), "drafts in a prompt");
            PLAY_NEED(decodes == (part.prompt == 0), "slot %u has a prompt of %u tokens in a pass of kind %u",
                part.slot, part.prompt, work.kind);
            PLAY_NEED(decodes || part.from + part.rows() <= part.prompt,
                "slot %u runs up to %u, and its prompt has %u tokens", part.slot, part.from + part.rows(), part.prompt);
            PLAY_NEED(work.kind != kPromptEnd || part.from + part.rows() == part.prompt || part.prompt == 0,
                "slot %u ends its prompt at %u of %u", part.slot, part.from + part.rows(), part.prompt);
            PLAY_NEED(!decodes || part.rows() <= kUnsure, "slot %u has %u rows in a decode pass", part.slot,
                part.rows());
            for (u32 token : part.tokens) PLAY_NEED(token < kVocabulary, "%u isn't a token", token);
            for (u32 token : part.drafts) PLAY_NEED(token < kVocabulary, "%u isn't a token", token);
            for (const List &table : part.tables) for (u32 number : table) page(number, "a table has");
            const bool shows = Mover::shows(one, part);
            PLAY_NEED(!decodes || one.places.empty(), "slot %u writes, and a picture of it hasn't run", part.slot);
            PLAY_NEED(!shows || (work.parts.size() == 1 && !work.as_shown),
                "slot %u shows a picture, beside others or as if it didn't", part.slot);
            for (u32 at = 0; shows && at < part.tokens.size(); ++at) PLAY_NEED(!place_at(one, part.from + at)
                || part.tokens[at] == kImage, "slot %u has a picture at %u, and token %u", part.slot, part.from + at,
                part.tokens[at]);
            if (work.from == 0) {
                PLAY_NEED(one.layer == 0, "slot %u starts a chunk, and its last one stopped before layer %u",
                    part.slot, one.layer);
                if (!(branched_ && branch(part.slot))) knows(one, part);
            } else {
                PLAY_NEED(one.layer == work.from && one.chunk == part.tokens,
                    "slot %u goes on before layer %u, and has stopped before %u, or with other rows", part.slot,
                    work.from, one.layer);
            }
        }
        if (branched_) {
            need(!branched_->ran, "a second pass with the same branches");
            need(decodes && (seen >> branched_->slot & 1), "a pass without the slot that has branches");
            for (const Branch &next : branched_->all) PLAY_NEED(seen >> next.slot & 1,
                "a pass without the branch in slot %u", next.slot);
        }
    }
    // A row looks up something for the three tokens before it too. An image hides those before it.
    static void knows(const Slot &one, const Part &part) {
        const u32 wanted = std::min<u32>(3, part.from), known = one.tokens.size();
        if (known >= wanted) return;
        for (u32 token : one.tokens) if (token == kImage) return;
        PLAY_NEED(part.tokens[0] == kImage, "slot %u goes on at %u, and nobody has said after which tokens", part.slot,
            part.from);
    }

    // The sum of the first entries of a source, as a slot finds them. `end` is the text that these are for.
    struct Found { u64 sum = 0; u64 end = kStart; bool bad = false; };
    Found find(const Part &part, int source, u32 count, u32 trunk, std::vector<u32> *by) {
        Found found;
        const List &table = part.tables[source];
        PLAY_NEED((count + kPage - 1) / kPage <= table.size(),
            "slot %u reads %u entries of source %d, and has %zu pages", part.slot, count, source, table.size());
        for (u32 first = 0; first < count; first += kPage) {
            const u32 wanted = std::min(kPage, count - first), number = table[first / kPage];
            Page &one = page(number, "read");
            if (breaker_) breaker_->reads(number, part.sample[0]);
            const Page::Sum &all = wanted == kPage ? one.sum() : (sum_ = one.sum(wanted));
            if (all.before != found.end || all.chained < wanted) {
                u64 before = found.end;
                u32 at = 0;
                while (at < wanted && one.entries[at].pass != 0
                    && one.entries[at].before == before) before = one.entries[at++].after;
                const Entry &wrong = one.entries[at];
                if (wrong.pass == 0) throw Refused{text("slot %u reads entry %u of source %d in page %u, and nobody "
                    "wrote it", part.slot, first + at, source, number)};
                throw Refused{text("slot %u reads entry %u of source %d in page %u, which is another text's: slot %u "
                    "wrote it %u passes ago for request %u", part.slot, first + at, source, number, wrong.slot,
                    pass_ - wrong.pass, wrong.by)};
            }
            if (all.newest == running_) {
                for (u32 at = 0; at < wanted; ++at) {
                    const Entry &entry = one.entries[at];
                    PLAY_NEED(entry.pass != pass_ || entry.slot == part.slot || entry.slot == trunk,
                        "slot %u reads entry %u of source %d, which slot %u writes in the same pass", part.slot,
                        first + at, source, entry.slot);
                }
            }
            for (u32 at = 0; by && at < wanted; ++at) {
                const Entry &entry = one.entries[at];
                if (by->empty() || by->back() != entry.by) by->push_back(entry.by);
                if (entry.bad && spoiled_ == 0) spoiled_ = entry.by;
                if (!entry.usual && unusual_ == 0) unusual_ = entry.by;
                const u32 row = halves(source) ? 2 * (first + at) + 1 : first + at;
                if (unlike_ == 0 && is_shown && entry.usual && entry.shown != is_shown(part.sample[0], row)) unlike_ = entry.by;
            }
            found.sum += all.value * power(first);
            found.end = all.after;
            found.bad |= all.bad;
        }
        return found;
    }
    Page::Sum sum_{};
    u32 spoiled_ = 0, unusual_ = 0, unlike_ = 0;

    // Whether a part needs an entry of this copy that its page doesn't have yet. The page of a branch may still have all of
    // them from the pass before.
    bool is_missed(const Work &work, const Page &old, const Page &next, u32 to) {
        bool found = false;
        missed_ = kSlots;
        for (const Part &part : work.parts) for (int source = 0; source < kSources; ++source) {
            const u32 count = entries_of(source, branch(part.slot) ? branched_->base : part.from);
            const List &table = part.tables[source];
            for (u32 at = 0; at < table.size(); ++at) {
                if (table[at] != to) continue;
                found = true;
                for (u32 entry = 0; entry < kPage && at * kPage + entry < count; ++entry) {
                    const Entry &one = old.entries[entry], &other = next.entries[entry];
                    if (one.value != other.value || one.before != other.before || one.after != other.after
                        || one.bad != other.bad || (one.pass == 0) != (other.pass == 0)) {
                        breaker_->what = text("slot %u needs entry %u of source %d", part.slot, at * kPage + entry, source)
                            + (other.pass == 0 ? ", which is empty" : one.value == other.value ? ", which has another text" : "");
                        if (branch(part.slot)) missed_ = part.slot;
                        return true;
                    }
                }
            }
        }
        if (!found) breaker_->what = "no part of the pass has it";
        return !found;
    }
    u32 missed_ = kSlots;  // the branch that needs it, if it is one

    std::vector<u64> run(Words &from) {
        const Work work = read_work(from);
        running_ = ++pass_;
        check(work);
        ++passes;
        std::set<u32> written;
        for (u32 number = 0; number < work.copies.size(); ++number) {
            const auto [of, to] = work.copies[number];
            PLAY_NEED(of != to, "a copy of page %u to itself", of);
            // The copy that was meant may have been one of entries that are there already.
            if (number == work.wrong && written.count(work.meant.first) == 0) {
                const u32 meant = work.meant.second;
                if (is_missed(work, page(work.meant.first, "copy"), page(meant, "copy to"), meant)) {
                    breaker_->page = meant;
                    breaker_->beside = missed_;
                } else {
                    breaker_->same = true;
                }
            }
            // What was in such a page is gone, even if its slab has memory again. The real mover can't see that. But a
            // copy before this one may have written it: they are made in their order.
            PLAY_NEED(lost_.count(of / slab_) == 0 || written.count(of),
                "a copy of page %u, whose slab has lost its memory since the last pass", of);
            written.insert(to);
            const Page &old = page(of, "copy");
            Page &next = page(to, "copy to");
            ++copies;
            if (breaker_) breaker_->reads(to, ~0u);  // nobody has read what was missing there
            if (breaker_ && breaker_->kind == "copy" && !breaker_->done && is_missed(work, old, next, to)
                && breaker_->now("copy")) {
                breaker_->page = to;
                breaker_->beside = missed_;
                continue;
            }
            next = old;
        }
        lost_.clear();
        for (const Part &part : work.parts) slots_[part.slot].tables = part.tables;
        if (breaker_ && breaker_->kind == "entry") change_an_entry(work);
        // The parts run in any order, but a branch needs rows of its slot.
        std::vector<u32> order(work.parts.size());
        for (u32 at = 0; at < order.size(); ++at) order[at] = at;
        for (u32 at = order.size(); at > 1; --at) std::swap(order[at - 1], order[mix(mix(pass_, rank_), at) % at]);
        if (branched_) std::stable_sort(order.begin(), order.end(),
            [&](u32 a, u32 b) { return !branch(work.parts[a].slot) && branch(work.parts[b].slot); });
        std::vector<std::vector<u64>> shares(work.parts.size());
        std::vector<std::vector<bool>> bad(work.parts.size());
        std::vector<std::vector<Old>> states(work.parts.size());
        for (u32 at : order) run_part(work, work.parts[at], shares[at], bad[at], states[at]);
        running_ = 0;
        if (branched_) branched_->ran = true;
        ran_decode_ = work.kind == kDecode && work.rows() <= 64;
        decoded_.clear();
        if (ran_decode_) {
            for (const Part &part : work.parts) for (u32 at = 0; at < part.rows();
                ++at) decoded_.push_back(mix(slots_[part.slot].now.text, part.from + at));
        }
        if (work.to != kLayers) ++stops;
        std::vector<u64> all;
        ask_nobody();
        for (u32 at = 0; at < shares.size(); ++at) {
            all.insert(all.end(), shares[at].begin(), shares[at].end());
            const u32 end = work.parts[at].from + work.parts[at].rows();
            const List &drafts = work.parts[at].drafts;
            const u32 number = work.parts[at].slot;
            for (u32 left = shares[at].size(); left > 0; --left) {
                ask(work.parts[at].sample[0], end - left + 1,
                    left - 1 <= drafts.size() && left > 1 ? drafts[drafts.size() + 1 - left] : kAbsent,
                    branch(number) ? number : kSlots, bad[at][shares[at].size() - left]);
            }
            if (work.kind == kDecode) states_.insert(states_.end(), states[at].begin(), states[at].end());
        }
        // Without tokens the answer has none.
        if (all.empty()) answer_ = message(kTokens, {0});
        return all;
    }

    void run_part(const Work &work, const Part &part, std::vector<u64> &shares, std::vector<bool> &bad_rows,
        std::vector<Old> &states) {
        Slot &one = slots_[part.slot];
        const u32 rows = part.rows(), length = part.from;
        const bool decodes = work.kind == kDecode;
        runs += 1;
        List tokens = part.tokens;
        tokens.insert(tokens.end(), part.drafts.begin(), part.drafts.end());
        const Branch *own = branch(part.slot);
        u32 trunk = part.slot;
        // Where its rows go on. A branch does so after a row of its slot in this pass.
        const Part *of = &part;
        if (own) {
            trunk = branched_->slot;
            const Slot &other = slots_[trunk];
            PLAY_NEED(own->length == rows, "a branch of %u tokens runs %u", own->length, rows);
            PLAY_NEED(own->depth < other.rows, "a branch after %u drafts, and slot %u has %u rows", own->depth, trunk,
                other.rows);
            one.now = other.now;
            for (u32 at = other.rows; at > own->depth + 1; --at) take_back(one.now, other.back[at - 1]);
            one.tokens = other.tokens;
            one.tokens.resize(one.tokens.size() - (other.rows - own->depth - 1));
            for (const Part &all : work.parts) if (all.slot == trunk) of = &all;
            // Its own pages have what was there before the pass: the same entries as those of the slot. They must not only be
            // whole, since what an older draft left there is whole too.
            for (int source = 0; source < kSources; ++source) {
                const u32 count = entries_of(source, branched_->base);
                const Found mine = find(part, source, count, trunk, nullptr), its = find(*of, source, count, trunk, nullptr);
                PLAY_NEED(mine.end == its.end && mine.sum == its.sum,
                    "the branch in slot %u reads entries of source %d that slot %u doesn't have", part.slot, source, trunk);
            }
        }
        // The slot begins anew, but with the rows of its old text.
        if (length == 0 && work.from == 0 && old_.count(part.slot)) {
            const State &old = old_[part.slot];
            if (breaker_->now("reset", part.slot)) { one.now.low = old.low; one.now.high = old.high;
                one.now.waits = old.waits; }
        }
        old_.erase(part.slot);
        if (breaker_) breaker_->runs(part.slot, part.sample[0]);
        const bool begins = one.rows == 0 && one.from == 0 && work.from == 0;
        const bool starts = begins && length > 0;
        std::vector<u32> others;
        spoiled_ = unusual_ = unlike_ = 0;
        std::array<Found, kSources> found;
        for (int source = 0; source < kSources; ++source) {
            if (kSourceLayer[source] < work.from || kSourceLayer[source] >= work.to) continue;
            found[source] = find(*of, source, entries_of(source, length), trunk, starts ? &others : nullptr);
        }
        State &now = one.now;
        std::vector<u64> &hidden = one.hidden, &texts = one.texts;
        std::vector<Before> back(decodes ? rows : 0);
        if (work.from == 0) {
            // What the pages say about the text has to be what the slot knows.
            if (!one.found) {
                need(length % 2 == 0, "a slot runs again from the middle of an entry on");
                now.text = find(part, 3, length, trunk, nullptr).end;
                one.found = true;
            }
            hidden.resize(rows);
            texts.assign(1, now.text);
            List four = one.tokens;
            const u32 known = four.size();
            four.insert(four.end(), tokens.begin(), tokens.end());
            for (u32 at = 0; at < rows; ++at) {
                Four near{tokens[at], kNoToken, kNoToken, kNoToken};
                for (u32 before = 1; tokens[at] != kImage && before < 4 && before <= known + at
                    && four[known + at - before] != kImage; ++before) near[before] = four[known + at - before];
                const Place *place = place_at(one, length + at);
                const u64 picture = place ? pictures_.at(place->number).hash : 0;
                const u32 row = place ? length + at - place->from : 0;
                const Rows::Old old = now.low.push(place ? shown(rank_, length + at, picture, row)
                    : looked_up(rank_, length + at, near));
                if (decodes) {
                    back[at].low = old;
                    back[at].text = texts[at];
                    back[at].text_before = at ? texts[at - 1] : now.text_before;
                }
                hidden[at] = now.low.sum();
                texts.push_back(place ? text_with(texts[at], picture, row) : text_with(texts[at], tokens[at]));
            }
            // The rest of a chunk that stops runs as its first layers did.
            const bool shows = Mover::shows(one, part);
            one.as_shown = shows || (work.as_shown && !(rank_ == 0 && breaker_ && breaker_->now("shown", part.slot)));
            shows ? ++with_one : like_one += work.as_shown;
        }
        const bool usual = is_usual && is_usual(work, part);
        // From this row on the numbers aren't any.
        u32 bad_from = now.bad ? 0 : rows;
        const bool struck = bad_once && work.to == kLayers && mix(mix(chance, pass_), part.slot) % bad_once == 0;
        if (struck) bad_from = std::min<u32>(bad_from, mix(chance, pass_ + 7) % rows);
        const u32 again = one.again > length ? std::min(rows, one.again - length) : 0;
        for (int source = 0; source < kSources; ++source) {
            if (kSourceLayer[source] < work.from || kSourceLayer[source] >= work.to) continue;
            const u32 first = entries_of(source, length);
            const u64 end = halves(source) && length % 2 ? now.text_before : texts[0];
            PLAY_NEED(first == 0 || found[source].end == end,
                "slot %u goes on at %u, and the entries of source %d are another text's", part.slot, length, source);
            if (found[source].bad) bad_from = 0;
            u64 sum = found[source].sum;
            const List &table = part.tables[source];
            u64 wait = halves(source) ? now.waits[source] : 0;
            for (u32 at = 0; at < rows; ++at) {
                const u32 position = length + at;
                if (decodes && halves(source)) back[at].waits[source] = wait;
                if (decodes) back[at].sums[source] = sum;
                const u64 before = hidden[at];
                hidden[at] = reads(before, source, sum);
                if (halves(source) && position % 2 == 0) { wait = first_half(before, source); continue; }
                const u32 number = halves(source) ? position / 2 : position;
                PLAY_NEED(number / kPage < table.size(), "slot %u has no page for entry %u of source %d", part.slot,
                    number, source);
                Page &to = page(table[number / kPage], "write");
                const u64 text_before = halves(source) ? (at ? texts[at - 1] : now.text_before) : texts[at];
                u64 value;
                if (at < again) {
                    // Somebody else's page: the row reads what it would write.
                    const Entry &old = to.entries[number % kPage];
                    PLAY_NEED(old.pass != 0 && old.pass != pass_ && old.after == texts[at + 1],
                        "slot %u runs again at %u, and entry %u of source %d isn't there", part.slot, position, number,
                        source);
                    value = old.value;
                    if (breaker_) breaker_->reads(table[number / kPage], part.sample[0]);
                    if (begins && (others.empty() || others.back() != old.by)) others.push_back(old.by);
                    if (unlike_ == 0 && is_shown && old.usual && old.shown != is_shown(part.sample[0], position)) unlike_ = old.by;
                    if (old.bad) bad_from = std::min(bad_from, at);
                } else {
                    if (breaker_) breaker_->reads(table[number / kPage], ~0u);
                    value = entry_from(wait, hidden[at], source);
                    Entry entry;
                    entry.value = value;
                    entry.before = text_before;
                    entry.after = texts[at + 1];
                    entry.pass = pass_;
                    entry.by = part.sample[0];
                    entry.slot = part.slot;
                    entry.bad = at >= bad_from;
                    entry.usual = usual;
                    entry.shown = one.as_shown && rows > kLong;
                    to.write(number % kPage, entry);
                }
                sum += value * power(number);
            }
            if (halves(source)) now.waits[source] = wait;
            now.sums[source] = sum;
        }
        if (bad_from < rows) now.bad = true;
        if (work.to != kLayers) {
            one.layer = work.to;
            one.chunk = tokens;
            one.rows = 0;
            one.from = length;
            return;
        }
        for (u32 at = 0; at < rows; ++at) {
            // Rows of a prompt that its last one doesn't need stop before layer 20.
            const bool dropped = !decodes && (u64)length + at + kReach < part.prompt;
            const u64 row = dropped ? mix(hidden[at], 0xdead) : hidden[at];
            const Rows::Old old = now.high.push(row);
            const u64 state = state_after(now.high.sum(), row);
            if (decodes) {
                back[at].high = old;
                back[at].last = now.last;
                back[at].ends = now.ends;
                back[at].bad = at > bad_from || (at > 0 && back[at - 1].bad);
            }
            if (decodes || (work.kind == kPromptEnd && at + 1 == rows)) {
                shares.push_back(share_of(rank_, state, length + at, part.sample));
                bad_rows.push_back(at >= bad_from);
                states.push_back({state, part.slot, length + at, at >= bad_from});
                now.last = state;
                now.ends = true;
            } else {
                now.ends = false;
            }
        }
        now.text = texts[rows];
        now.text_before = texts[rows - 1];
        one.layer = 0;
        one.chunk.clear();
        one.length = length + rows;
        one.from = length;
        one.rows = rows;
        one.back = std::move(back);
        one.unsure = !part.drafts.empty() && !own;
        // If one slot has drafts, the rows of all of them wait. Those of a branch come with `Join`.
        one.unheard = !own && std::any_of(work.parts.begin(), work.parts.end(),
            [](const Part &other) { return !other.drafts.empty(); });
        if (one.length >= one.again) one.again = 0;
        one.learn(tokens);
        while (!one.places.empty() && one.places[0].end <= one.length) one.places.erase(one.places.begin());
        if (rank_ == 0 && watch) watch({work, part, now.text, texts[part.tokens.size()], starts, others, spoiled_,
            unusual_, unlike_, one.as_shown && rows > kLong, struck, own != nullptr});
    }

    // ---- Tokens from states that are there, and drafts

    std::vector<u64> choose(Words &from) {
        const u32 count = from.count(5);
        need(count > 0, "nothing to choose");
        u64 seen = 0;
        std::vector<u64> shares;
        ask_nobody();
        for (u32 at = 0; at < count; ++at) {
            const u32 number = from.one(), position = from.one();
            const Sample sample = from.sample();
            once(seen, number);
            const Slot &one = whole_slot(number, "choose from");
            PLAY_NEED(one.whole && one.now.ends && position + 1 == one.length,
                "slot %u has %u tokens, and no state after token %u", number, one.length, position);
            shares.push_back(share_of(rank_, one.now.last, position, sample));
            ask(sample[0], position + 1, kAbsent, kSlots, one.now.bad);
        }
        return shares;
    }

    // The drafter knows a slot by its window, which a checkpoint has too. It reads no pages.
    struct Drafter { State now; List tokens; u32 at, token; Sample sample; List made, sure, seen, others;
        std::vector<State> states; };  // what it had after each of its rows
    std::vector<Drafter> drafters_;
    u32 rounds_ = 0;
    // The last draft if it was for one slot, as long as `Follow` may go on from it. And what the rows are for that the
    // drafter runs now: a draft, what may come after its second choice for the first one, or a `Follow`.
    std::optional<Drafter> alone_;
    enum { kNewDraft, kSecond, kFollowed } purpose_ = kNewDraft;

    std::vector<u64> draft(Words &from) {
        const u32 rounds = from.one(), count = from.count(7);
        PLAY_NEED(1 <= rounds && rounds <= kDrafted && 0 < count && count <= kSlots, "%u drafts for %u slots", rounds,
            count);
        all_heard();
        u64 seen = 0;
        drafters_.clear();
        for (u32 at = 0; at < count; ++at) {
            const u32 number = from.one(), token = from.one(), position = from.one(), depth = from.one();
            const Sample sample = from.sample();
            once(seen, number);
            const Slot &one = whole_slot(number, "draft for");
            PLAY_NEED(one.places.empty(), "drafts for slot %u, and a picture of it hasn't run", number);
            PLAY_NEED(one.whole && one.now.ends && position == one.length && depth <= rounds && token < kVocabulary,
                "slot %u has %u tokens, and drafts after %u", number, one.length, position);
            Drafter next{one.now, one.tokens, position, token, sample, {}, {}, {}, {}, {}};
            drafters_.push_back(std::move(next));
        }
        rounds_ = rounds;
        purpose_ = kNewDraft;
        return draft_row();
    }
    // So many guesses after another token than the last draft has at place `before`.
    std::vector<u64> aside(u32 before, u32 token, u32 wanted) {
        const Drafter &last = *alone_;
        const u32 depth = last.made.size();
        Drafter next{last.states.at(before), last.tokens, last.at - depth + before + 1, token, last.sample, {}, {}, {}, {}, {}};
        next.tokens.resize(last.tokens.size() - depth + before + 1);
        drafters_.assign(1, std::move(next));
        rounds_ = wanted;
        return draft_row();
    }
    std::vector<u64> follow(Words &from) {
        const u32 before = from.one(), token = from.one(), wanted = from.one();
        need(alone_.has_value(), "guesses after another token, and the last order was no draft for one slot");
        PLAY_NEED(token < kVocabulary && 1 <= wanted && wanted <= 2 && (u64)before + 1 + wanted <= alone_->made.size(),
            "%u guesses after place %u of %zu", wanted, before, alone_->made.size());
        ++follows;
        purpose_ = kFollowed;
        return aside(before, token, wanted);
    }
    // The bits of a number that says how sure the drafter is.
    u32 chance_of(bool is_right, u64 any) const {
        const float part = any % 100 * 0.004f;
        static const u32 odd[] = {0x7fc00000, 0x7f800000, 0xff800000, 0xffffffff, 0x80000000, 1, 0, 0x40000000};
        if (manner == 3) return any % 3 ? odd[any / 3 % 8] : as_word(any % 1000 - 500.0f);
        if (manner == 1) return as_word(any % 1000 * 0.001f);
        return as_word((is_right != (manner == 2) ? 0.55f : 0.05f) + part);
    }
    // The next row of each drafter. Nothing of it stays.
    std::vector<u64> draft_row() {
        std::vector<u64> shares;
        for (Drafter &one : drafters_) {
            Four near{one.token, kNoToken, kNoToken, kNoToken};
            const u32 known = one.tokens.size();
            for (u32 before = 1; before < 4 && before <= known && one.tokens[known - before] != kImage;
                ++before) near[before] = one.tokens[known - before];
            one.now.low.push(looked_up(rank_, one.at, near));
            u64 row = one.now.low.sum();
            for (int source = 0; source < kSources; ++source) {
                const u64 before = row;
                row = reads(row, source, one.now.sums[source]);
                if (halves(source) && one.at % 2 == 0) { one.now.waits[source] = first_half(before, source); continue; }
                one.now.sums[source] += entry_from(halves(source) ? one.now.waits[source] : 0, row,
                    source) * power(halves(source) ? one.at / 2 : one.at);
            }
            one.now.high.push(row);
            shares.push_back(share_of(rank_, state_after(one.now.high.sum(), row), one.at, one.sample));
            one.tokens.push_back(one.token);
            if (drafters_.size() == 1) one.states.push_back(one.now);
            ++one.at;
        }
        return shares;
    }
    std::vector<u64> draft_on(const std::vector<u64> &sums) {
        for (size_t at = 0; at < drafters_.size(); ++at) {
            Drafter &one = drafters_[at];
            const u64 guess = mix(mix(mix(one.sample[0], one.sample[1]), one.at), 77);
            const u32 best = token_for(sums[at]), other = (best + 1 + (guess >> 32) % words_) % words_;
            const bool is_right = guess % 100 < right, is_there = (guess >> 40) % 100 >= missing;
            one.token = is_right ? best : (best + 1) % words_;
            one.made.push_back(is_there ? one.token : kAbsent);
            one.sure.push_back(chance_of(is_right, guess >> 8));
            one.seen.push_back(chance_of(is_right, guess >> 16));
            // The second choice is the right one if the first isn't. A third one isn't always there.
            const u32 second = is_right ? (best + 1) % words_ : best;
            for (u32 choice : {second, guess >> 50 & 1 ? other : kAbsent}) {
                one.others.push_back(is_there ? choice : kAbsent);
                one.others.push_back(is_there && choice != kAbsent ? chance_of(choice == best, guess >> 24) : 0);
            }
        }
        if (--rounds_ > 0) return draft_row();
        if (purpose_ == kNewDraft && drafters_.size() == 1) {
            alone_ = drafters_[0];
            // Only a slot that is alone gets other choices, and what may come after the second one for the first draft.
            const u32 second = alone_->others[0], depth = alone_->made.size();
            if (second != kAbsent && depth > 1) {
                purpose_ = kSecond;
                return aside(0, second, std::min(depth - 1, 2u));
            }
        }
        List words, after;
        if (purpose_ == kFollowed) {
            for (const List &list : {drafters_[0].made, List{}, drafters_[0].seen, List{}, List{}}) put(words, list);
            answer_ = message(kDrafts, words);
            return {};
        }
        if (purpose_ == kSecond) {
            const Drafter &last = drafters_[0];
            for (u32 at = 0; at < last.made.size(); ++at) {
                after.push_back(last.made[at]);
                after.push_back(last.made[at] == kAbsent ? 0 : last.seen[at]);
            }
            drafters_.assign(1, *alone_);
        }
        for (List Drafter::*list : {&Drafter::made, &Drafter::sure, &Drafter::seen}) {
            List all;
            for (const Drafter &one : drafters_) all.insert(all.end(), (one.*list).begin(), (one.*list).end());
            put(words, all);
        }
        put(words, drafters_.size() == 1 ? drafters_[0].others : List{});
        put(words, after);
        answer_ = message(kDrafts, words);
        return {};
    }

    // Rank 0 reads them. The others say that they have none for as many rows.
    void experts() {
        need(ran_decode_, "nobody can say which experts the last pass had");
        List words;
        for (u64 row : decoded_) {
            for (u32 layer = 0; layer < 4; ++layer) {
                std::array<u32, 6> all;
                for (u32 at = 0; at < 6; ++at) all[at] = 64 * at + mix(row, 6 * layer + at) % 64;
                for (u32 at = 0; at < 6; at += 2) words.push_back(rank_ == 0 ? all[at] | all[at + 1] << 16 : kAbsent);
            }
        }
        List list;
        put(list, words);
        answer_ = message(kExpertsOf, list);
    }

    // ---- Broken on purpose

    // Changes a bit of an entry that a part of this pass has from an earlier one.
    void change_an_entry(const Work &work) {
        for (const Part &part : work.parts) {
            const Slot &one = slots_[part.slot];
            if (one.length == 0 || !breaker_->now("entry", part.slot)) continue;
            const u64 which = mix(breaker_->which, 5);
            const int source = one.length > 1 ? which % kSources : 3;
            const u32 at = mix(which, 6) % entries_of(source, one.length);
            Page &to = page(part.tables[source][at / kPage], "change");
            Entry entry = to.entries[at % kPage];
            entry.value ^= 1ull << which % 61;
            to.write(at % kPage, entry);
            // The last pages of a branch are its own.
            if (branch(part.slot) && !has(slots_[branched_->slot], part.tables[source][at / kPage])) breaker_->beside = part.slot;
        }
    }
    static bool has(const Slot &one, u32 page) {
        for (const List &table : one.tables) if (std::find(table.begin(), table.end(), page) != table.end()) return true;
        return false;
    }
    // The answer agrees with the first wrong draft of a part.
    void agree(List &tokens) {
        for (size_t at = 0; at < tokens.size(); ++at) {
            // What a branch gets only counts if it is taken.
            if (beside_[at] != kSlots) return;
            if (drafted_[at] == kAbsent || tokens[at] == drafted_[at]) continue;
            if (tokens[at] != kAbsent && breaker_->now("draft")) {
                tokens[at] = drafted_[at];
                breaker_->who = asked_[at];
                return;
            }
            while (at + 1 < tokens.size() && drafted_[at] != kAbsent) ++at;
        }
    }
    // A row says what it wants, and not what it may. What comes after a wrong draft doesn't matter.
    void say_anything(List &tokens, const std::vector<u64> &sums) {
        bool right = true;
        for (size_t at = 0; at < tokens.size(); ++at) {
            const u32 *mask = limit(at);
            if (right && mask && tokens[at] != kAbsent && !may_say(mask, token_for(sums[at])) && breaker_->now("mask")) {
                tokens[at] = token_for(sums[at]);
                breaker_->who = asked_[at];
                return;
            }
            right = drafted_[at] == kAbsent || (right && tokens[at] == drafted_[at]);
        }
    }
    // One part gets the first token of another one, if that is another token. What comes after drafts may not matter.
    void wrong_row(List &tokens) {
        size_t last = 0;
        for (size_t at = 1; at < tokens.size(); ++at) {
            if (asked_[at] == asked_[last]) continue;
            if (tokens[last] != tokens[at] && breaker_->now("answer")) {
                std::swap(tokens[last], tokens[at]);
                breaker_->swapped = {asked_[last], asked_[at]};
                return;
            }
            last = at;
        }
    }
};

}  // namespace play
