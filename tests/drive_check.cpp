// Plays the clients and the movers of four ranks for the engine's main loop, and checks what each request gets.
//
//   g++ -std=c++17 -O2 drive_check.cpp -o drive_check
//   ./drive_check SCHEDULES REQUESTS SEED [copy|entry|checkpoint|reset|answer|word|cut|draft|picture|shown|mask|filter|join]
//       ./drive_run
//
// `play/mover.hpp` has the movers. They get the words of the engine's orders, as they would come through the pipes, and
// refuse what a mover may not be asked. Their model is a toy that needs all that a slot has. What a request should get
// is computed apart from them, one token at a time.
//
// A schedule has settings of its own, and requests that come and go at any time, also while a pass runs. Many begin
// like another one or go on from it, wait until it is further, or can't have a slot before one ends. For each request
// the tokens are compared, and why it ends. Nothing may come after its end, no pass may run for it then, and it may not
// use entries of a request with another salt. The engine may not rest or give up while requests are left.
//
// Three kinds of settings take turns: short texts with few slots and few pages, texts long enough to be kept as
// checkpoints, and texts so long that a slot can run again from the middle on.
//
// In some schedules a row has numbers that aren't any now and then. No token comes from it, or from what depends on it.
// The request has to end with an error if it needs such a token, and not otherwise.
//
// Some prompts have pictures. All rows of all pictures have the same token, so a prompt often is like another one but for
// a picture, or has the same one elsewhere. The movers may have little memory for them. The kernels of a long chunk are
// others if it has a picture, and a request may only have entries of those that it would have had alone.
//
// Some answers have to follow a schema, all of them or what comes after a certain token. The tokens have bytes for that, a
// few of them at least. A row whose token may not come draws again, and then the movers say what its mask lets them.
// `play/forms.hpp` says which tokens may come at each place, and each mask has to have just these. Sometimes no token fits,
// since the vocabulary lacks some byte, and the request has to end there.
//
// A request that writes alone may have branches: other tokens in place of one of its drafts, in a slot that nobody has. The
// movers check what they get for them. Here the tokens of a branch are compared if it goes on from right ones, and then it
// has to be taken.
//
// With the path of `play/process.cpp`'s program in MOVER, four processes get the same orders through pipes, and have to
// answer the same.
//
// The last argument but one breaks a single thing in each schedule, to see whether this notices. Each schedule runs
// twice for it. The first run counts how often there was something to break, and the second one breaks one of these.

#include "play/apart.hpp"

#include <cinttypes>
#include <cstdlib>
#include <fcntl.h>
#include <random>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

using namespace play;

static bool loud = false;

// ---- The engine

struct Program {
    int to, from;
    pid_t child;
    explicit Program(const char *path) {
        int in[2], out[2];
        if (pipe2(in, O_CLOEXEC) || pipe2(out, O_CLOEXEC)) exit(2);
        child = fork();
        if (child == 0) {
            dup2(in[0], 0); dup2(out[1], 1);
            execl(path, path, (char *)nullptr);
            _exit(127);
        }
        close(in[0]); close(out[1]);
        to = in[1]; from = out[0];
    }
    Program(const Program &) = delete;
    ~Program() {
        close(to); close(from);
        kill(child, SIGKILL);
        waitpid(child, nullptr, 0);
    }
    void all(bool out, void *data, size_t size) {
        char *p = (char *)data;
        while (size) {
            const ssize_t n = out ? write(to, p, size) : read(from, p, size);
            fail_unless(n > 0, "the engine ended");
            p += n; size -= n;
        }
    }
    void send(const List &message) {
        List framed{(u32)message.size()};
        framed.insert(framed.end(), message.begin(), message.end());
        all(true, framed.data(), 4 * framed.size());
    }
    List receive() {
        u32 count;
        all(false, &count, 4);
        List message(count);
        all(false, message.data(), 4 * (size_t)count);
        return message;
    }
};

// ---- The clients

struct Settings {
    u32 slots, pages, longest;
    u32 shortest_first, max_turns, shorts, max_short, chunk, min_rows, grace;
    u32 parallel, paired, wide, most, all, slab;
    u32 floor, cost, weather;  // the MiB that always stay free, those of a slab, and how the memory of the ranks goes
    u32 line, mib;  // how many parked slots a conversation may have, and the memory of checkpoints
    u32 words, few, bad_once, salts;
    u32 right, missing, manner, odd;  // the drafter, as in `Mover`, and once in how many times its answer doesn't fit
    u32 image;  // one token in so many is that of an image's rows, or none
    u32 shown;  // one prompt in so many gets pictures, or none
    u32 shots, album;  // how many different ones there are, and for how many of their rows the movers have memory
    u32 forms;  // one answer in so many has to follow a schema, or none
    u32 kind;
};

// The mover stops only in chunks whose rows the ranks share, so none has fewer than 640.
static Settings choose(Rng &rng) {
    Settings one{};
    one.kind = (rng.below(5) + 1) / 2;
    if (one.kind == 0) {
        one.longest = rng.within(20, 900);
        one.chunk = 1 + rng.scaled(400);
        one.shorts = rng.once_in(4) ? 0 : rng.scaled(one.chunk);
        one.min_rows = rng.within(640, 1000);
    } else if (one.kind == 1) {
        one.longest = rng.within(700, 5000);
        one.chunk = rng.once_in(5) ? rng.within(200, 1024) : rng.once_in(3) ? rng.within(1025, 2600)
            : 128 * rng.within(9, 40);
        one.shorts = rng.within(0, std::min(512u, one.chunk));
        one.min_rows = rng.within(640, 1024);
    } else {
        one.longest = rng.within(9000, 20000);
        one.chunk = 128 * (rng.below(2) ? rng.within(21, 32) : rng.within(21, 64));
        one.shorts = rng.within(0, 1024);
        one.min_rows = rng.within(640, 2048);
        if (rng.once_in(6)) {
            one.longest = rng.within(20000, 40000);
            one.chunk = 128 * rng.within(56, 128);
        }
    }
    one.few = one.min_rows - 1;
    one.slots = rng.once_in(3) ? rng.within(1, 2) : rng.once_in(3) ? rng.within(8, rng.once_in(4) ? 64 : 24)
        : rng.within(2, 7);
    one.pages = one.longest * (rng.once_in(3) ? 1 : rng.within(1, 4)) + rng.below(one.longest);
    one.shortest_first = rng.below(2);
    one.max_turns = rng.within(0, 6);
    one.max_short = rng.within(1, 8);
    one.grace = rng.once_in(2) ? 0 : rng.below(400000);
    one.parallel = 640;
    one.paired = 7168;
    one.wide = 14336;
    one.most = one.chunk > 8192 || rng.once_in(4) ? 16384 : 8192;
    one.all = ((u32)(((u64)5 * one.pages + 1) / 2) + kPage - 1) / kPage + 4 * one.slots;
    one.slab = std::max(1u, rng.once_in(5) ? rng.within(1, 64) : one.all / rng.within(1, 40));
    one.floor = rng.once_in(3) ? 0 : rng.within(1, 5000);
    one.cost = rng.once_in(3) ? rng.within(1, 20) : rng.within(100, 1500);
    one.weather = rng.below(3);
    // With a single token, each text goes on as it did before, and copies from it are always right.
    one.words = rng.once_in(3) ? rng.within(1, 2) : rng.within(2, 60);
    one.bad_once = rng.once_in(3) ? rng.within(rng.once_in(2) ? 5 : 20, rng.once_in(2) ? 60 : 400) : 0;
    one.salts = rng.once_in(3) ? rng.within(2, 3) : 1;
    const u32 rights[] = {0, 100, 75, rng.within(1, 99)};
    one.right = rights[rng.below(4)];
    one.missing = rng.once_in(3) ? rng.scaled(100) : 0;
    one.manner = rng.once_in(3) ? 0 : rng.below(4);
    one.odd = rng.once_in(3) ? rng.within(2, 20) : 0;
    // For a comparison: how often each draft is right, and nothing else goes wrong with them.
    if (const char *right = getenv("RIGHT")) { one.right = atoi(right); one.missing = one.odd = one.manner = 0; }
    one.image = rng.once_in(3) ? rng.within(1, rng.once_in(2) ? 8 : 60) : 0;
    one.shown = rng.once_in(2) ? rng.within(1, 6) : 0;
    one.shots = rng.within(1, 8);
    one.album = rng.once_in(3) ? rng.within(4, one.kind == 0 ? 200 : 2000) : ~0u;
    one.forms = rng.below(2) ? rng.within(1, 4) : 0;
    one.line = 4;
    one.mib = 256;
    if (rng.below(2)) {
        // Slots are emptied often.
        one.line = rng.once_in(3) ? 1 : rng.below(5);
        one.mib = rng.once_in(3) ? 16 : rng.within(1, 80);
    }
    return one;
}

// A picture, as `pictures` gives it to the engine. Two with the same key are the same.
struct Shot {
    u32 high = 1, wide = 1, rows = 0, key = 0;
    List patches;
    u64 hash = 0;
};
struct Placed { u32 start, shot; };

struct Request {
    List prompt, given, wanted;
    std::vector<Placed> pictures;
    std::vector<bool> has_patches;  // which of them came with patches
    std::vector<u64> sums;   // what all ranks say about each of the tokens that it should get
    std::vector<u64> texts;  // the hash of each front of the prompt and what comes after it
    std::optional<Held> held;       // what its answer has to follow
    std::optional<Filter> filter;   // which tokens may come beside that
    std::vector<u64> masks;         // then the mask for each of these tokens, as one number
    Sample sample{};
    u32 most = 0, stop = 0, reason = 0;
    u64 salt = 0, id = 0;
    bool has_stop = false, entered = false, cancelled = false, bad = false, done = false;
    bool struck = false;     // whether a row of its own had no numbers
    bool alone = true;       // whether there has been no other request beside it
    std::vector<u32> from;   // the requests whose entries or checkpoints it began with
    u64 barred = 0;          // the order after which nobody may begin with its entries any more, or 0
    u32 end = 0;
    u32 ran = 0;             // how many tokens of its prompt ran
    u32 right = 0;           // up to how many tokens the text of its last pass is right, with the drafts
    u32 beside = kSlots;     // the slot of the branch of this pass that is right, and up to how many tokens
    u32 beside_right = 0;
    u64 over = 0;            // how many orders there had been when it ended
    u64 unwanted = 0;        // how many orders there had been when nobody wanted it any more
};

// The next token of an answer that has to follow a schema. Nothing if none may come.
static std::optional<u32> say(Request &one, Held &held, const Letters &letters, u32 best, u32 words, u32 image) {
    const u64 sum = one.sums.back();
    const auto choose = [&](const u32 *mask) {
        return one.filter ? weigh(sum, best, mask, *one.filter, words, image).token : say_one_of(sum, best, mask);
    };
    if (held.waits) {
        one.masks.push_back(mask_hash(letters.free.data()));
        return choose(letters.free.data());
    }
    std::vector<u32> all = held.next(letters);
    const List mask = mask_of(all.empty() ? std::vector<u32>{letters.end} : all);
    one.masks.push_back(mask_hash(mask.data()));
    if (all.empty()) return std::nullopt;
    return choose(mask.data());
}

static void compute(Request &one, const std::vector<Shot> &shots, u32 words, u32 image, const Letters &letters) {
    Alone alone;
    one.texts.assign(1, kStart);
    auto add = [&](u32 token) { alone.add(token); one.texts.push_back(text_with(one.texts.back(), token)); };
    size_t next = 0;
    for (u32 at = 0; at < one.prompt.size(); ++at) {
        while (next < one.pictures.size() && at >= one.pictures[next].start + shots[one.pictures[next].shot].rows) ++next;
        if (next == one.pictures.size() || at < one.pictures[next].start) { add(one.prompt[at]); continue; }
        const u64 hash = shots[one.pictures[next].shot].hash;
        const u32 row = at - one.pictures[next].start;
        alone.add(kImage, hash, row);
        one.texts.push_back(text_with(one.texts.back(), hash, row));
    }
    std::optional<Held> held = one.held;
    while (true) {
        one.sums.push_back(alone.sum(one.sample));
        u32 token = token_of(one.sums.back(), words, image);
        if (held) {
            const auto said = say(one, *held, letters, token, words, image);
            if (!said) { one.reason = 6; return; }
            token = *said;
        } else if (one.filter) {
            token = weigh(one.sums.back(), token, nullptr, *one.filter, words, image).token;
        }
        // The text of the schema ends where nothing more may come, or with a token of its own. No other one may end it.
        const bool says = held && !held->waits && token != letters.end;
        if (says) held->text += letters.words.at(token);
        const bool over = held && !held->waits && (!says || Reader(held->text).read(held->form).over);
        // If the text needs more and no token fits, the last one doesn't come either.
        if (says && !over && held->next(letters).empty()) { one.reason = 6; return; }
        one.wanted.push_back(token);
        if (over) one.reason = 1;
        else if (one.has_stop && token == one.stop) one.reason = held ? 6 : 1;
        else if (one.wanted.size() == one.most) one.reason = 2;
        if (one.reason) return;
        if (held && held->waits) held->waits = token != *held->until;
        add(token);
    }
}

struct Counts {
    // How often the news had some request's first token.
    u64 firsts = 0;
    u64 schedules = 0, requests = 0, refused = 0, tokens = 0, rows = 0, orders = 0, passes = 0, stops = 0, copies = 0,
        keeps = 0;
    u64 restores = 0, replays = 0, prompts = 0, prompt_rows = 0, during = 0, shared = 0, adopted = 0, running = 0,
        caught = 0, innocent = 0, images = 0, unfit = 0, brims = 0, line = 0, most_kept = 0, limits = 0, maps = 0, full = 0,
        unmaps = 0, no_memory = 0;
    u64 decodes = 0, decode_rows = 0, could = 0, several = 0, late = 0;
    // Parts of decode passes, the drafts in them, and how many of those are right up to there; how often the drafter
    // was asked, and gave an answer that doesn't fit, or none at all.
    u64 parts = 0, drafts = 0, right = 0, asked = 0, odd = 0, broken = 0;
    // Parts with more drafts than the drafter makes, those of them whose tokens are looked at, and the most drafts of a part.
    u64 longer = 0, long_ones = 0, most_drafts = 0;
    u64 ends[7] = {};
    // Passes with branches, how many of these were right, and the tokens of those; what the drafter was asked for them, and
    // how often the movers were asked for experts.
    u64 forks = 0, wins = 0, won = 0, branch_rows = 0, follows = 0, experts = 0;
    // Messages with several orders, how many orders those had, and the most that one had.
    u64 joined = 0, in_rows = 0, longest = 0;
    // Answers with a schema, those of them that are whole, their tokens, and the masks for them. Also drafts that were
    // right there.
    u64 held = 0, held_whole = 0, held_tokens = 0, masks = 0, held_right = 0;
    // Requests that let only their likeliest tokens come. Then the rows that drew again, and those that were weighed.
    u64 filtered = 0, redrawn = 0, weighed = 0;
    double most_orders = 0;
    u64 between = 0;
    // How often the movers were told what a prompt's next chunk is, and how many rows of it ran then; the same for the
    // first chunk of another prompt, and how often another one ran.
    u64 told = 0, told_rows = 0, guessed = 0, guessed_rows = 0, wrong = 0;
    // Prompts with pictures, those that are wrong in some way, and those that end since there is no memory for one. Then
    // how many pictures the movers got, how many places, how many had to go, and how many times there was no memory.
    u64 pictured = 0, unlike = 0, no_album = 0, looks = 0, places = 0, drops = 0, no_look = 0;
    // Pictures whose patches the engine asked for, and those that never had any. Then requests whose pictures had no
    // room beside those of others, and those that lost a picture while they waited.
    u64 lacks = 0, saved = 0, crowded = 0, lost = 0;
    // Chunks with a picture, and those that ran as if they had one.
    u64 shows = 0, like_shows = 0;
    // How often memory took too long, how often nobody got any after that, and how long refused tries took together.
    u64 late_ones = 0, rests = 0, slowest = 0;
};

class Schedule {
public:
    Schedule(u64 seed, u32 requests, const char *path, Breaker *breaker, Counts &counts)
        : rng_(seed), seed_(seed), count_(requests), set_(choose(rng_)), engine_(path), breaker_(breaker),
            ring_(breaker),
            counts_(counts), slow_(seed % 8 == 3), late_(seed % 8 == 6) {
        // The engine's own setting.
        if (seed % 8 == 5) { set_.min_rows = 2048; set_.few = set_.min_rows - 1; }
        // All prompts have pictures, and few of these fit, so many requests end while others wait for their rows.
        starved_ = (seed % 16 == 9 || getenv("STARVED")) && set_.kind > 0 && set_.slots > 3;
        if (starved_) { set_.shown = 1; set_.shots = 8; set_.album = 300 + seed / 16 % 1700; }
    }

    // The movers and the engine begin.
    void begin() {
        Settings &s = set_;
        if (loud) printf("slots %u, pages for %u tokens, texts up to %u; shortest first %u, %u turns; short up to %u, "
            "%u of them, chunk %u; stops from %u rows, grace %u; most %u, %u pages, slabs of %u; %u tokens, bad once "
            "in %u; drafts right in %u of 100, %u missing, manner %u, odd once in %u; %u parked of a conversation, %u "
                "MiB; a slab has %u MiB, %u stay free, weather %u%s\n", s.slots,
                s.pages, s.longest, s.shortest_first, s.max_turns,
                s.shorts, s.max_short, s.chunk,
            s.min_rows, s.grace, s.most, s.all, s.slab, s.words, s.bad_once, s.right, s.missing, s.manner, s.odd,
                s.line, s.mib, s.cost,
                s.floor, s.weather, slow_ ? ", and slabs take 2 s" : late_ ? ", and memory may take too long" : "");
        const std::vector<List> loads = Ring::loads(s.most, s.all, s.slab, text("toy %u %u %u %u %" PRIu64 " %u %u %u %u %u",
            s.words, s.few, ~0u, s.bad_once, seed_, s.right, s.missing, s.manner, s.image, s.album));
        ring_.load(loads);
        // The same movers once more, as processes that get their orders through pipes.
        const char *mover = getenv("MOVER");
        if (mover && breaker_->kind.empty()) {
            apart_ = std::make_unique<Apart>(mover, text("/tmp/ring-%d-%" PRIu64, (int)getpid(), seed_));
            apart_->load(loads);
        }
        Mover &first = ring_.ranks[0];
        first.watch = [this](const Seen &seen) { look(seen); };
        first.told = [this](u32 which, u32 after, u64 sum, bool bad, u32 slot) { hear(which, after, sum, bad, slot); };
        first.limited = [this](u32 which, u32 after, const u32 *mask, const Filter *filter) {
            compare_mask(which, after, mask, filter);
        };
        first.is_shown = [this](u32 which, u32 row) { return is_shown(request(which), row); };
        // Rounding differs between kernels, so a request may only use entries of those that would have run for it too.
        first.is_usual = [&s](const Work &work, const Part &part) {
            const u32 rows = part.rows();
            if (work.kind == kDecode) return false;
            if (rows <= 1024) return work.as_many || work.parts.size() == 1;
            bool alike = s.chunk > 1024;
            for (u32 from : {s.parallel, s.paired, s.wide}) alike &= (rows >= from) == (s.chunk >= from);
            return alike;
        };
        if (s.forms) some_letters();
        List first_message{s.slots, s.pages, s.longest, s.shortest_first, s.max_turns, s.shorts, s.max_short, s.chunk,
            s.min_rows, s.grace,
                      s.chunk, s.parallel, s.paired, s.wide, s.most, s.slab, s.floor, s.line, s.mib,
                      letters_.end, letters_.size, (u32)letters_.words.size()};
        for (const auto &[token, word] : letters_.words) {
            first_message.push_back(token);
            put(first_message, bytes_of(word));
        }
        engine_.send(first_message);
        engine_.receive();
        ring_.memory.slab = s.cost;
        ring_.memory.floor = s.floor;
    }

    void play() {
        begin();
        const Settings &s = set_;
        blind_ = rng_.once_in(12) ? ~0ull : rng_.below(4);
        for (int rank = 0; rank < kRanks; ++rank) change_memory(rank);
        const u32 bases = rng_.within(1, 4);
        if (s.shown) for (u32 at = 0; at < s.shots; ++at) shots_.push_back(some_shot());
        for (u32 at = 0; at < bases; ++at) {
            Request base;
            base.prompt = some_tokens(s.longest);
            if (s.shown) add_pictures(base, rng_.within(0, 4));
            bases_.push_back(base);
        }
        hurry_ = rng_.within(1, 12);
        calm_ = rng_.once_in(4) ? 25 : rng_.within(200, 4000);
        const u32 talks[] = {0, 1, 3, 9};
        talk_ = talks[rng_.below(4)];
        twins_ = rng_.below(4);
        // In a crowd many wait for the same long prompt, and whoever runs it is often cancelled.
        crowd_ = (s.kind == 2 && rng_.below(2)) || starved_;
        if (crowd_) { hurry_ = rng_.within(1, 4); calm_ = rng_.within(5, 60); twins_ = 3; }
        // One conversation after another: each request goes on from the answer to the last one, and few come between.
        dialog_ = !crowd_ && s.kind > 0 && rng_.below(2);
        if (dialog_) { hurry_ = 2000; calm_ = rng_.within(500, 10000); twins_ = 0; }
        u64 idle = 0;
        while (true) {
            // Now and then the requests stay away until all is done.
            if (made_ < count_ && ((living_ == 0 && rests_ == 0) || rng_.once_in(hurry_))) {
                const u32 more = !dialog_ && rng_.once_in(crowd_ ? 2 : 6) ? rng_.within(1, 12) : 1;
                for (u32 at = 0; at < more && made_ < count_; ++at) enter(at > 0 && rng_.below(4) < twins_);
            }
            if (living_ > 0 && rng_.once_in(calm_)) cancel();
            const List next = ask_next();
            if (next[0] == 0) {
                if (ended_) check_limits();
                fail_unless(living_ == 0, text("the engine rests, and %u requests are left", living_));
                fail_unless(patches_ == 0, "the engine rests, and has patches of pictures");
                fail_unless(++idle < 5000, "no request can run");
                // It is asked again now and then, to give memory back.
                if (rests_ > 0) { --rests_; now_ += rng_.below(1000000); continue; }
                if (made_ == count_) break;
                rests_ = made_ + 1 >= count_ || rng_.once_in(4) ? rng_.within(1, 12) : 0;
                continue;
            }
            Words from(next);
            from.one();
            const List order = from.list();
            obey(order);
            if (gave_up_) { done(); return; }
            fail_unless(orders_ <= bound_, text("%" PRIu64 " orders, and requests are left", orders_));
        }
        for (const Request &one : all_) fail_unless(!one.entered || one.done, "a request has no end");
        done();
    }

    // By hand: a request, the heir, goes on from the pages of another one, the elder, and some of them are only to be
    // copied for it at the start of the next pass. Before that pass a third one gets the elder's slot, and is cancelled while
    // the drafter works for the pass. So these pages are in no slot any more, and each slab is a single page. Now memory is
    // short, and all slabs go that nobody needs. Then the last request needs so much that they get memory again. If the pages
    // to copy were among them, the copies have nothing to take, no order says so, and the heir would go on from whatever is
    // there. The first request runs all the time.
    //
    // The engine takes the highest slabs first. So if it takes one that is lower than all of the elder's, it came by those.
    void lose_a_page() {
        enum : u32 { kFirst, kLow, kElder, kHeir, kThird, kLast };
        set_ = Settings{};
        Settings &s = set_;
        s.slots = 4; s.longest = 2000; s.pages = 5000;
        s.max_short = 1; s.chunk = 1000; s.min_rows = 640; s.few = 639;
        s.parallel = 640; s.paired = 7168; s.wide = 14336; s.most = 8192;
        s.all = ((5 * s.pages + 1) / 2 + kPage - 1) / kPage + 4 * s.slots;
        s.slab = 1; s.cost = 1; s.line = 4; s.mib = 256; s.words = 60; s.salts = 1;
        begin();
        for (int rank = 0; rank < kRanks; ++rank) change_memory(rank);
        blind_ = 0;
        hurry_ = calm_ = ~0u / 4;
        const auto ask = [&](u32 which, u32 most, List prompt) {
            fail_unless(which == all_.size(), "by hand: another request");
            Request one;
            one.prompt = std::move(prompt);
            one.most = most;
            one.has_stop = false;
            one.stop = 0;
            one.sample = {which + 1, 1, 0};
            one.salt = 0;
            submit(std::move(one));
        };
        const auto next = [&] {
            now_ += 600000;
            const List heard = ask_next();
            fail_unless(heard[0] != 0, "by hand: there is nothing to do");
            Words from(heard);
            from.one();
            return from.list();
        };
        // Whether a message has an order of this kind, and if it isn't `kAbsent`, one that names this slot.
        const auto has = [](const List &order, u32 kind, u32 slot = kAbsent) {
            for (const List &one : in_a_row(order)) {
                if (one[0] == kind && (slot == kAbsent || std::count(one.begin() + 3, one.end(), slot) > 0)) return true;
            }
            return false;
        };
        for (const u32 which : {kFirst, kLow}) {
            ask(which, 100, some_tokens(100));
            while (all_[which].given.size() < 3) obey(next());
        }
        const List prompt = some_tokens(300);
        ask(kElder, 1, prompt);
        while (!all_[kElder].done) obey(next());
        const u32 slot = std::find(in_slots_.begin(), in_slots_.end(), all_[kElder].sample[0]) - in_slots_.begin();
        fail_unless(slot < kSlots, "by hand: the elder has no slot any more");
        const List pages = ring_.ranks[0].pages_of(slot);
        fail_unless(!pages.empty(), "by hand: the elder had no pages");
        const u32 lowest = *std::min_element(pages.begin(), pages.end());
        // The heir's first token comes from the elder's checkpoint. Then its slot begins, and that of the third.
        ask(kHeir, 20, prompt);
        while (all_[kHeir].given.empty()) obey(next());
        ask(kThird, 20, some_tokens(700));
        bool emptied = false, passed = false;
        List order = next();
        for (; !has(order, kRun); order = next()) {
            emptied |= has(order, kReset, slot);
            if (emptied && has(order, kDraft) && !all_[kThird].cancelled) {
                for (const u32 which : {kLow, kThird}) drop(which);
                // From now on the engine hears that no memory is free.
                blind_ = ~0ull;
            }
            if (order[0] == kUnmap && all_[kThird].cancelled && !passed) {
                passed = *std::min_element(order.begin() + 2, order.end()) < lowest;
                if (passed) ask(kLast, 20, some_tokens(1500));
            }
            obey(order);
        }
        fail_unless(passed, "by hand: the slabs of the elder's pages were not looked at before the pass");
        const u64 copies = ring_.ranks[0].copies;
        obey(order);
        fail_unless(ring_.ranks[0].copies > copies, "by hand: nothing had to be copied");
        while (living_ > 0) obey(next());
    }

    // Whether the request for which something was broken has all its tokens.
    bool hurt_whole() {
        if (breaker_->slot == kSlots && breaker_->page == ~0u && breaker_->who == 0) return true;
        const u32 who = breaker_->who;
        return who > 0 && who <= all_.size() && (request(who).end == 1 || request(who).end == 2);
    }
    // All tokens are right anyway. A row agreed with a wrong draft, the grammar refuses what the row wants, and the draft
    // is the best token that may come. Or two rows got each other's token, and both drew again, since neither may have it.
    bool is_meant() {
        const auto [one, other] = breaker_->swapped;
        const auto looked_at = [&](u32 who) { return who > 0 && (request(who).held || request(who).filter); };
        return breaker_->kind == "draft" ? hurt_whole() && request(breaker_->who).held : looked_at(one) && looked_at(other);
    }

private:
    Rng rng_;
    u64 seed_;
    u32 count_;
    Settings set_;
    Program engine_;
    Breaker *breaker_;
    Ring ring_;
    std::unique_ptr<Apart> apart_;
    Counts &counts_;
    std::vector<Request> bases_;
    std::vector<Shot> shots_;
    Letters letters_;
    bool no_look_ = false;  // whether the movers had no memory for the last picture
    std::set<u32> claimed_; // the pictures that get a place with the orders that come with the news
    std::vector<Request> all_;
    std::map<u64, u32> ids_;
    std::array<u32, kSlots> in_slots_{};
    std::array<u64, kSlots> begun_{}, ran_{};  // after how many orders each slot began anew, and ran last
    std::array<u64, kSlots> parked_{};         // after how many orders the request in a slot ended, or 0
    std::map<u32, std::pair<u32, u64>> links_; // the slot whose pages a slot has, and when that one was parked
    bool ended_ = false;                       // whether one has since the limits were looked at
    std::map<u32, u32> kept_by_;       // the request that made each checkpoint
    std::map<u32, u32> restored_;      // the request whose checkpoint a slot has, until its first pass
    u32 made_ = 0, living_ = 0;
    // How seldom requests come and are cancelled, and how often one goes on from an earlier one, or comes together with
    // others that begin like it.
    u32 hurry_ = 1, calm_ = 1, talk_ = 0, twins_ = 0;
    bool crowd_ = false, dialog_ = false, starved_ = false;
    u32 prompted_ = 0;  // the request that last ran a part of its prompt
    bool known_ = true;  // whether the engine was told so the last time
    u64 blind_ = 0;     // for how many orders nobody knows how much memory there is
    bool gave_up_ = false;  // whether the mover's answer was of another kind, and the engine has ended
    u32 rests_ = 0;     // how often the engine is asked again before the next request
    u32 full_ = 0;      // how often a rank had no memory
    u64 ran_last_ = 0;  // the order that was the last pass
    u64 patches_ = 0;   // the bytes of the patches that the engine still has
    u64 now_ = 1000000, orders_ = 0, bound_ = 100;
    // What the movers were told of each slot's tokens that run later, by where these begin, and how far its last chunk
    // came. Also the slot of the last guess which prompt is next.
    std::map<u32, std::map<u32, List>> ahead_;
    std::map<u32, std::pair<u32, u32>> chunks_;
    std::map<u32, u32> chunk_rows_;  // how many rows that one had
    u32 guess_ = kSlots;
    bool slow_;           // whether slabs take long to get memory and to lose it
    bool late_;           // whether memory often takes so long that a rank gives up
    u64 spent_ = 0, refused_at_ = 0, rests_until_ = 0;  // see `pace`, in milliseconds
    u32 between_ = 0;     // orders since the last pass, or since nobody ran
    bool lost_ = false;   // whether slabs have lost their memory since then

    List some_tokens(u32 count) {
        List made(count);
        const u32 kinds = rng_.once_in(3) ? 2 : kImage;
        for (u32 &token : made) token = rng_.below(kinds);
        return made;
    }

    // ---- Schemas

    static List bytes_of(const std::string &text) {
        List all;
        for (unsigned char one : text) all.push_back(one);
        return all;
    }
    // Tokens with some bytes, most of them among those that the model likes. Now and then one is missing.
    void some_letters() {
        static const char *single = "\"{}[],:-.0123456789 \nabceEtrufalsn+\xc3\xa9";
        static const std::vector<std::string> more = {"true", "false", "null", "{\"", "\"}", "\":", "\",\"", "[]", "{}", "ab",
            "\"ab\"", "\"a", ", ", "]]", "12", "00", "-1", "ca", "        ", "\xc3\xa9", "a\xc3", "\xa9\"", "tr", "ue",
            "\":\"", "}]", "1,", "\"", "a", "[[", "},{", "true,", "\\", "\t", "nullx", "1.5", "e3", "[\"ab\",\"abc\"]",
            "\\u", "\\ud8", "dc", "DBF", "00e9"};
        const u32 sizes[] = {kVocabulary, kVocabulary, rng_.within(150, 5000)};
        Letters &all = letters_;
        all.size = sizes[rng_.below(3)];
        const auto place = [&] {
            while (true) {
                const u32 token = rng_.below(10) < 8 ? rng_.below(100) : rng_.below(5) ? rng_.below(all.size) : all.size - 1;
                if (token != kImage && token != all.end && token != all.until && !all.words.count(token)) return token;
            }
        };
        all.end = all.until = ~0u;
        all.end = place();
        all.until = place();
        const u32 lacks = rng_.once_in(3) ? rng_.within(2, 12) : 0;
        for (const char *one = single; *one; ++one) if (!lacks || !rng_.once_in(lacks)) all.words[place()] = std::string(1, *one);
        for (const std::string &one : more) if (rng_.below(3)) all.words[place()] = one;
        // Nobody asks what these mean.
        if (rng_.once_in(3)) all.words[all.end] = "a";
        if (rng_.once_in(3)) all.words[all.until] = "{";
        List free(kMaskWords);
        for (u32 token = 0; token < all.size; ++token) if (all.is_free(token)) free[token / 32] |= 1u << token % 32;
        all.free = std::move(free);
    }
    Form some_form(u32 depth) {
        static const std::vector<std::string> words = {"\"ab\"", "\"a\"", "\"abc\"", "\"\"", "true", "false", "null", "1", "12",
            "-3", "\"\xc3\xa9\"", "0.5"}, names = {"a", "ab", "b", "\xc3\xa9", "t"};
        const auto some = [&](const std::vector<std::string> &of, u32 most) {
            std::vector<std::string> all;
            const u32 count = rng_.within(1, most);
            while (all.size() < count) {
                const std::string &one = of[rng_.below(of.size())];
                if (std::find(all.begin(), all.end(), one) == all.end()) all.push_back(one);
            }
            return all;
        };
        Form one;
        const u32 kind = rng_.below(depth > 0 ? 7 : 3);
        one.kind = kind == 0 ? Form::kWords : kind == 1 ? Form::kText : kind == 2 ? Form::kNumber : kind < 5 ? Form::kList
            : Form::kObject;
        one.least = rng_.below(4);
        one.most = one.least + rng_.below(4);
        one.fractions = rng_.below(2);
        if (kind == 0) one.words = some(words, 5);
        if (one.kind == Form::kList) one.parts.push_back(some_form(depth - 1));
        if (one.kind == Form::kObject) one.names = some(names, 4);
        for (size_t at = 0; at < one.names.size(); ++at) {
            one.parts.push_back(some_form(depth - 1));
            one.required.push_back(rng_.below(3) > 0);
        }
        return one;
    }
    // The engine's server asks for the token that ends the text. Others may ask for none, or for another one.
    void hold(Request &one, u32 left) {
        one.held = Held{some_form(rng_.within(0, 3)), std::nullopt, "", false};
        if (rng_.once_in(3)) { one.held->until = rng_.once_in(5) ? rng_.below(letters_.size) : letters_.until; one.held->waits = true; }
        if (one.held->until == letters_.end) one.held->until = letters_.until;
        one.has_stop = !rng_.once_in(20);
        if (!rng_.once_in(20)) one.stop = letters_.end;
        if (one.most > 0 && left > 0) one.most = std::min(left, rng_.once_in(3) ? one.most : rng_.within(1, 80));
    }

    // ---- Pictures

    // Small ones are as likely as large ones, and some have as many rows as another one.
    Shot some_shot() {
        Shot one;
        const u32 most = set_.kind == 0 ? std::min(set_.longest, 60u) : 1024;
        if (!shots_.empty() && rng_.below(2)) {
            const Shot &old = shots_[rng_.below(shots_.size())];
            one.high = old.high;
            one.wide = old.wide;
            // The same with its sides the other way round, or cut into other patches.
            if (rng_.once_in(3)) std::swap(one.high, one.wide);
            else if (rng_.below(2)) one.wide = (one.wide + 2) / 3 * 3 - rng_.below(3);
        } else {
            const u32 rows = std::max(4u, rng_.scaled(most));
            const u32 tall = rng_.once_in(2) ? 1 : rng_.within(1, 6);
            one.high = 3 * tall - (tall > 1 && rng_.below(2) ? 1 : 2);
            one.wide = std::max<u32>(1, rows / tall > 2 ? 3 * (rows / tall - 2) - 2 : 1);
        }
        while (picture_rows(one.high, one.wide) > kPictureRows) (one.high > one.wide ? one.high : one.wide) /= 2;
        one.rows = picture_rows(one.high, one.wide);
        one.key = shots_.size() + 1;
        one.patches.resize(one.high * one.wide * kPatch);
        const u64 seed = rng_();
        for (size_t at = 0; at < one.patches.size(); ++at) one.patches[at] = as_word((float)(mix(seed, at) % 2001) * 0.001f - 1);
        one.hash = picture_hash(one.high, one.wide, one.patches);
        return one;
    }
    u32 end_of(const Placed &one) const { return one.start + shots_[one.shot].rows; }
    void add_pictures(Request &one, u32 count) {
        for (; count > 0; --count) {
            Placed next{0, rng_.below(shots_.size())};
            const u32 rows = shots_[next.shot].rows;
            if (rows > one.prompt.size()) continue;
            next.start = rng_.below(4) ? rng_.within(0, one.prompt.size() - rows)
                : std::min<u32>(one.prompt.size() - rows, rng_.within(0, 4) * set_.chunk);
            bool is_free = one.pictures.size() < kPlaces;
            u32 all = rows;
            for (const Placed &old : one.pictures) {
                is_free &= end_of(next) <= old.start || end_of(old) <= next.start;
                all += shots_[old.shot].rows;
            }
            if (!is_free || all > kPlacedRows) continue;
            one.pictures.push_back(next);
            std::sort(one.pictures.begin(), one.pictures.end(), [](Placed a, Placed b) { return a.start < b.start; });
        }
    }
    // The pictures that the prompt still has as a whole, maybe some others, and their token in all of their rows.
    void show_pictures(Request &one) {
        if (set_.shown == 0) return;
        if (!one.pictures.empty() && rng_.once_in(4)) {
            // Another one takes the place of one, often with as many rows.
            Placed &old = one.pictures[rng_.below(one.pictures.size())];
            std::vector<u32> alike;
            for (u32 at = 0; at < shots_.size(); ++at) if (shots_[at].rows == shots_[old.shot].rows) alike.push_back(at);
            old.shot = rng_.below(4) ? alike[rng_.below(alike.size())] : rng_.below(shots_.size());
        }
        if (!one.pictures.empty() && rng_.once_in(12)) one.pictures.erase(one.pictures.begin() + rng_.below(one.pictures.size()));
        std::vector<Placed> kept;
        for (const Placed &each : one.pictures) {
            if (end_of(each) <= one.prompt.size() && (kept.empty() || end_of(kept.back()) <= each.start)) kept.push_back(each);
        }
        one.pictures = kept;
        if (rng_.once_in(set_.shown)) add_pictures(one, rng_.scaled(6));
        for (const Placed &each : one.pictures) std::fill(one.prompt.begin() + each.start, one.prompt.begin() + end_of(each),
            kImage);
    }
    bool has_picture(const Request &one, u32 row) const {
        for (const Placed &each : one.pictures) if (each.start <= row && row < end_of(each)) return true;
        return false;
    }
    // Whether the chunk with this row has a picture if nothing is reused, and kernels that depend on it.
    bool is_shown(const Request &one, u32 row) const {
        const u32 low = row / set_.chunk * set_.chunk;
        if (set_.chunk <= kLong) return false;
        for (const Placed &each : one.pictures) if (each.start < low + set_.chunk && low < end_of(each)) return true;
        return false;
    }
    // Whether some picture of this request can have no memory, even if all others go that no text has.
    bool no_album(const Request &one) const {
        const Mover &first = ring_.ranks[0];
        // Other requests count on some of these.
        std::set<u64> counted;
        for (const Request &other : all_) if (!other.done) for (u32 at = 0; at < other.pictures.size(); ++at) {
            if (!other.has_patches[at]) counted.insert(shots_[other.pictures[at].shot].hash);
        }
        if (one.pictures.empty() || first.idle_pictures(claimed_, counted) > 0) return false;
        for (const Placed &each : one.pictures) {
            if (no_look_ || (first.rows_shown() + shots_[each.shot].rows) * kRowBytes > kMostHeld) return true;
        }
        return false;
    }

    static constexpr u32 kEdges[] = {0, kImage - 1, kImage + 1, kVocabulary - 1};

    // The number in the seed of a sample says which request it is.
    Request &request(u32 which) {
        fail_unless(which > 0 && which <= all_.size(), "a sample of nobody");
        return all_[which - 1];
    }

    void enter(bool twin = false) {
        const Settings &s = set_;
        Request one;
        const u32 room = std::min(s.longest, s.pages);
        // How it begins: anew, like a text that others begin with too, or like an earlier request, also with its
        // answer.
        if (twin && !all_.empty()) {
            const Request &old = all_.back();
            one.prompt = old.prompt;
            one.pictures = old.pictures;
            one.salt = old.salt;
            // The last tokens differ, or none.
            if (rng_.below(2)) for (u32 back = rng_.scaled(old.prompt.size()); back > 0;
                --back) one.prompt[old.prompt.size() - back] = rng_.below(kImage);
        } else if (dialog_ && !all_.empty() && all_.back().prompt.size() + 200 < room && !rng_.once_in(12)) {
            const Request &old = all_.back();
            one.prompt = old.prompt;
            one.pictures = old.pictures;
            one.prompt.insert(one.prompt.end(), old.given.begin(), old.given.end());
            const List more = some_tokens(rng_.within(1, 100));
            one.prompt.insert(one.prompt.end(), more.begin(), more.end());
            one.salt = old.salt;
        } else if (!all_.empty() && !rng_.once_in(talk_ + 1)) {
            const Request &old = all_[rng_.below(2) ? all_.size() - 1 : rng_.below(all_.size())];
            one.prompt = old.prompt;
            one.pictures = old.pictures;
            one.salt = old.salt;
            if (rng_.below(2)) one.prompt.insert(one.prompt.end(), old.given.begin(), old.given.end());
            if (rng_.once_in(4)) one.prompt.resize(rng_.within(1, one.prompt.size()));
            const u32 kind = rng_.below(4), left = room > one.prompt.size() ? room - one.prompt.size() : 1;
            if (kind > 0) {
                const List more = some_tokens(kind == 1 ? 1 : rng_.scaled(kind == 2 ? std::min(64u, left) : left));
                one.prompt.insert(one.prompt.end(), more.begin(), more.end());
            }
        } else {
            const Request &base = bases_[rng_.below(bases_.size())];
            one.prompt = base.prompt;
            one.pictures = base.pictures;
            // How much of the base stays, and how long it is in all.
            const u32 length = !crowd_ && rng_.below(5) >= 2 * s.kind ? rng_.scaled(room) : rng_.within(room / 2, room),
                same = rng_.within(0, length);
            one.prompt.resize(length);
            if (rng_.below(2)) { const List more = some_tokens(length - same);
                std::copy(more.begin(), more.end(), one.prompt.begin() + same); }
        }
        if (one.prompt.size() >= room && !rng_.once_in(20)) one.prompt.resize(rng_.within(1, room - 1));
        const u32 left = one.prompt.size() < room ? room - one.prompt.size() : 0;
        one.most = left == 0 || rng_.once_in(40) ? rng_.scaled(room) : rng_.once_in(3) ? 1
            : rng_.within(1, std::min(left, rng_.once_in(10) ? left : 40));
        // At the edges: exactly as many tokens as there is room for, and the first and the last ones that the model has.
        if (room > 1 && rng_.once_in(8)) {
            one.most = rng_.within(1, std::min(room - 1, 40u));
            const u32 had = one.prompt.size();
            one.prompt.resize(room - one.most);
            for (u32 at = had; at < one.prompt.size(); ++at) one.prompt[at] = rng_.below(kImage);
            ++counts_.brims;
        }
        if (rng_.once_in(8)) for (u32 &token : one.prompt) if (rng_.once_in(3)) token = kEdges[rng_.below(4)];
        if (rng_.once_in(100)) one.most = 0;
        if (rng_.once_in(100)) one.prompt.clear();
        if (!one.prompt.empty()
            && rng_.once_in(100)) one.prompt[rng_.below(one.prompt.size())] = kVocabulary + rng_.below(3);
        one.has_stop = rng_.below(2);
        one.stop = rng_.below(rng_.below(2) ? s.words : 200);
        one.sample = {(u32)all_.size() + 1, (u32)rng_(), 0};
        if (rng_.below(2)) {
            one.sample[2] = as_word(0.7f);
            // Those without one may have branches.
            static const float parts[] = {1.0f, 0.9f, 0.5f, 1e-30f};
            if (rng_.below(2)) one.filter = Filter{as_word(parts[rng_.below(4)]), rng_.below(50), as_word(rng_.below(3) * 0.05f)};
        }
        if (one.salt == 0 || rng_.once_in(5)) one.salt = rng_.below(s.salts) * 0x100000001ull;
        if (s.forms && rng_.once_in(s.forms)) hold(one, left);
        ++made_;
        show_pictures(one);
        // What a request goes on from may have the token of an image's rows. Nobody may send it elsewhere, but most should
        // run.
        if (!rng_.once_in(10)) {
            for (u32 at = 0; at < one.prompt.size(); ++at) if (one.prompt[at] == kImage && !has_picture(one, at)) one.prompt[at] = 3;
        }
        submit(std::move(one));
    }

    void submit(Request one) {
        const Settings &s = set_;
        const u32 room = std::min(s.longest, s.pages);
        // These could never run.
        bool possible = !one.prompt.empty() && one.most > 0 && one.prompt.size() + one.most <= room;
        for (u32 at = 0; at < one.prompt.size(); ++at) possible &= one.prompt[at] < kVocabulary
            && (one.prompt[at] == kImage) == has_picture(one, at);
        // Now and then one of them is wrong. Many come without patches first, as `door` sends them.
        const u32 wrong = !one.pictures.empty() && rng_.once_in(30) ? rng_.below(one.pictures.size()) : ~0u;
        possible &= wrong == ~0u;
        const u32 how = wrong == ~0u ? 0 : rng_.within(1, 6);
        one.has_patches.assign(one.pictures.size(), wrong != ~0u || rng_.once_in(3));
        const auto ask = [&] {
            List event{0, one.most, one.has_stop, one.has_stop ? one.stop : 0};
            event.insert(event.end(), one.sample.begin(), one.sample.end());
            const Filter filter = one.filter.value_or(Filter{});
            event.push_back(one.filter.has_value());
            event.insert(event.end(), filter.begin(), filter.end());
            event.push_back((u32)one.salt);
            event.push_back(one.salt >> 32);
            put(event, one.prompt);
            event.push_back(one.pictures.size());
            for (u32 at = 0; at < one.pictures.size(); ++at) {
                const Shot &shot = shots_[one.pictures[at].shot];
                const u32 is = at == wrong ? how : 0;
                List patches = one.has_patches[at] ? shot.patches : List{};
                if (is == 1) patches[rng_.below(patches.size())] = 0x7f800000 | rng_.below(2);
                if (is == 2) patches.pop_back();
                event.insert(event.end(), {is == 3 ? (u32)one.prompt.size() : one.pictures[at].start,
                    is == 4 ? shot.rows - 1 : shot.rows, is == 5 ? 0 : shot.high, is == 6 ? kSide + 1 : shot.wide,
                    shot.key});
                put(event, patches);
            }
            event.push_back(one.held.has_value());
            if (one.held) {
                event.insert(event.end(), {one.held->until.has_value(), one.held->until.value_or(0)});
                put(event, bytes_of(one.held->form.schema()));
            }
            engine_.send(event);
            return engine_.receive();
        };
        List heard = ask();
        if (heard.at(0) == 8) {
            const List lacks(heard.begin() + 2, heard.begin() + 2 + heard.at(1));
            fail_unless(!lacks.empty(), "it lacks patches of no picture");
            std::set<u32> keys;
            for (u32 at = 0; at < one.pictures.size(); ++at) {
                if (std::find(lacks.begin(), lacks.end(), at) == lacks.end()) continue;
                fail_unless(!one.has_patches[at], text("it lacks patches of picture %u, and has them", at));
                fail_unless(keys.insert(one.pictures[at].shot).second,
                    text("it needs the patches of picture %u twice", at));
                one.has_patches[at] = true;
            }
            fail_unless(keys.size() == lacks.size() && std::is_sorted(lacks.begin(), lacks.end()),
                "it lacks patches of a picture that the request hasn't");
            counts_.lacks += lacks.size();
            news(heard, 2 + lacks.size());
            heard = ask();
            fail_unless(heard.at(0) != 8, "it lacks patches a second time, and nothing happened meanwhile");
        }
        if (heard.at(0) == 7) {
            // `tests/drive_run` says what the other rows are that count.
            u64 rows = 0, others = 0;
            for (const Placed &each : one.pictures) rows += shots_[each.shot].rows;
            for (const Request &other : all_) {
                if (!other.done) for (const Placed &each : other.pictures) others += shots_[each.shot].rows;
            }
            fail_unless(rows + others > kPlacedRows, text("a request with %" PRIu64 " rows of pictures has no room, "
                "and others have %" PRIu64, rows, others));
            ++counts_.crowded;
            news(heard, 1);
            return;
        }
        for (const bool has : one.has_patches) counts_.saved += !has;
        const bool taken = heard.at(0) == 1;
        fail_unless(heard.at(0) != 9, "the schema isn't one: " + (one.held ? one.held->form.schema() : ""));
        if (loud && one.held) printf("its answer follows %s%s\n", one.held->form.schema().c_str(),
            one.held->until ? (" after token " + std::to_string(*one.held->until)).c_str() : "");
        if (loud) printf("request %zu: %zu tokens and %u more, stop %d, salt %u: %s\n", all_.size() + 1,
            one.prompt.size(), one.most, one.has_stop ? (int)one.stop : -1, (u32)one.salt, taken ? "taken" : "refused");
        fail_unless(taken == possible, taken ? "a request that can never run was taken"
            : text("a request with %zu tokens and %u more was refused", one.prompt.size(), one.most));
        ++counts_.requests;
        counts_.pictured += !one.pictures.empty();
        counts_.unlike += wrong != ~0u;
        for (u32 at = 0; at < one.prompt.size(); ++at) if (one.prompt[at] == kImage && !has_picture(one, at)) {
            ++counts_.unfit;
            break;
        }
        if (!taken) { ++counts_.refused; news(heard, 1); return; }
        compute(one, shots_, s.words, s.image, letters_);
        counts_.held += one.held.has_value();
        counts_.filtered += one.filter.has_value();
        one.entered = true;
        one.id = heard.at(1) | (u64)heard.at(2) << 32;
        fail_unless(ids_.emplace(one.id, all_.size() + 1).second, "two requests with a number");
        // Each turn makes a token of each request or a chunk, and what comes before a request's first turn has a bound
        // too.
        const u64 least = std::max(1u, std::min(s.chunk, 512u));
        bound_ += 40 + 6 * (one.most + one.prompt.size() / least) + 12 * one.pictures.size();
        one.alone = living_ == 0;
        for (Request &other : all_) other.alone &= other.done;
        all_.push_back(one);
        ++living_;
        news(heard, 3);
    }

    void cancel() {
        std::vector<u32> left;
        for (u32 at = 0; at < all_.size(); ++at) if (!all_[at].done && !all_[at].cancelled) left.push_back(at);
        if (!all_.empty() && rng_.once_in(10)) {
            // Somebody goes away whose request has ended already, or was cancelled before.
            const Request &old = all_[rng_.below(all_.size())];
            if (old.done || old.cancelled) {
                engine_.send({1, (u32)old.id, (u32)(old.id >> 32)});
                news(engine_.receive(), 0);
            }
        }
        if (left.empty()) return;
        u32 which = left[rng_.once_in(2) ? left.size() - 1 : rng_.below(left.size())];
        if (prompted_ && rng_.below(2) && !request(prompted_).done
            && !request(prompted_).cancelled) which = prompted_ - 1;
        drop(which);
    }

    void drop(u32 which) {
        Request &one = all_[which];
        if (loud) printf("request %u isn't wanted any more\n", one.sample[0]);
        one.cancelled = true;
        one.unwanted = orders_;
        engine_.send({1, (u32)one.id, (u32)(one.id >> 32)});
        news(engine_.receive(), 0);
    }

    List ask_next() {
        now_ += rng_.scaled(20000);
        const u32 slack = rng_.once_in(3) ? 0 : rng_.scaled(300000);
        if (set_.weather == 2 && rng_.once_in(20)) change_memory(rng_.below(kRanks));
        const u64 free = blind_ > 0 ? 0 : ring_.least();
        known_ = blind_ == 0;
        if (blind_ > 0 && blind_ != ~0ull) --blind_;
        engine_.send({2, (u32)now_, (u32)(now_ >> 32), slack, rng_.below(2), (u32)free, (u32)(free >> 32)});
        const List heard = engine_.receive();
        if (heard.at(0) == 2) throw Failure{text("the engine gives up because of its fault %u", heard.at(1))};
        // The engine has decided on these orders before it says what became of the requests.
        if (heard[0] != 0) for (const List &one : row_of(List(heard.begin() + 2, heard.begin() + 2 + heard.at(1)))) {
            if (one[0] == kPlace) claimed_.insert(one.at(4));
        }
        news(heard, heard[0] == 0 ? 1 : 2 + heard.at(1));
        claimed_.clear();
        return heard;
    }

    static std::vector<List> row_of(const List &given) {
        try { return in_a_row(given); } catch (const Refused &refused) { throw Failure{"the movers refuse a row: " + refused.why}; }
    }

    // The processes get what the engine gave, also if that is a row.
    void processes(const List &order, const List &answer) {
        if (order[0] == kRow) ring_.given.assign(1, {(1 << kRanks) - 1, order});
        if (apart_) for (const auto &[ranks, one] : ring_.given) {
            const List other = ranks ? apart_->obey(ranks, one) : answer;
            fail_unless(other == answer || ring_.given.size() > 1, "the processes answer something else");
        }
    }

    // A rank's memory is enough for all slabs, or always for some of them, or it comes and goes. Whether a picture of
    // this request came without patches since others had it, and the movers don't have it any more.
    bool has_lost(const Request &one) const {
        for (u32 at = 0; at < one.pictures.size(); ++at) {
            const Shot &shot = shots_[one.pictures[at].shot];
            bool is_there = ring_.ranks[0].holds(shot.hash);
            for (u32 other = 0; other < one.pictures.size(); ++other) {
                is_there |= one.has_patches[other] && one.pictures[other].shot == one.pictures[at].shot;
            }
            if (!is_there) return true;
        }
        return false;
    }

    void change_memory(int rank) {
        const u64 all = (set_.all + set_.slab - 1) / set_.slab, spare = set_.floor + rng_.below(3000);
        ring_.memory.have[rank] = set_.weather == 0 ? 2048 + spare + all * set_.cost
            : spare + rng_.below(all + 1) * set_.cost + (set_.weather == 1 && rng_.below(2) ? 1024 : 0);
    }

    // How the engine has to deal with memory that takes long to come. Tries that some rank refuses may take 2 s together,
    // since slabs got memory last. Then one more is allowed, and after it none for 30 s.
    void pace(bool got, u64 took) {
        const u64 now = now_ / 1000;
        if (got) { spent_ = 0; return; }
        if (now - took >= refused_at_ + 30000) spent_ = 0;
        if (spent_ >= 2000) { rests_until_ = now + 30000; ++counts_.rests; }
        spent_ += took;
        refused_at_ = now;
        counts_.slowest = std::max(counts_.slowest, spent_);
    }

    // The pages of a source for a prompt and all that a request may get.
    static u32 pages_for(u32 tokens, int source) {
        return ((halves(source) ? tokens / 2 : tokens) + kPage - 1) / kPage;
    }

    // Nobody can have memory for this request, even if all others were gone.
    void check_refused(const Request &one, u32 which) {
        const Mover &first = ring_.ranks[0];
        u32 pages = 0;
        u64 left = ring_.least() > set_.floor ? (ring_.least() - set_.floor) / set_.cost : 0;
        // When refused tries have taken too long, no slab gets memory for a while.
        if (now_ / 1000 < rests_until_) left = 0;
        for (u32 slab = 0; slab * set_.slab < set_.all; ++slab) {
            if (!first.has(slab) && left == 0) continue;
            if (!first.has(slab)) --left;
            pages += std::min(set_.slab, set_.all - slab * set_.slab);
        }
        u32 needs = 0;
        for (int source = 0; source < kSources; ++source) needs += pages_for(one.prompt.size() + one.most, source);
        fail_unless(known_ ? pages < needs : full_ > 0,
            text("request %u is refused, although it needs %u pages and "
            "could have %u", which, needs, pages));
        for (const Request &other : all_) fail_unless(&other == &one || other.done || other.ran == 0,
            text("request %u is refused, although request %u runs", which, other.sample[0]));
    }

    // Tokens that run later, so that the movers read what they look up. The three before them are there too.
    void hear_ahead(u32 slot, u32 from, const List &tokens) {
        const bool first = from == 0;
        // The other order of this kind says which tokens a slot has already.
        if (tokens.size() <= 3) return;
        const u32 at = first ? 0 : from + 3, count = tokens.size() - (first ? 0 : 3);
        fail_unless(count >= 128 && count <= set_.chunk, text("slot %u gets %u tokens ahead", slot, count));
        fail_unless(first || !ahead_[slot].count(at), text("slot %u gets the tokens from %u on ahead twice", slot, at));
        ahead_[slot][at] = first ? tokens : List(tokens.begin() + 3, tokens.end());
        if (first) guess_ = slot;
        ++(first ? counts_.guessed : counts_.told);
    }

    // Were the movers told of this chunk before it ran?
    void check_ahead(const Seen &seen, u32 which) {
        const Part &part = seen.part;
        const u32 whole = request(which).prompt.size(), end = part.from + part.tokens.size();
        if (part.from >= whole) return;
        const auto last = chunks_.find(part.slot);
        const bool goes_on = last != chunks_.end() && last->second == std::pair(which, part.from);
        std::map<u32, List> &told = ahead_[part.slot];
        const bool is_there = told.count(part.from);
        // A row looks up something for the three tokens before it too. After a chunk of fewer rows some of these have run
        // before it, and an order with such tokens would say what the slot has.
        const bool is_near = chunk_rows_[part.slot] < 3;
        fail_unless(!goes_on || is_there || is_near || whole <= set_.shorts || std::min(whole - part.from, set_.chunk) < 128,
            text("request %u goes on at %u, and the movers weren't told", which, part.from));
        if (is_there) {
            const List &tokens = told[part.from];
            fail_unless(tokens.size() >= part.tokens.size() && std::equal(part.tokens.begin(), part.tokens.end(),
                tokens.begin()), text("the movers were told of other tokens of request %u at %u", which, part.from));
            (part.from > 0 ? counts_.told_rows : counts_.guessed_rows) += part.tokens.size();
        }
        if (guess_ != kSlots && whole > set_.shorts && part.from == 0) {
            counts_.wrong += guess_ != part.slot;
            guess_ = kSlots;
        }
        told.erase(told.begin(), told.upper_bound(part.from));
        chunks_[part.slot] = {which, end};
        chunk_rows_[part.slot] = part.tokens.size();
    }

    void begin_slot(u32 slot) {
        ahead_.erase(slot);
        chunks_.erase(slot);
        begun_[slot] = orders_;
        parked_[slot] = 0;
        links_.erase(slot);
    }

    // The slot whose pages a new one has, if there can be no doubt about it and that one was parked then.
    void link(u32 slot) {
        if (links_.count(slot)) return;  // it got a checkpoint of another one
        const Mover &first = ring_.ranks[0];
        const auto was_parked = [&](u32 other) { return parked_[other] > 0 && parked_[other] <= begun_[slot]; };
        u32 donor = kSlots, many = 0;
        for (u32 other = 0; other < kSlots; ++other) {
            if (other == slot || first.first_page(other) != first.first_page(slot)) continue;
            ++many;
            donor = other;
        }
        if (many == 1 && was_parked(donor)) links_[slot] = {donor, parked_[donor]};
    }

    // How many parked slots with a checkpoint belong together at most. Two do if one of them was parked when the other
    // one got its pages, and hasn't been used since. Requests that ran together aren't one conversation, in the C++
    // too.
    u32 longest_line(const List &kept) const {
        std::map<u32, u32> names;
        for (u32 slot : kept) if (parked_[slot]) names[slot] = slot;
        for (bool more = true; more;) {
            more = false;
            for (const auto &[slot, link] : links_) {
                if (!names.count(slot) || !names.count(link.first) || parked_[link.first] != link.second) continue;
                const u32 least = std::min(names[slot], names[link.first]);
                more |= names[slot] != least || names[link.first] != least;
                names[slot] = names[link.first] = least;
            }
        }
        std::map<u32, u32> sizes;
        u32 most = 0;
        for (const auto &[slot, name] : names) most = std::max(most, ++sizes[name]);
        return most;
    }

    // What was parked as too many has been emptied by now, and nothing new has begun.
    void check_limits() {
        const List kept = ring_.ranks[0].kept();
        const u32 line = longest_line(kept), room = std::max(set_.mib, 16u) * 1048576ull / 5689356;
        u32 parked = 0;
        for (u32 slot : kept) parked += parked_[slot] > 0;
        fail_unless(set_.line == 0 || line <= set_.line, text("%u parked slots of a conversation have checkpoints, and "
            "%u may", line, set_.line));
        // The slot that was parked last stays, and so do those that run.
        fail_unless(kept.size() <= room || parked <= 1, text("%zu checkpoints, %u of them of parked slots, and there "
            "may be %u", kept.size(), parked, room));
        counts_.line = std::max<u64>(counts_.line, line);
        counts_.most_kept = std::max<u64>(counts_.most_kept, kept.size());
        ++counts_.limits;
        ended_ = false;
    }

    // Carries out what the engine gave, and tells it the answer.
    void obey(const List &given) {
        const std::vector<List> alone = row_of(given);
        if (alone.size() > 1) {
            ++counts_.joined;
            counts_.in_rows += alone.size();
            counts_.longest = std::max<u64>(counts_.longest, alone.size());
            if (loud) printf(" %zu in a row\n", alone.size());
        }
        for (size_t at = 0; at + 1 < alone.size(); ++at) {
            before(alone[at]);
            fail_unless(ring_.obey(alone[at])[0] == kDone, text("the answer to order %u in a row is lost", alone[at][0]));
            if (alone[at][0] == kDrop) no_look_ = false;
        }
        const List &order = alone.back();
        before(order);
        const bool is_late = ring_.memory.late > 0;
        List answer = ring_.obey(order);
        processes(given, answer);
        after(order, answer, is_late);
    }

    // What has to be so before each order, and what is known of the requests from then on.
    void before(const List &order) {
        ++orders_;
        if (loud) show(order);
        if (order[0] == kRun) { count_writers(order); ran_last_ = orders_; }
        // Whoever runs gets on, however often others ask for memory in vain.
        bool runs = false;
        for (const Request &one : all_) runs |= one.ran > 0 && !one.done;
        if (order[0] == kRun || !runs) { between_ = 0; lost_ = false; }
        else {
            counts_.between = std::max<u64>(counts_.between, ++between_);
            fail_unless(order[0] != kUnmap || !lost_, "slabs lose their memory twice, and no pass comes between");
            lost_ |= order[0] == kUnmap;
        }
        if (order[0] == kAhead) hear_ahead(order[2], order[3], List(order.begin() + 5, order.end()));
        // The drafts of the last pass are cut off first.
        if (ended_ && order[0] != kKeep && order[0] != kForget && order[0] != kCut && order[0] != kJoin) check_limits();
        if (order[0] == kBranchOff) for (u32 at = 5; at < order.size(); at += 3) {
            // Nobody has the slot, and what it had goes.
            for (const Request &one : all_) fail_unless(one.done || one.ran == 0 || in_slots_[order[at]] != one.sample[0],
                text("slot %u becomes a branch, and request %u has it", order[at], one.sample[0]));
            begin_slot(order[at]);
            in_slots_[order[at]] = 0;
            restored_.erase(order[at]);
        }
        if (order[0] == kJoin) check_join(order);
        counts_.follows += order[0] == kFollow;
        counts_.experts += order[0] == kExperts;
        if (order[0] == kReset) for (u32 at = 3; at < order.size(); ++at) begin_slot(order[at]);
        if (order[0] == kRestore || order[0] == kReplay) begin_slot(order[2]);
        if (order[0] == kKeep) kept_by_[order[4]] = restored_.count(order[2]) ? restored_[order[2]]
            : in_slots_[order[2]];
        if (order[0] == kRestore && kept_by_.count(order[4])) restored_[order[2]] = kept_by_[order[4]];
        if (order[0] == kRestore && order[4] != order[2] && parked_[order[4]]) links_[order[2]] = {order[4],
            parked_[order[4]]};
        if (order[0] == kReset) for (u32 at = 3; at < order.size(); ++at) restored_.erase(order[at]);
        if (order[0] == kChoose && kept_by_.count(order[3])) take_from(order[5], kept_by_[order[3]], orders_);
        // No pass comes before this token.
        if (order[0] == kChoose) request(order[5]).right = order[4] + 1;
        if (order[0] == kMap) {
            fail_unless(now_ / 1000 >= rests_until_, "slabs should get memory, although that took too long just now");
            if (late_ && rng_.below(2)) ring_.memory.late = rng_.within(1, (1 << kRanks) - 1);
        }
    }

    // What the last order of a message is answered.
    void after(const List &order, List &answer, bool is_late) {
        if (order[0] == kDraft || order[0] == kFollow) spoil(answer);
        full_ += answer[0] == kFull;
        if (loud && answer[0] == kFull) printf("   no memory: some rank has %" PRIu64 " MiB\n", ring_.least());
        if (order[0] == kLook) { no_look_ = answer[0] == kFull; counts_.no_look += no_look_; }
        if (order[0] == kDrop) no_look_ = false;
        if (order[0] == kMap) { ++(answer[0] == kFull ? counts_.full : counts_.maps); }
        if (order[0] == kUnmap) ++counts_.unmaps;
        if (loud && answer[0] == kTokens && answer[2] > 0) {
            printf("   tokens");
            for (size_t at = 3; at < answer.size(); ++at) printf(" %d", (int)answer[at]);
            printf("\n");
        }
        // The clients don't wait for the movers.
        if (made_ < count_ && rng_.once_in(3 * hurry_)) enter();
        if (living_ > 0 && rng_.once_in(calm_)) { cancel(); ++counts_.during; }
        u32 us = rng_.scaled(rng_.below(2) ? 50000 : 2000000);
        if (slow_ && (order[0] == kMap || order[0] == kUnmap)) us = 2000000;
        if (order[0] == kMap) us = us / 1000 * 1000;
        // A mover gives up on slow memory after 5 s. A rank that refuses sooner has too little.
        if (is_late) us = 1000 * rng_.within(5000, 9000);
        now_ += us;
        if (order[0] == kMap) {
            pace(answer[0] != kFull, us / 1000);
            counts_.late_ones += is_late;
            if (loud) printf("   that took %u ms until %" PRIu64 "\n", us / 1000, now_ / 1000);
        }
        List event{3, us};
        put(event, answer);
        engine_.send(event);
        const List heard = engine_.receive();
        if ((order[0] == kDraft || order[0] == kFollow) && answer[0] != kDrafts) {
            // Fault 2 is about an answer.
            fail_unless(heard.at(0) == 2 && heard.at(1) == 2, "the engine goes on without an answer about drafts");
            gave_up_ = true;
            ++counts_.broken;
            return;
        }
        if (heard.at(0) == 2) throw Failure{text("the engine gives up after an answer because of its fault %u",
            heard.at(1))};
        news(heard, 1);
    }

    // Now and then the answer about drafts isn't as long as it should be. The engine goes on without drafts then. And
    // if it is no such answer at all, the engine has to end.
    void spoil(List &answer) {
        ++counts_.asked;
        if (loud) show_drafts(answer);
        if (set_.odd == 0 || !rng_.once_in(set_.odd)) return;
        ++counts_.odd;
        if (rng_.once_in(300)) { answer = rng_.below(2) ? message(kDone, {}) : message(kTokens, {1, 0}); return; }
        std::array<List, 5> lists;
        Words from(answer);
        from.at = 2;
        for (List &list : lists) list = from.list();
        List &one = lists[rng_.below(5)];
        // The two last lists have two words for each choice, and these are tokens or none in turn.
        const u32 kind = rng_.below(4);
        if (kind == 0) one.clear();
        else if (kind == 1 && one.size() >= 2) one.resize(one.size() - 2);
        else if (kind == 2) one.insert(one.end(), {0, 0});
        else for (List &list : lists) list.clear();
        List words;
        for (const List &list : lists) put(words, list);
        answer = message(kDrafts, words);
    }

    static void show_drafts(const List &answer) {
        printf("   drafts");
        for (u32 at = 0; at < answer.at(2); ++at) printf(" %d", (int)answer[3 + at]);
        printf("\n");
    }

    // What the requests got.
    void news(const List &heard, size_t at) {
        Words from(heard);
        from.at = at;
        const bool begins = from.one() != 0;
        const u32 patches = from.one();
        const u64 waiting = patches_ = patches | (u64)from.one() << 32;
        bool is_first = false;
        for (u32 left = from.one(); left > 0; --left) {
            const u32 low = from.one();
            const u64 id = low | (u64)from.one() << 32;
            const u32 end = from.one(), cached = from.one();
            const List tokens = from.list();
            fail_unless(ids_.count(id), "news of a request that nobody knows");
            const u32 which = ids_[id];
            Request &one = request(which);
            fail_unless(!one.done, text("news of request %u after its end", which));
            if (one.given.empty() && !tokens.empty()) is_first = true;
            for (u32 token : tokens) {
                const size_t place = one.given.size();
                fail_unless(place < one.wanted.size(), text("request %u gets more than %zu tokens", which, place));
                fail_unless(one.wanted[place] == token, text("request %u gets token %u at %zu, and should get %u",
                    which, token, place, one.wanted[place]));
                one.given.push_back(token);
                counts_.images += token == kImage;
            }
            counts_.tokens += tokens.size();
            if (one.held) counts_.held_tokens += tokens.size();
            if (end == 0 || end == 1 || end == 2 || end == 5 || end == 6) fail_unless(one.ran + cached == one.prompt.size(),
                text("request %u has %zu tokens, %u of them ran, and %u are said not to", which, one.prompt.size(),
                one.ran, cached));
            if (end == 0) continue;
            if (loud) printf("request %u ends with %u after %zu tokens\n", which, end, one.given.size());
            const bool all = one.given.size() == one.wanted.size();
            if (end == 1 || end == 2 || end == 6) fail_unless(all && one.reason == end,
                text("request %u ends with %u after %zu tokens, and should with %u after %zu", which, end,
                one.given.size(), one.reason, one.wanted.size()));
            else if (end == 3) fail_unless(one.cancelled, text("request %u ends as if nobody wanted it", which));
            else if (end == 5) fail_unless(one.bad, text("request %u ends with an error, and all its rows had numbers",
                which));
            else if (end == 7 && has_lost(one)) ++counts_.lost;
            else if (end == 7 && no_album(one)) ++counts_.no_album;
            else if (end == 7) { check_refused(one, which); ++counts_.no_memory; }
            else throw Failure{text("request %u ends with %u", which, end)};
            counts_.held_whole += one.held && end == 1;
            fail_unless(end == 3 || end == 5 || end == 7 || !one.bad,
                text("request %u goes on after a row without numbers", which));
            one.done = true;
            one.over = orders_;
            one.end = end;
            if (end == 5) bar(which);
            for (u32 slot = 0; slot < kSlots; ++slot) {
                if (in_slots_[slot] == which && begun_[slot] <= ran_[slot]) parked_[slot] = orders_;
            }
            if (end == 1 || end == 2) ended_ = true;
            counts_.innocent += end == 5 && !one.struck;
            if (one.cancelled) counts_.late = std::max(counts_.late, orders_ - one.unwanted);
            --living_;
            ++counts_.ends[end];
        }
        from.end();
        // The patches of pictures that the movers don't have yet. Those of a request that has ended go before the next
        // pass.
        u64 most = 0;
        for (const Request &one : all_) {
            if (one.done && one.over < ran_last_) continue;
            for (u32 at = 0; at < one.pictures.size(); ++at) {
                if (one.has_patches[at]) most += 4 * shots_[one.pictures[at].shot].patches.size();
            }
        }
        fail_unless(waiting <= most, text("the engine has %" PRIu64 " bytes of patches, and its requests have %" PRIu64,
            waiting, most));
        fail_unless(begins == is_first, text("the news have %s first token, and the engine says otherwise", is_first ? "a" : "no"));
        counts_.firsts += is_first;
    }

    // A branch that goes on from right tokens is taken, unless nobody wants them any more.
    void check_join(const List &order) {
        const u32 which = in_slots_[order[2]], winner = order[3], kept = order[4];
        const Request &one = request(which);
        ++counts_.forks;
        const bool taken = one.beside != kSlots && !one.bad;
        if (winner == kAbsent) { fail_unless(!taken || one.cancelled, text("nobody takes the right branch of request %u", which)); return; }
        fail_unless(taken && winner == one.beside, text("request %u goes on with the branch in slot %u, which is wrong", which,
            winner));
        ++counts_.wins;
        counts_.won += kept;
    }

    // Compares what the ranks say about a token. That shows more than the token itself, which may be right by chance.
    void hear(u32 which, u32 after, u64 sum, bool bad, u32 slot) {
        Request &one = request(which);
        // What comes after a wrong draft is about another text, and nobody may take it.
        if (slot == kSlots ? after > one.right : slot != one.beside || after > one.beside_right) return;
        if (bad) { one.bad = true; return; }
        const size_t place = after - one.prompt.size();
        fail_unless(after >= one.prompt.size() && place < one.sums.size() && one.sums[place] == sum,
            text("request %u has another state after %u tokens than it should", which, after));
    }

    // Compares the tokens that a row may say. They have to be right after a draft too, if it is right itself.
    void compare_mask(u32 which, u32 after, const u32 *mask, const Filter *filter) {
        Request &one = request(which);
        if (after > one.right) return;
        const size_t place = after - one.prompt.size();
        fail_unless(filter ? one.filter == *filter : !one.filter, text("request %u has another filter after %u tokens", which,
            after));
        fail_unless((mask != nullptr) == one.held.has_value(), text("request %u %s after %u tokens", which,
            mask ? "has no schema, and a mask" : "has a schema, and no mask", after));
        if (!mask) return;
        ++counts_.masks;
        counts_.held_right += after > one.prompt.size() + one.given.size();
        fail_unless(place < one.masks.size() && one.masks[place] == mask_hash(mask), text("request %u has a wrong mask after %u "
            "tokens", which, after) + unlike(one, place, mask));
    }

    // Which tokens a mask has that it shouldn't, and which it lacks.
    std::string unlike(const Request &one, size_t place, const u32 *mask) const {
        Held held = *one.held;
        for (size_t at = 0; at < place && at < one.wanted.size(); ++at) {
            if (held.waits) held.waits = one.wanted[at] != *held.until;
            else held.text += letters_.words.count(one.wanted[at]) ? letters_.words.at(one.wanted[at]) : "?";
        }
        std::string said = held.waits ? ", and the text hasn't begun" : ", and the text is `" + held.text + "`";
        said += " for " + held.form.schema() + text("; token %u ends it:", letters_.end);
        const std::vector<u32> all = held.waits ? std::vector<u32>{} : held.next(letters_);
        const List right = mask_of(all);
        u32 shown = 0;
        for (u32 token = 0; token < 32 * kMaskWords && shown < 12; ++token) {
            const bool has = may_say(mask, token), should = held.waits ? letters_.is_free(token) : may_say(right.data(), token);
            if (has == should) continue;
            const auto word = letters_.words.find(token);
            said += (has ? " has " : " lacks ") + std::to_string(token)
                + (word == letters_.words.end() ? "" : " `" + word->second + "`");
            ++shown;
        }
        return said;
    }

    // A request has ended with an error. Nobody can begin with its entries from now on, nor with those of the requests
    // that began with them, through any number of steps. Whoever has begun already may go on.
    void bar(u32 which) {
        request(which).barred = std::max<u64>(1, orders_);
        for (bool more = true; more;) {
            more = false;
            for (Request &one : all_) {
                if (one.barred) continue;
                for (u32 other : one.from) more |= request(other).barred > 0;
                if (!more) continue;
                one.barred = std::max<u64>(1, orders_);
                break;
            }
        }
    }

    // A request begins with something of another one.
    void take_from(u32 which, u32 other, u64 begun) {
        if (other == which) return;
        Request &one = request(which);
        const Request &old = request(other);
        fail_unless(old.barred == 0 || begun <= old.barred, text("request %u begins with something of request %u, "
            "after an error in that one or in one before it", which, other));
        one.from.push_back(other);
        if (old.barred && !one.barred) one.barred = old.barred;
    }

    // How far drafts after so many right tokens are right. The last token of a request ends it, so nothing after that one
    // counts.
    static u32 right_with(const Request &one, u32 length, const List &drafts) {
        for (u32 draft : drafts) {
            const size_t place = length - one.prompt.size();
            if (place + 1 >= one.wanted.size() || draft != one.wanted[place]) break;
            ++length;
        }
        return length;
    }

    // The movers have checked where it goes on.
    void look_beside(const Seen &seen, Request &one) {
        const u32 which = one.sample[0], length = seen.part.from + seen.part.tokens.size();
        fail_unless(!one.done && !one.given.empty(), text("a branch for request %u, which has no token yet", which));
        fail_unless(seen.part.sample == one.sample, text("a branch of request %u has another sample", which));
        fail_unless(seen.work.kind == kDecode && !one.held && !one.filter, text("request %u may have no branch", which));
        fail_unless(length > one.prompt.size() && length + seen.part.drafts.size() < one.prompt.size() + one.most,
            text("a branch of request %u has %zu drafts after %u tokens, and that may come to %zu", which,
            seen.part.drafts.size(), length, one.prompt.size() + one.most));
        counts_.branch_rows += seen.part.rows();
        if (length >= one.texts.size() || seen.before != one.texts[length]) return;
        fail_unless(length == one.right + 1, text("request %u has the branch in slot %u beside the same draft", which,
            seen.part.slot));
        one.beside = seen.part.slot;
        one.beside_right = right_with(one, length, seen.part.drafts);
    }

    // Compares a part of a pass with the request that it is for.
    void look(const Seen &seen) {
        const u32 which = seen.part.sample[0], length = seen.part.from + seen.part.tokens.size();
        Request &one = request(which);
        if (seen.beside) { look_beside(seen, one); return; }
        one.beside = kSlots;
        if (length >= one.texts.size() || seen.before != one.texts[length]) {
            for (const Request &other : all_) {
                fail_unless(&other == &one || other.done || length >= other.texts.size()
                    || seen.before != other.texts[length],
                            text("slot %u has the text of request %u, and runs with the sample of request %u",
                                seen.part.slot, other.sample[0], which));
            }
            throw Failure{text("slot %u has another text than request %u at %u", seen.part.slot, which, length)};
        }
        one.right = length;
        if (!seen.part.drafts.empty()) {
            fail_unless(length > one.prompt.size(), text("request %u has drafts in its prompt", which));
            fail_unless(length + seen.part.drafts.size() < one.prompt.size() + one.most,
                text("request %u has %zu drafts after %u tokens, and may come to %zu", which, seen.part.drafts.size(),
                length, one.prompt.size() + one.most));
            one.right = right_with(one, length, seen.part.drafts);
            counts_.right += one.right - length;
        }
        fail_unless(!one.done, text("a pass runs %u rows for request %u after its end", seen.part.rows(), which));
        fail_unless(seen.part.sample == one.sample, text("request %u has another sample in a pass", which));
        fail_unless(seen.work.kind == kDecode || seen.part.prompt == one.prompt.size(),
            text("request %u has a prompt of %zu tokens, and a pass says %u", which, one.prompt.size(),
            seen.part.prompt));
        for (u32 other : seen.others) fail_unless(request(other).salt == one.salt,
            text("request %u uses entries of request %u, which has another salt", which, other));
        if (seen.spoiled) {
            // The engine can't know of these rows before a token is missing, and others may have the entries by then.
            // But if there never was another request beside that one, nobody else has them, and its slot may not be
            // used again.
            const Request &old = request(seen.spoiled);
            fail_unless(old.end != 5 || !old.alone,
                text("request %u begins with entries of request %u, which had no numbers", which, seen.spoiled));
            ++counts_.caught;
        }
        for (u32 other : seen.others) take_from(which, other, begun_[seen.part.slot]);
        if (restored_.count(seen.part.slot)) {
            take_from(which, restored_[seen.part.slot], begun_[seen.part.slot]);
            restored_.erase(seen.part.slot);
        }
        // A prompt that was there as a whole ran like this one would have.
        fail_unless(!seen.unusual || seen.work.kind == kDecode,
            text("request %u begins with entries of request %u from "
            "other kernels than a whole chunk's", which, seen.unusual));
        fail_unless(!seen.unlike || seen.work.kind == kDecode,
            text("request %u begins with entries of request %u, and only one of them has a picture in that chunk", which,
            seen.unlike));
        if (seen.work.kind != kDecode && seen.part.rows() > kLong && set_.chunk > kLong) {
            for (u32 row = seen.part.from; row < length; row = (row / set_.chunk + 1) * set_.chunk) {
                fail_unless(is_shown(one, row) == seen.as_shown, text("request %u runs %u rows from %u on %s a picture, and "
                    "alone it has %s in the chunk of row %u", which, seen.part.rows(), seen.part.from, seen.as_shown ? "with"
                    : "without", seen.as_shown ? "none" : "one", row));
            }
        }
        one.struck |= seen.struck;
        counts_.rows += seen.part.rows();
        if (seen.part.from < one.prompt.size()) one.ran += std::min<u32>(length, one.prompt.size()) - seen.part.from;
        for (int source = 0; source < kSources; ++source) {
            const u32 tokens = one.prompt.size() + one.most;
            fail_unless(seen.part.tables[source].size() == pages_for(tokens, source),
                text("request %u has %zu pages of "
                "source %d, for %u tokens", which, seen.part.tables[source].size(), source, tokens));
        }
        u32 &last = in_slots_[seen.part.slot];
        if (last != which && seen.part.from > 0 && !seen.starts) ++counts_.adopted;
        if (last != which) link(seen.part.slot);
        last = which;
        check_ahead(seen, which);
        ran_[seen.part.slot] = orders_;
        if (seen.starts) {
            ++counts_.shared;
            bool running = false;
            for (u32 other : seen.others) running |= other != which && !request(other).done;
            counts_.running += running;
        }
        if (seen.work.kind != kDecode) {
            prompted_ = which;
            ++counts_.prompts;
            counts_.prompt_rows += seen.part.rows();
        } else {
            counts_.decode_rows += seen.part.rows();
            ++counts_.parts;
            counts_.drafts += seen.part.drafts.size();
            counts_.longer += seen.part.drafts.size() > 8;
            counts_.long_ones += seen.part.drafts.size() > 8 && (one.held || one.filter);
            counts_.most_drafts = std::max<u64>(counts_.most_drafts, seen.part.drafts.size());
            if (seen.part.rows() > 1) ++counts_.several;
        }
    }

    // How many requests have a token that could run, beside those that do in a decode pass.
    void count_writers(const List &order) {
        const size_t kind = 5 + 6 * order[3];
        if (kind >= order.size() || order[kind] != kDecode) return;
        ++counts_.decodes;
        for (const Request &one : all_) counts_.could += !one.done && !one.given.empty();
    }

    static void show(const List &order) {
        static const char *names[] = {"?", "Load", "Map", "Unmap", "Warm", "Run", "Draft", "Shorten", "Fork", "Join",
            "Keep", "Restore", "Forget", "Reset", "Replay", "Choose", "Ahead", "Stop"};
        static const char *shown[] = {"Look", "Place", "Drop"};
        if (order[0] == kExperts || order[0] == kFollow || order[0] == kRedraw || order[0] == kWeigh) {
            printf(" %s\n", order[0] == kExperts ? "Experts" : order[0] == kRedraw ? "Redraw" : order[0] == kWeigh ? "Weigh"
                : text("Follow %u %u %u", order.at(2), order.at(3), order.at(4)).c_str());
            return;
        }
        const bool has_picture = kLook <= order[0] && order[0] <= kDrop;
        printf(" %s", has_picture ? shown[order[0] - kLook] : names[order[0] <= 17 ? order[0] : 0]);
        for (size_t at = 2; at < order.size() && at < (order[0] == kLook ? 6 : 80); ++at) printf(" %d", (int)order[at]);
        printf("\n");
    }

    void done() {
        const Mover &first = ring_.ranks[0];
        ++counts_.schedules;
        counts_.orders += orders_;
        counts_.passes += first.passes;
        counts_.stops += first.stops;
        counts_.copies += first.copies;
        counts_.keeps += first.keeps;
        counts_.restores += first.restores;
        counts_.replays += first.replays;
        counts_.looks += first.looks;
        counts_.places += first.places;
        counts_.drops += first.drops;
        counts_.shows += first.with_one;
        counts_.like_shows += first.like_one;
        counts_.redrawn += first.redrawn;
        counts_.weighed += first.weighed;
        counts_.most_orders = std::max(counts_.most_orders, (double)orders_ / bound_);
    }
};

int main(int count, char **words) {
    if (count < 5) {
        fprintf(stderr, "%s SCHEDULES REQUESTS SEED [copy|entry|checkpoint|reset|answer|word|cut|draft|picture|shown|mask|filter|join] "
            "./drive_run\n",
            words[0]);
        return 2;
    }
    signal(SIGPIPE, SIG_IGN);
    loud = getenv("LOUD") != nullptr;
    if (loud) setvbuf(stdout, nullptr, _IOLBF, 0);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const u32 schedules = atoi(words[1]), requests = atoi(words[2]);
    const u64 seed = strtoull(words[3], nullptr, 10);
    const char *path = words[count - 1];
    const std::string broken = count > 5 ? words[4] : "";
    Counts counts;
    u32 failed = 0, breaks = 0;
    std::map<std::string, u32> reasons;
    const time_t end = getenv("SECONDS_LEFT") ? time(nullptr) + atoi(getenv("SECONDS_LEFT")) : 0;
    if (broken.empty()) {
        Breaker none;
        Counts others;
        try {
            Schedule(0, 5, path, &none, others).lose_a_page();
        } catch (const Failure &failure) {
            printf("the schedule by hand: %s\n", failure.why.c_str());
            ++failed;
        }
    }
    for (u64 at = seed; at < seed + schedules && (end == 0 || time(nullptr) < end); ++at) {
        Breaker breaker;
        breaker.kind = broken;
        try {
            Schedule(at, requests, path, &breaker, counts).play();
            if (broken.empty() || breaker.seen == 0) continue;
        } catch (const Failure &failure) {
            printf("schedule %" PRIu64 ": %s\n", at, failure.why.c_str());
            if (++failed >= 20 && broken.empty()) break;
            continue;
        }
        breaker.which = mix(at, 99) % breaker.seen;
        breaker.seen = 0;
        ++breaks;
        try {
            Counts others;
            Schedule again(at, requests, path, &breaker, others);
            again.play();
            const bool whole = again.hurt_whole();
            const bool meant = again.is_meant();
            if (whole && !breaker.gone && !breaker.same && !meant) {
                printf("nobody noticed the one in schedule %" PRIu64 ": slot %u, page %d, request %u %s\n", at,
                    breaker.slot, (int)breaker.page, breaker.who, breaker.what.c_str());
            }
            // A draft that all ranks take back leaves nothing, whatever it was, and neither does what a row said after it or
            // a branch that isn't taken.
            ++reasons[!whole ? "nothing was left to compare"
                : breaker.gone ? "a draft, a row or a branch that was taken back anyway"
                : breaker.same ? "a copy of what was there already"
                : meant ? "the token that its grammar or filter gives" : "nobody noticed"];
        } catch (const Failure &failure) {
            const std::string how = failure.why.find("refuses") != std::string::npos ? "a mover refused"
                : failure.why.find("another state") != std::string::npos ? "another state"
                : failure.why.find("mask") != std::string::npos ? "a mask for other tokens"
                : failure.why.find("gets") != std::string::npos ? "wrong tokens"
                : failure.why.find("ends with an error") != std::string::npos ? "a request that fails" : "something else";
            if (++reasons[how] <= 3 && how == "something else")
                printf("schedule %" PRIu64 " with the one that is wrong: %s\n", at, failure.why.c_str());
        }
    }
    printf("%" PRIu64 " schedules, %" PRIu64 " requests of which %" PRIu64 " can never run; %" PRIu64 " end with a "
        "token, %" PRIu64 " with their length, %" PRIu64 " cancelled, %" PRIu64 " with an error\n",
           counts.schedules, counts.requests, counts.refused, counts.ends[1], counts.ends[2], counts.ends[3],
               counts.ends[5]);
    printf("%" PRIu64 " tokens; %" PRIu64 " orders, %" PRIu64 " passes, %" PRIu64 " rows, %" PRIu64 " of them of "
        "prompts in %" PRIu64 " parts; %" PRIu64 " stops, %" PRIu64 " copies, %" PRIu64 " requests go on in a slot as "
        "it is, and %" PRIu64 " with entries of others, %" PRIu64 " of these of one that still runs, %" PRIu64 " "
        "checkpoints, %" PRIu64 " restored, %" PRIu64 " replays\n",
           counts.tokens, counts.orders, counts.passes, counts.rows, counts.prompt_rows, counts.prompts, counts.stops,
               counts.copies, counts.adopted, counts.shared, counts.running, counts.keeps, counts.restores,
               counts.replays);
    printf("%" PRIu64 " of the tokens are 129264, and %" PRIu64 " prompts with it were refused; %" PRIu64 " requests "
        "take all the room that there is; %" PRIu64 " times the news had a first token\n", counts.images, counts.unfit,
        counts.brims, counts.firsts);
    printf("%" PRIu64 " decode passes with %" PRIu64 " rows for %" PRIu64 " tokens that could run, %" PRIu64 " parts "
        "with several rows; %" PRIu64 " requests began with entries of rows without numbers, and %" PRIu64 " ended "
        "with an error only for that; %" PRIu64 " cancelled during a pass, and at most %" PRIu64 " orders came "
        "before the end of one\n",
           counts.decodes, counts.decode_rows, counts.could, counts.several, counts.caught, counts.innocent,
               counts.during, counts.late);
    printf("%" PRIu64 " parts of decode passes gave %.3f tokens each; %" PRIu64 " drafts, %" PRIu64 " of them right; "
        "the drafter was asked %" PRIu64 " times, and %" PRIu64 " answers didn't fit, %" PRIu64 " of them of another "
        "kind; %" PRIu64 " parts had more than eight drafts, %" PRIu64 " of them with a schema or a filter, and none more "
        "than %" PRIu64 "\n", counts.parts,
        (double)(counts.parts + counts.right) / std::max<u64>(1, counts.parts), counts.drafts, counts.right,
        counts.asked, counts.odd, counts.broken, counts.longer, counts.long_ones, counts.most_drafts);
    printf("%" PRIu64 " passes had a branch, and %" PRIu64 " of these were taken, with %" PRIu64 " tokens; branches had %" PRIu64
        " rows; the drafter was asked %" PRIu64 " times what comes after another token, and the movers %" PRIu64 " times for "
        "experts\n", counts.forks, counts.wins, counts.won, counts.branch_rows, counts.follows, counts.experts);
    printf("%" PRIu64 " times orders went out in a row, %.1f in one on average, and at most %" PRIu64 "\n", counts.joined,
        (double)counts.in_rows / std::max<u64>(1, counts.joined), counts.longest);
    printf("%" PRIu64 " times there were no more parked slots than may be, and at most %" PRIu64 " of a conversation "
        "and %" PRIu64 " checkpoints\n", counts.limits, counts.line, counts.most_kept);
    printf("%" PRIu64 " times slabs got memory, %" PRIu64 " times some rank had none, %" PRIu64 " times slabs lost it, "
        "and %" PRIu64 " requests were refused for want of it; %" PRIu64 " times memory took too long, at most %.1f s one "
        "after the other, and %" PRIu64 " times nobody got any for 30 s\n", counts.maps, counts.full, counts.unmaps,
        counts.no_memory, counts.late_ones, counts.slowest / 1000.0, counts.rests);
    printf("%" PRIu64 " times the movers were told of a prompt's next chunk, and of %" PRIu64 " rows that ran; %" PRIu64
        " times of another prompt's first one, and of %" PRIu64 " rows, but %" PRIu64 " times another prompt ran\n",
        counts.told, counts.told_rows, counts.guessed, counts.guessed_rows, counts.wrong);
    printf("%" PRIu64 " prompts with pictures, and %" PRIu64 " of them with a wrong one; %" PRIu64 " pictures for the movers, "
        "%" PRIu64 " places, %" PRIu64 " went, %" PRIu64 " times there was no memory, and %" PRIu64 " requests were refused for "
        "it; %" PRIu64 " chunks had one, and %" PRIu64 " ran like these\n", counts.pictured, counts.unlike, counts.looks,
        counts.places, counts.drops, counts.no_look, counts.no_album, counts.shows, counts.like_shows);
    printf("the engine asked for the patches of %" PRIu64 " pictures, and never for those of %" PRIu64 "; %" PRIu64
        " requests found no room for theirs, and %" PRIu64 " lost one while they waited\n", counts.lacks, counts.saved,
        counts.crowded, counts.lost);
    printf("%" PRIu64 " answers have to follow a schema, %" PRIu64 " are whole and %" PRIu64 " end where no token fits; "
        "%" PRIu64 " of their tokens came, with %" PRIu64 " masks, %" PRIu64 " of them after right drafts\n", counts.held,
        counts.held_whole, counts.ends[6], counts.held_tokens, counts.masks, counts.held_right);
    printf("%" PRIu64 " requests let only their likeliest tokens come; %" PRIu64 " rows drew again, and %" PRIu64 " were weighed\n",
        counts.filtered, counts.redrawn, counts.weighed);
    printf("at most %.2f of the orders that are allowed, and %" PRIu64 " between two passes\n", counts.most_orders,
           counts.between);
    if (!broken.empty()) {
        printf("%u times %s was wrong:", breaks, broken.c_str());
        for (const auto &[why, times] : reasons) printf(" %s %u,", why.c_str(), times);
        printf("\n");
    }
    if (getenv("TIMES")) for (int who : {RUSAGE_SELF, RUSAGE_CHILDREN}) {
        rusage used;
        getrusage(who, &used);
        printf("%s: %ld s, and %ld s in the kernel\n", who == RUSAGE_SELF ? "this" : "the engine",
            (long)used.ru_utime.tv_sec, (long)used.ru_stime.tv_sec);
    }
    printf("%s\n", failed ? "failed" : "all is as it should be");
    return failed != 0;
}
