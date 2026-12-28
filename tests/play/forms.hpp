// Answers that have to follow a schema: which tokens may come next, computed apart from the engine.
//
// The engine makes a grammar of each schema and steps through it. This reads the whole text again for each token, with
// rules written down once more for a few kinds of schemas. `tests/schema_diff.rs` compares the grammars themselves with
// the original's, for all kinds. Here it matters that each row gets the mask of its own place, whatever happens to slots,
// drafts and passes.

#pragma once

#include "model.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>

namespace play {

constexpr u32 kMaskWords = 4040;

// Which token a model says that may only say these: the one that it would say anyway, if it may. `nth` finds another.
inline u64 which_of(u64 sum, u64 count) { return mix(sum, 3) % count; }
inline bool may_say(const u32 *mask, u32 token) { return token < 32 * kMaskWords && (mask[token / 32] >> token % 32 & 1); }
// Nothing if it may say nothing.
inline std::optional<u32> say_one_of(u64 sum, u32 best, const u32 *mask) {
    if (may_say(mask, best)) return best;
    u64 count = 0;
    for (u32 at = 0; at < kMaskWords; ++at) count += __builtin_popcount(mask[at]);
    if (count == 0) return std::nullopt;
    u64 left = which_of(sum, count);
    for (u32 at = 0;; ++at) {
        const u32 here = __builtin_popcount(mask[at]);
        if (left >= here) { left -= here; continue; }
        u32 word = mask[at];
        for (; left > 0; --left) word &= word - 1;
        return 32 * at + __builtin_ctz(word);
    }
}
// A mask as one number.
inline u64 mask_hash(const u32 *mask) {
    u64 sum = 0;
    for (u32 at = 0; at < kMaskWords; ++at) if (mask[at]) sum += mix(at, mask[at]);
    return sum;
}

// ---- Only the likeliest tokens

// What rank 0 says of a row, as ten words, and the token that this makes.
struct Said { List words = List(10); u32 token = 0; bool keeps = false; };
// So much of `total` may stand ahead of a token, as `tests/sieve_diff.cpp` compares it with the original's.
inline u64 border_of(u32 top_p, u64 total) {
    if (top_p >= 0x3f800000) return ~0ull;
    int exponent = 0;
    float part;
    memcpy(&part, &top_p, 4);
    const u64 digits = (u64)std::ldexp(std::frexp(part, &exponent), 24);
    const int shift = 24 - exponent;
    if (shift > 100) return total > 0;
    return (u64)(((unsigned __int128)digits * total + ((unsigned __int128)1 << shift) - 1) >> shift);
}
// `own` is the token that the row gives without a filter. The toy has no logits. It makes up what is likely from what all
// ranks say, and the filter: whether `own` stays, and if it doesn't, which other one comes.
inline Said weigh(u64 sum, u32 own, const u32 *mask, const Filter &filter, u32 words, u32 image) {
    Said said;
    const auto wide = [&](u32 at, u64 value) { said.words[at] = (u32)value; said.words[at + 1] = (u32)(value >> 32); };
    const u64 seed = mix(mix(sum, filter[1]), filter[2]), total = (1ull << 45) + mix(seed, 5) % (1ull << 46);
    const u64 border = border_of(filter[0], total);
    wide(1, total);
    const bool may = !mask || may_say(mask, own);
    // Another one that may come, if there is one.
    std::optional<u32> other;
    if (mask) {
        List rest(mask, mask + kMaskWords);
        if (may) rest[own / 32] &= ~(1u << own % 32);
        other = say_one_of(mix(sum, 8), ~0u, rest.data());
    } else {
        for (u32 at = 0; at < 8 && !other; ++at) {
            const u32 token = token_of(mix(sum, 9 + at), words, image);
            if (token != own) other = token;
        }
    }
    const u64 ahead = mix(seed, 7) % 4 == 0 ? 0 : mix(seed, 6) % total;
    if (may && (!other || (mix(seed, 4) % 4 != 0 && ahead < border))) {
        said.words[0] = 2;
        wide(3, other ? ahead : 0);
        said.token = own;
        said.keeps = true;
        return said;
    }
    // Neither `top_k` nor `min_p` may leave it out if `top_p` does.
    said.words[0] = 4 + (may && ahead >= border ? 2 : 0);
    if (may && ahead >= border) wide(3, ahead);
    said.token = said.words[5] = *other;
    wide(6, mix(seed, 3) % std::min(border, total));
    wide(8, border == ~0ull ? border : border + mix(seed, 2) % 1000);
    return said;
}

// ---- Schemas

struct Form {
    enum Kind { kWords, kText, kNumber, kList, kObject } kind = kWords;
    std::vector<std::string> words;   // the only texts, as they are written
    u32 least = 0, most = 9;          // the characters of a text, or the values of a list
    bool fractions = false;           // whether a number may have them
    std::vector<Form> parts;          // the values of a list, or of each name
    std::vector<std::string> names;
    std::vector<bool> required;

    std::string schema() const {
        const auto several = [](const std::vector<std::string> &all) {
            std::string list;
            for (const std::string &one : all) list += (list.empty() ? "" : ",") + one;
            return list;
        };
        const std::string limits = "\":" + std::to_string(least), limit = "\":" + std::to_string(most);
        switch (kind) {
            case kWords: return "{\"enum\":[" + several(words) + "]}";
            case kText: return "{\"type\":\"string\",\"minLength" + limits + ",\"maxLength" + limit + "}";
            case kNumber: return fractions ? "{\"type\":\"number\"}" : "{\"type\":\"integer\"}";
            case kList: return "{\"type\":\"array\",\"minItems" + limits + ",\"maxItems" + limit + ",\"items\":" + parts[0].schema()
                + "}";
            case kObject: break;
        }
        std::vector<std::string> all, wanted;
        for (size_t at = 0; at < names.size(); ++at) {
            all.push_back("\"" + names[at] + "\":" + parts[at].schema());
            if (required[at]) wanted.push_back("\"" + names[at] + "\"");
        }
        return "{\"type\":\"object\",\"properties\":{" + several(all) + "},\"required\":[" + several(wanted)
            + "],\"additionalProperties\":false}";
    }
};

// Reads the front of a text. Each part gives all places where it may end.
class Reader {
public:
    explicit Reader(const std::string &text) : text_(text) {}
    // Whether something may come after this text, or nothing has to; whether it is all of a text; and whether nothing may
    // come after it then.
    struct Verdict { bool begins, whole, over; };
    Verdict read(const Form &form) {
        bool whole = false;
        for (size_t from : gap(0)) whole |= value(form, from, true).count(text_.size()) > 0;
        return {whole || open_, whole, whole && !open_};
    }

private:
    using Places = std::set<size_t>;
    const std::string &text_;
    bool open_ = false;  // whether something may stand at the end of the text

    bool is(size_t at, char wanted) { return at == text_.size() ? open_ = true, false : text_[at] == wanted; }
    bool digit(size_t at) const { return at < text_.size() && '0' <= text_[at] && text_[at] <= '9'; }
    bool space(size_t at) const { return at < text_.size() && std::string(" \n\t\r").find(text_[at]) != std::string::npos; }
    // At most eight blanks.
    Places gap(size_t from) const {
        Places all{from};
        for (u32 count = 0; count < 8 && space(from); ++count) all.insert(++from);
        return all;
    }
    // Where this word ends.
    std::optional<size_t> word(size_t from, const std::string &word) {
        for (char one : word) if (!is(from, one)) return std::nullopt; else ++from;
        return from;
    }
    // One digit or more.
    std::optional<size_t> digits(size_t from) {
        if (from == text_.size()) open_ = true;
        if (!digit(from)) return std::nullopt;
        while (digit(from)) ++from;
        return from;
    }
    Places number(size_t from, bool fractions) {
        if (is(from, '-')) ++from;
        if (from == text_.size()) open_ = true;
        if (!digit(from)) return {};
        size_t end = text_[from] == '0' ? from + 1 : *digits(from);
        Places all{end};
        if (!fractions) return all;
        if (end < text_.size() && text_[end] == '.') {
            const auto after = digits(end + 1);
            if (!after) return all;
            all.insert(end = *after);
        }
        if (end < text_.size() && (text_[end] == 'e' || text_[end] == 'E')) {
            ++end;
            if (end == text_.size()) open_ = true;
            if (end < text_.size() && (text_[end] == '-' || text_[end] == '+')) ++end;
            if (const auto after = digits(end)) all.insert(*after);
        }
        return all;
    }
    // Four digits after `\u`. A character beyond 65535 is written as two of them, the first from D800 on and the second one
    // from DC00 on, and neither may stand alone.
    std::optional<u32> unit(size_t from, bool second) {
        u32 value = 0;
        for (u32 count = 0; count < 4; ++count) {
            if (from + count == text_.size()) { open_ = true; return std::nullopt; }
            const auto digit = std::string("0123456789abcdef").find((char)std::tolower((unsigned char)text_[from + count]));
            if (digit == std::string::npos) return std::nullopt;
            value = 16 * value + digit;
            if (second && count == 0 && value != 0xd) return std::nullopt;
            if (count == 1 && (value / 4 == 0xdc / 4) != second) return std::nullopt;
        }
        return value;
    }
    // Where a character ends that begins with a backslash.
    std::optional<size_t> escape(size_t from) {
        if (++from == text_.size()) { open_ = true; return std::nullopt; }
        if (std::string("\"\\/bfnrt").find(text_[from]) != std::string::npos) return from + 1;
        if (text_[from] != 'u') return std::nullopt;
        const auto first = unit(from + 1, false);
        if (!first) return std::nullopt;
        if (*first / 1024 != 0xd800 / 1024) return from + 5;
        const auto more = word(from + 5, "\\u");
        return more && unit(*more, true) ? std::optional<size_t>(*more + 4) : std::nullopt;
    }
    // The characters here have one byte or two, if they aren't written in another way.
    Places letters(size_t from, u32 least, u32 most) {
        if (!is(from, '"')) return {};
        ++from;
        for (u32 count = 0;; ++count) {
            if (from == text_.size()) { open_ = true; return {}; }
            const unsigned char one = text_[from];
            if (one == '"') return count >= least ? Places{from + 1} : Places{};
            if (one < 32 || count == most) return {};
            if (one == '\\') {
                const auto end = escape(from);
                if (!end) return {};
                from = *end;
                continue;
            }
            ++from;
            if (one < 128) continue;
            if (one != 0xc3) return {};
            if (from == text_.size()) { open_ = true; return {}; }
            if ((unsigned char)text_[from] >> 6 != 2) return {};
            ++from;
        }
    }
    // `last` says that nothing comes after the value. Then a number may have a blank after it, and only one.
    Places value(const Form &form, size_t from, bool last) {
        Places all;
        const auto after_number = [&](size_t end) {
            all.insert(end);
            if (last && end == text_.size()) open_ = true;
            if (last && space(end) && end + 1 == text_.size()) all.insert(end + 1);
        };
        switch (form.kind) {
            case Form::kWords:
                for (const std::string &one : form.words) if (const auto end = word(from, one)) {
                    one[0] == '-' || ('0' <= one[0] && one[0] <= '9') ? after_number(*end) : (void)all.insert(*end);
                }
                return all;
            case Form::kText: return letters(from, form.least, form.most);
            case Form::kNumber:
                for (size_t end : number(from, form.fractions)) after_number(end);
                return all;
            case Form::kList:
                if (!is(from, '[')) return {};
                for (size_t at : gap(from + 1)) {
                    if (form.least == 0 && is(at, ']')) all.insert(at + 1);
                    if (form.most > 0) values(form, at, 1, all);
                }
                return all;
            case Form::kObject:
                if (!is(from, '{')) return {};
                for (size_t at : gap(from + 1)) {
                    if (all_there(form, 0) && is(at, '}')) all.insert(at + 1);
                    members(form, at, 0, all);
                }
                return all;
        }
        return all;
    }
    // From the value with this number on.
    void values(const Form &form, size_t from, u32 number, Places &all) {
        for (size_t end : value(form.parts[0], from, false)) for (size_t at : gap(end)) {
            if (number >= form.least && is(at, ']')) all.insert(at + 1);
            if (number < form.most && is(at, ',')) for (size_t next : gap(at + 1)) values(form, next, number + 1, all);
        }
    }
    static bool all_there(const Form &form, u32 had) {
        for (size_t at = 0; at < form.names.size(); ++at) if (form.required[at] && !(had >> at & 1)) return false;
        return true;
    }
    // From a name on. `had` are those before it.
    void members(const Form &form, size_t from, u32 had, Places &all) {
        for (size_t name = 0; name < form.names.size(); ++name) {
            if (had >> name & 1) continue;
            const auto colon = word(from, "\"" + form.names[name] + "\"");
            if (!colon) continue;
            const u32 now = had | 1u << name;
            for (size_t at : gap(*colon)) if (is(at, ':')) for (size_t begin : gap(at + 1)) {
                for (size_t end : value(form.parts[name], begin, false)) for (size_t after : gap(end)) {
                    if (all_there(form, now) && is(after, '}')) all.insert(after + 1);
                    if (now + 1 < 1u << form.names.size() && is(after, ',')) {
                        for (size_t next : gap(after + 1)) members(form, next, now, all);
                    }
                }
            }
        }
    }
};

// ---- Tokens

// The bytes of the tokens that have some, and how many tokens there are.
struct Letters {
    u32 size = 0, end = 0, until = 0;
    List free;     // the mask of all tokens but the end
    std::map<u32, std::string> words;
    bool is_free(u32 token) const { return token < size && token != end; }
};

// What a request's answer has to follow, and how far it has come.
struct Held {
    Form form;
    std::optional<u32> until;
    std::string text;
    bool waits = false;  // whether the token `until` has still to come

    // The tokens that may come now, but for those before `until`.
    std::vector<u32> next(const Letters &letters) const {
        std::vector<u32> all;
        for (const auto &[token, word] : letters.words) {
            if (token == letters.end || word.empty()) continue;
            const std::string longer = text + word;
            if (Reader(longer).read(form).begins) all.push_back(token);
        }
        if (Reader(text).read(form).whole) all.insert(std::lower_bound(all.begin(), all.end(), letters.end), letters.end);
        return all;
    }
};

inline List mask_of(const std::vector<u32> &tokens) {
    List mask(kMaskWords);
    for (u32 token : tokens) mask[token / 32] |= 1u << token % 32;
    return mask;
}

}  // namespace play
