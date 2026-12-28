// Texts with changes for `edits_diff.cpp` and `guesses_diff.cpp`: requests whose answers repeat parts of the prompt,
// and the program `edits_run`, which is the tokenizer of both sides.
#pragma once
#include "ds41_edit_copy.hpp"

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace edits_play {
using Ids = std::vector<int32_t>;
inline std::mt19937_64 rng;
inline int below(int n) { return int(rng() % uint64_t(n)); }
[[noreturn]] inline void fail(const char* why) { std::printf("%s\n", why); std::exit(1); }

namespace {
int to_program = -1, from_program = -1;
void put(std::string& all, uint32_t number) { all.append(reinterpret_cast<const char*>(&number), 4); }
void put(std::string& all, const Ids& ids) { put(all, uint32_t(ids.size())); for (const int32_t id : ids) put(all, uint32_t(id)); }
void read_all(char* into, size_t left) {
    while (left) { const ssize_t n = read(from_program, into, left); if (n <= 0) fail("the program has ended"); into += n; left -= size_t(n); }
}
std::string ask(const std::string& question) {
    std::string all;
    put(all, uint32_t(question.size()));
    all += question;
    for (size_t at = 0; at < all.size();) { const ssize_t n = write(to_program, all.data() + at, all.size() - at); if (n <= 0) fail("the program has ended"); at += size_t(n); }
    uint32_t size = 0;
    read_all(reinterpret_cast<char*>(&size), 4);
    std::string answer(size, '\0');
    read_all(answer.data(), size);
    return answer;
}
uint32_t number(const std::string& all, size_t at) { if (at + 4 > all.size()) fail("a short answer"); uint32_t n; std::memcpy(&n, all.data() + at, 4); return n; }

std::vector<std::string> texts;
std::map<std::string, int32_t> bytes;  // tokens of one byte
Ids specials;
uint64_t encoded = 0;
Ids encode_whole(const std::string& text) {
    if (text.empty()) return {};
    std::string question; put(question, 1); question += text; ++encoded;
    const std::string answer = ask(question);
    Ids ids(number(answer, 0));
    if (answer.size() != 4 + 4 * ids.size()) fail("a wrong answer");
    std::memcpy(ids.data(), answer.data() + 4, 4 * ids.size());
    return ids;
}
// How many bytes in front are UTF-8, and whether the rest is only the beginning of a character.
size_t valid(const uint8_t* s, size_t n, bool& cut) {
    size_t at = 0;
    cut = false;
    while (at < n) {
        const uint8_t a = s[at];
        const size_t more = a < 0x80 ? 0 : a >= 0xC2 && a < 0xE0 ? 1 : a >= 0xE0 && a < 0xF0 ? 2 : a >= 0xF0 && a < 0xF5 ? 3 : 9;
        if (more == 9) return at;
        for (size_t i = 1; i <= more; ++i) {
            if (at + i >= n) { cut = true; return at; }
            const uint8_t b = s[at + i];
            if ((b & 0xC0) != 0x80 || (i == 1 && ((a == 0xE0 && b < 0xA0) || (a == 0xED && b > 0x9F) || (a == 0xF0 && b < 0x90) || (a == 0xF4 && b > 0x8F)))) return at;
        }
        at += more + 1;
    }
    return at;
}
std::string_view text_of(void*, int32_t id) { return id >= 0 && size_t(id) < texts.size() ? std::string_view(texts[size_t(id)]) : std::string_view(); }
int encode(void*, const uint8_t* s, int n, int32_t* out, int cap) {  // `tokenizer_encode`
    bool cut = false;
    const size_t good = valid(s, size_t(n), cut);
    if (good != size_t(n) && !cut) return -1;
    const Ids ids = encode_whole(std::string(reinterpret_cast<const char*>(s), good));
    if (int(ids.size()) > cap) return -1;
    std::copy(ids.begin(), ids.end(), out);
    return int(ids.size());
}
// The tokens of any bytes. What isn't UTF-8 has one for each byte.
Ids tokens(const std::string& s) {
    Ids ids;
    for (size_t at = 0; at < s.size();) {
        bool cut = false;
        const size_t good = valid(reinterpret_cast<const uint8_t*>(s.data()) + at, s.size() - at, cut);
        const Ids more = encode_whole(s.substr(at, good));
        ids.insert(ids.end(), more.begin(), more.end());
        at += good;
        if (at < s.size()) ids.push_back(bytes.at(s.substr(at++, 1)));
    }
    return ids;
}

// ---- texts ----
const char* kNames[] = {"Aldona", "Bernard", "Celina", "Dorian", "Edyta", "Feliks", "Grażyna", "Hubert", "Irena", "Jakub", "Łucja", "Ōsaka-san", "李雷", "Zoë", "O'Neil", "van der Berg"};
const char* kTowns[] = {"Gdynia", "Opole", "Krosno", "Zamość", "Leszno", "Elbląg", "Tarnów", "Kielce", "Radom", "Sopot", "New York", "Saint-Denis"};
const char* kWords[] = {"path", "load", "value", "index", "result", "buffer", "count", "reader", "the", "of", "a", "and", "parse", "open", "x", "tmp_file", "self", "return"};
template <size_t N> std::string one(const char* (&list)[N]) { return list[below(int(N))]; }
std::string word() { return below(3) ? one(kWords) : below(2) ? one(kNames) : one(kTowns); }
struct Table { std::vector<std::string> keys; std::vector<std::vector<std::string>> rows; };
Table table() {
    static const char* names[] = {"id", "name", "town", "sum", "date", "status", "note", "code"};
    Table t;
    const int fields = 2 + below(5), rows = 3 + below(12), start = below(2) ? below(20) : below(100000), step = below(3) ? 1 : 1 + below(40);
    std::vector<int> kind;
    for (int i = 0; i < fields; ++i) { t.keys.push_back(names[i]); kind.push_back(i == 0 && below(3) ? 0 : below(8)); }
    for (int r = 0; r < rows; ++r) {
        std::vector<std::string> row;
        for (const int k : kind) {
            char all[64];
            switch (k) {
                case 0: row.push_back(std::to_string(start + r * step)); break;
                case 1: row.push_back(one(kNames)); break;
                case 2: row.push_back(one(kTowns)); break;
                case 3: std::snprintf(all, sizeof all, "%d.%02d", below(1000), below(100)); row.push_back(all); break;
                case 4: std::snprintf(all, sizeof all, "2026-%02d-%02d", 1 + below(12), 1 + below(28)); row.push_back(all); break;
                case 5: row.push_back(below(4) ? "open" : "done"); break;
                case 6: std::snprintf(all, sizeof all, "%04d", start % 9000 + r); row.push_back(all); break;
                default: row.push_back(word() + " " + word() + (below(3) ? "" : ": " + word())); break;
            }
        }
        t.rows.push_back(row);
    }
    return t;
}
// Records in one of several forms, with the fields in an order and under these names.
std::string records(const Table& t, const std::vector<int>& order, const std::vector<std::string>& keys, int form, const std::vector<int>& rows, bool head) {
    const std::string mark = form == 0 ? "," : form == 1 ? ";" : form == 2 ? "\t" : " | ";
    std::string s;
    if (form < 4) {
        if (head) { for (size_t i = 0; i < order.size(); ++i) s += (i ? mark : "") + keys[size_t(order[i])]; s += "\n"; }
        for (const int r : rows) { for (size_t i = 0; i < order.size(); ++i) s += (i ? mark : "") + t.rows[size_t(r)][size_t(order[i])]; s += "\n"; }
    } else if (form == 4) {
        s = "[\n";
        for (const int r : rows) { s += "  {\n"; for (size_t i = 0; i < order.size(); ++i) s += "    \"" + keys[size_t(order[i])] + "\": \"" + t.rows[size_t(r)][size_t(order[i])] + "\"" + (i + 1 < order.size() ? ",\n" : "\n"); s += "  },\n"; }
        s += "]\n";
    } else if (form == 5) {
        for (const int r : rows) { s += "{"; for (size_t i = 0; i < order.size(); ++i) s += (i ? ", \"" : "\"") + keys[size_t(order[i])] + "\": \"" + t.rows[size_t(r)][size_t(order[i])] + "\""; s += "}\n"; }
    } else if (form == 6) {
        for (const int r : rows) { for (const int o : order) s += keys[size_t(o)] + ": " + t.rows[size_t(r)][size_t(o)] + "\n"; s += "\n"; }
    } else {
        for (const int r : rows) { s += "<row>"; for (const int o : order) s += "<" + keys[size_t(o)] + ">" + t.rows[size_t(r)][size_t(o)] + "</" + keys[size_t(o)] + ">"; s += "</row>\n"; }
    }
    return s;
}
std::string sentence() { std::string s = one(kNames); for (int i = 3 + below(12); i > 0; --i) s += " " + word(); return s + (below(4) ? ".\n" : below(2) ? "\n" : ", and so on.\n"); }
std::string code() {
    std::string s = "def " + one(kWords) + "(" + one(kWords) + ", " + one(kWords) + "):\n";
    for (int i = 4 + below(14); i > 0; --i) {
        s += std::string(size_t(4 + 4 * below(3)), ' ');
        switch (below(4)) {
            case 0: s += one(kWords) + " = " + one(kWords) + "(" + one(kWords) + "[" + std::to_string(below(40)) + "], \"" + word() + "\")\n"; break;
            case 1: s += "if " + one(kWords) + " == " + std::to_string(below(3000)) + ":\n"; break;
            case 2: s += "# " + sentence(); break;
            default: s += "return " + one(kWords) + "." + one(kWords) + "\n"; break;
        }
    }
    return s;
}
std::string noise(int n) {
    static const char kinds[] = "ab c,\n\"0129:{}[]|= -._x\t\xC5\x82\xFF\x01<>'";
    std::string s;
    while (n-- > 0) s += kinds[below(int(sizeof kinds) - 1)];
    return s;
}
void replace(std::string& s, const std::string& from, const std::string& to) { for (size_t at = 0; (at = s.find(from, at)) != std::string::npos; at += to.size()) s.replace(at, from.size(), to); }
std::string changed(std::string s, int times) {  // a few changes anywhere
    while (times-- > 0 && !s.empty()) {
        const size_t at = size_t(below(int(s.size()))), n = std::min(s.size() - at, size_t(1 + below(12)));
        switch (below(4)) { case 0: s.erase(at, n); break; case 1: s.insert(at, word()); break; case 2: s.replace(at, n, noise(1 + below(8))); break; default: s.insert(at, s.substr(at, n)); break; }
    }
    return s;
}
std::string in_front(const std::string& s, int kind) {  // something in front of each line
    std::string all;
    int line = kind == 3 ? 7 + below(990) : 1;
    for (size_t at = 0; at < s.size();) {
        const size_t end = std::min(s.find('\n', at), s.size() - 1) + 1;
        char head[32];
        switch (kind) {
            case 0: std::snprintf(head, sizeof head, "%d. ", line); break;
            case 1: std::snprintf(head, sizeof head, "> "); break;
            case 2: std::snprintf(head, sizeof head, "%6d\t", line); break;
            case 3: std::snprintf(head, sizeof head, "%04d: ", line); break;
            case 4: std::snprintf(head, sizeof head, "- "); break;
            default: std::snprintf(head, sizeof head, "    "); break;
        }
        all += head + s.substr(at, end - at);
        at = end; ++line;
    }
    return all;
}
struct Request { Ids prompt, answer; };
std::map<std::string, int> kinds;
Request request() {
    std::string p, a;
    Request q;
    for (int i = below(3); i > 0; --i) p += sentence();
    const int kind = below(12);
    if (kind < 4) {
        ++kinds["records"];
        Table t = table();
        std::vector<int> order(t.keys.size()), all, some;
        for (size_t i = 0; i < order.size(); ++i) order[i] = int(i);
        for (size_t i = 0; i < t.rows.size(); ++i) { all.push_back(int(i)); if (below(8) || i < 2) some.push_back(int(i)); }
        auto other = order; auto keys = t.keys;
        if (below(3)) std::shuffle(other.begin(), other.end(), rng);
        if (below(3) == 0 && other.size() > 2) other.pop_back();
        if (below(2)) for (auto& k : keys) if (below(2)) k = one(kWords);
        if (below(4) == 0) for (int i = below(200); i > 0; --i) p += one(kTowns) + ";" + std::to_string(below(1000)) + ";" + one(kNames) + "\n";
        p += records(t, order, t.keys, below(8), all, below(4) != 0);
        if (below(3) == 0) p += sentence();
        a = records(t, other, keys, below(8), below(3) ? all : some, below(2) != 0);
        if (below(3) == 0) a = in_front(a, below(6));
        if (below(4) == 0) a = changed(a, 1 + below(4));
    } else if (kind < 6) {
        ++kinds["code"];
        std::string c = code();
        for (int i = below(3); i > 0; --i) c += code();
        p += c; a = c;
        for (int i = 1 + below(3); i > 0; --i) { const std::string from = one(kWords); replace(a, from, below(3) ? one(kWords) + "_new" : below(2) ? "" : one(kNames)); }
        if (below(3) == 0) replace(a, "    ", "\t");
        if (below(3) == 0) a = in_front(a, below(6));
    } else if (kind < 8) {
        ++kinds["lines"];
        std::string s;
        for (int i = 4 + below(14); i > 0; --i) s += sentence();
        if (below(3) == 0) { p += in_front(s, below(6)); a = s; } else { p += s; a = in_front(s, below(6)); }
        if (below(3) == 0) a = changed(a, 1 + below(5));
    } else if (kind == 8) {
        ++kinds["counts"];
        const int from = below(4) ? below(300) : below(2) ? 999990 : -5, by = below(3) ? 1 : 1 + below(300) - 150, digits = below(6);
        for (int i = 0; i < 24; ++i) {
            char line[96];
            std::snprintf(line, sizeof line, "%s%0*d, \"%s\", %d;\n", below(2) ? "" : "item ", digits, from + i * by, "open", 5000 - 7 * i);
            (i < 3 ? p : a) += line;
        }
    } else if (kind == 9) {
        ++kinds["noise"];
        std::string s = noise(100 + below(600));
        p += s;
        while (a.size() < 400) { const size_t at = size_t(below(int(s.size()))); a += s.substr(at, size_t(1 + below(120))); if (below(3) == 0) a += noise(below(12)); }
    } else {
        ++kinds[kind == 10 ? "tokens" : "messages"];
        // Tokens, of which some have no text. An answer may hold what starts the next message.
        std::vector<Ids> parts;
        for (int i = 3 + below(5); i > 0; --i) {
            Ids part;
            for (int n = 3 + below(40); n > 0; --n) {
                if (kind == 10 && below(2)) part.push_back(below(4) ? below(300) : below(129280));
                else if (below(6) == 0) part.push_back(below(4) ? specials[size_t(below(int(specials.size())))] : 128799 + below(8));
                else for (const int32_t id : tokens((below(5) ? " " : "\n") + word())) part.push_back(id);
            }
            if (below(3) == 0) part.push_back(1);
            parts.push_back(part);
        }
        q.prompt = tokens(p);
        for (const auto& part : parts) q.prompt.insert(q.prompt.end(), part.begin(), part.end());
        while (q.answer.size() < 200) {
            Ids part = parts[size_t(below(int(parts.size())))];
            for (int i = below(3); i > 0 && !part.empty(); --i) { const auto at = part.begin() + below(int(part.size())); if (below(2)) part.erase(at); else *at = specials[size_t(below(int(specials.size())))]; }
            q.answer.insert(q.answer.end(), part.begin(), part.end());
        }
        return q;
    }
    if (below(4) == 0) a = sentence() + a;
    if (below(6) == 0) a += a.substr(0, 1500);
    if (below(40) == 0) p.clear();
    q.prompt = tokens(p); q.answer = tokens(a);
    if (below(30) == 0) q.prompt.clear();
    return q;
}

// Starts the program and asks for DeepSeek's vocabulary.
void start(const char* program) {
    std::signal(SIGPIPE, SIG_IGN);
    int in[2], out[2];
    if (pipe(in) || pipe(out)) fail("no pipes");
    if (fork() == 0) {
        dup2(in[0], 0); dup2(out[1], 1);
        for (const int file : {in[0], in[1], out[0], out[1]}) close(file);
        execl(program, program, static_cast<char*>(nullptr));
        std::_Exit(127);
    }
    close(in[0]); close(out[1]); to_program = in[1]; from_program = out[0];
    std::string question; put(question, 0);
    const std::string vocabulary = ask(question);
    for (size_t at = 0; at < vocabulary.size();) { const uint32_t n = number(vocabulary, at); texts.push_back(vocabulary.substr(at + 4, n)); at += 4 + n; }
    for (size_t id = 0; id < texts.size(); ++id) { if (texts[id].empty()) specials.push_back(int32_t(id)); else if (texts[id].size() == 1) bytes[texts[id]] = int32_t(id); }
    if (texts.size() != 129280 || bytes.size() != 256 || specials.empty()) fail("not DeepSeek's vocabulary");
}
}  // namespace
}  // namespace edits_play
