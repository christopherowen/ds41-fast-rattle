"""Send whole scored passes to follow_run and compare with the pinned incremental loop."""
import csv
import struct
import subprocess
import sys

if not __debug__:
    raise RuntimeError('The fixture requires assertions')


def pack(*words):
    return struct.pack('<' + 'I'*len(words), *(0xffffffff if n == -1 else n for n in words))


def text(s):
    return pack(len(s)) + s.encode('ascii')


def schema(t):
    if isinstance(t, bool):
        return pack(1, t)
    if isinstance(t, int):
        return pack(2) + text(str(t))
    if isinstance(t, str):
        return pack(3) + text(t)
    return pack(5, len(t)) + b''.join(text(k) + schema(v) for k, v in t.items())


def start(kind, count, route=False):
    spec = {1: {'type': 'number'}, 4: {'type': 'object', 'properties': {}, 'additionalProperties': False}}.get(
        kind, {'type': 'array', 'items': {'type': 'boolean'}, 'minItems': 1, 'maxItems': 1})
    return schema(spec) + pack(100 if kind in (2, 5) else -1, int(route), -1, count)


def numbers(s):
    return [] if s == '-' else list(map(int, s.split(',')))


def step(budget, drafts, words, prior=0, inject=-1):
    return pack(budget, prior, inject, len(drafts), *drafts, len(words), *words)


def rows(*tokens):
    return [word for t in tokens for word in (t, 0, 0)]


def answer(accepted, tokens, reason, mask=()):
    assert len(mask) == (0 if reason else 4)
    return pack(0, accepted, len(tokens), *tokens, reason) + (b'' if reason else pack(1, *mask))


def winners(c):
    words = []
    for row in c['rows'].split(','):
        token, bits = map(int, row.split(':'))
        words.extend((token, bits & 0xffffffff, bits >> 32))
    return words


def record(c):
    drafts = numbers(c['draft'])
    words = winners(c)
    assert len(words) == 3*(1+len(drafts))
    budget = int(c['budget'])
    request = step(budget, drafts, words, int(c['prior']))
    # The loop also accepts fixtures the scheduler cannot submit. A valid score with
    # no winning token (248) is another invalid wire reply. Test refusal separately.
    if len(drafts) >= budget:
        return request, pack(7), 'plan'
    if int(c['id']) == 248:
        assert words == [-1, 0, 0]
        return request, pack(7), 'missing'
    accepted, reason, cause = (int(c[key]) for key in ('accepted', 'reason', 'cause'))
    assert int(c['primary']) == accepted and not (reason and cause)
    result = answer(accepted, numbers(c['emitted']), cause+2 if cause else reason, numbers(c['mask']))
    return request, result, 'compared'


def generate(cases, cut):
    keys = {31:'[', 32:'1', 63:'2', 64:'true', 65:'x', 95:'false', 96:']', 100:'</think>', 12:'}', 127:'{'}
    if cut:
        del keys[64], keys[95]
    prefix = pack(128) + b''.join(text(keys.get(i,'')) for i in range(128)) + pack(1)
    data, expected, ids = bytearray(prefix), bytearray(), []

    def add(name, kind, *steps, route=False):
        ids.append((len(expected), name))
        data.extend(start(kind, len(steps), route))
        for request, result in steps:
            data.extend(request)
            expected.extend(result)
        expected.extend(pack(9))

    def pair(i):
        request, result, category = record(cases[i])
        assert category == 'compared'
        return request, result

    for i, c in cases.items():
        kind = int(c['kind'])
        if (kind in (3, 5)) != cut:
            continue
        request, result, _ = record(c)
        if c['before'] == '-':
            add(i, kind, (request, result))
        else:
            # 260 and 261 start with pre-advanced C++ hooks. Reconstruct their
            # states from separate captured passes. The last three are live pairs.
            previous = {260:266, 261:93, 263:262, 265:264, 267:266}[i]
            first = cases[previous]
            assert first['kind'] == c['kind'] and first['before'] == '-' and first['stop'] == '0'
            assert first['emitted'] == c['before']
            assert int(first['budget']) - len(numbers(c['before'])) == int(c['budget'])
            add(i, kind, pair(previous), (request, result))

    if not cut:
        # 264 committed '['. A fresh session, or one advanced by any row of the
        # refused pass, cannot accept 265's 'true' and ']' as the next two tokens.
        invalid = {
            'no bonus room': step(1, [64], rows(64, 96)),
            'short': step(2, [64], rows(64)),
            'bad draft': step(2, [128], rows(64, 96)),
            'bad later winner': step(2, [64], rows(64, 128)),
            'absent with valid score': step(2, [64], rows(64, -1)),
            'present with infinity': step(2, [64], rows(64) + [96, 0, 0x7ff00000]),
        }
        for label, bad in invalid.items():
            add(label, 0, pair(264), (bad, pack(7)), pair(265))
        # The whole reply must be well formed, including a row after a mismatch.
        add('unused suffix', 0, (step(3, [95], rows(31, 128)), pack(7)), pair(264), pair(265))
        for n in (8, 9):
            tokens = [65]*(n+1)
            add(f'draft count {n}', 2, (step(n+1, tokens[:-1], rows(*tokens)),
                                       answer(n, tokens, 2) if n == 8 else pack(7)))
        for i in range(4):
            result = answer(i, [31,64][:i], 3) if i < 3 else answer(2, [31,64,96], 1)
            add(f'inject {i}', 0, (step(3, [31,64], rows(31,64,96), inject=i), result))
        # Put the second pass of two live C++ pairs behind an independently
        # recorded failed row. Only the target's own winners may advance it.
        neighbor = winners(cases[245])
        assert neighbor == [-1, 0, 0x7ff00000]
        for i in (263, 265):
            c = cases[i]
            assert c['before'] == '31' and c['budget'] == '2' and c['prior'] == '0'
            request = step(2, numbers(c['draft']), neighbor + winners(c))
            add(f'route {i}', 0, pair(i-1), (request, pair(i)[1]), route=True)
    return data, expected, ids, prefix


def main(program):
    records = list(csv.DictReader(sys.stdin, delimiter='\t'))
    assert [int(c['id']) for c in records] == list(range(1,270))
    cases = {int(c['id']): c for c in records}
    counts = [record(c)[2] for c in records]
    assert (counts.count('compared'), counts.count('plan'), counts.count('missing')) == (175, 93, 1)
    for cut in (False, True):
        data, expected, ids, prefix = generate(cases, cut)
        actual = subprocess.check_output([program], input=data, timeout=120)
        if actual != expected:
            at = next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b), min(len(actual),len(expected)))
            pos, case = next(item for item in reversed(ids) if item[0] <= at)
            raise SystemExit(f'case {case} byte {at-pos}: got {actual[at:at+12].hex()}, expected {expected[at:at+12].hex()}')
        if not cut:
            packet = prefix + start(0, 1) + step(2, [], rows(31))
            for partial in [packet[:-i] for i in range(1,17)] + [packet[:-16] + pack(4) + packet[-12:]]:
                assert subprocess.check_output([program], input=partial, timeout=10) == pack(7, 9)
    print('173 C++ comparisons, 2 with reconstructed prefixes, 94 input refusals, '
          '2 routed continuations, 7 retries, 6 other controls and 17 truncated frames matched')


if __name__ == '__main__':
    main(sys.argv[1])
