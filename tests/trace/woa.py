"""Compare mover traces without and with wide-wo-a: woa.py rust.{rank}.txt wide.{rank}.txt

First compare the default build with the pinned ds41-fast using compare.py. This checks the one change
since that pin, including the graph captures and replays, not the contents of the buffers.
"""
import collections, itertools, re, sys
import ranks


def records(path):
    with open(path) as trace:
        for line in trace:
            yield line
            if line == '== stop\n': break
        # Buffers can go away in different orders. Keep each run of frees or unmaps, including duplicates.
        for releasing, lines in itertools.groupby(trace, lambda line: line.startswith(('free ', 'unmap '))):
            yield from sorted(lines) if releasing else lines


def calls(path):
    with open(path + '.calls') as counts:
        return {name: int(n) for name, n in map(str.split, counts)}


def projection(line, rank):
    prefix, sep, rest = line.partition('launch decode_64x32_codes ')
    if not sep: return line
    shape, args = rest.split(' (')
    args, stream = args.split(') on ')
    fields = args.split(', ')
    if len(fields) != 23: sys.exit(f'unexpected original projection: {line}')
    if not 49 <= int(fields[12]) <= 64: return line
    if not re.fullmatch(r'layers\.\d+\.attn\.wo_a\.weight', fields[4]): return line
    if shape != 'grid 32x2 block 512' or int(fields[15]) != rank * 2048:
        sys.exit(f'unexpected original projection: {line}')
    # Both scale inputs now count words of eight bytes. The last argument is the local group count.
    for at in (3, 7):
        words, tail = divmod(int(fields[at]), 8)
        if tail: sys.exit(f'incomplete scale word: {line}')
        fields[at] = str(words)
    fields.append('2')
    return f'{prefix}launch coded_64_wide_early {shape} overlaps ({", ".join(fields)}) on {stream}'


def compare(rank, original, wide):
    changed = collections.Counter()
    counts = calls(original)
    phase = None
    for i, (a, b) in enumerate(itertools.zip_longest(records(original), records(wide)), 1):
        if a is None or b is None: sys.exit(f'only one trace reaches record {i}')
        if a.startswith('== '): phase = a[3:].strip()
        want = projection(a, rank)
        if want != a:
            changed[phase] += 1
            if not a.startswith('> '):  # Replaying a graph doesn't call cuLaunchKernel again.
                counts['cuLaunchKernel'] -= 1
                counts['cuLaunchKernelEx'] += 1
        if b != want: sys.exit(f'{phase}, record {i}: expected {want}got {b}')
    for rows in (49, 64):
        for kind in ('rows', 'slots'):
            if not changed[f'decode_{rows}_{kind}']: sys.exit(f'no wo_a for {rows} {kind}')
    if phase != 'stop' or counts != calls(wide): sys.exit('incomplete trace or unexpected driver call counts')
    ranks.end(False, f'{i} records, {sum(changed.values())} wide wo_a launches including replays')


if __name__ == '__main__': compare(ranks.each(), *sys.argv[1:])
