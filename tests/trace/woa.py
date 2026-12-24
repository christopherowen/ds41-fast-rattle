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


# traced.rs uses ROWS + 4 rows and layers/mod.rs reserves SHARED_JOINED bytes per row.
JOINED = f'd_q_local+{(16384 + 4) * 32768}'


def handoff(rank, before, launch, after):
    """For the changed wo_a, verify the wave and the wo_b that reads its result."""
    prefix, _, args = launch.partition('launch decode_64x32_codes grid 32x2 block 512 (')
    if prefix not in ('', '| ', '> ') or not args.endswith(') on stream\n'):
        sys.exit(f'unexpected wo_a launch: {launch}')
    a = args.removesuffix(') on stream\n').split(', ')
    m = int(a[12])
    layer = int(a[4].split('.')[1])
    name = f'layers.{layer}.attn'
    if not 0 <= layer < 40 or not 49 <= m <= 64:
        sys.exit(f'unexpected wo_a tile: {launch}')
    if before != f'{prefix}ring wave_begin ({m}, 1, 0) on stream\n':
        sys.exit(f'unexpected wave before wo_a: {before}')
    codes = re.fullmatch(r'd_q_local\+(\d+)', a[8])
    if a[8] != JOINED or not codes or a[10] != f'd_q_local+{int(codes[1]) + m * 2048}':
        sys.exit(f'noncontiguous wo_a result: {launch}')
    if (a[:8:2] != ['d_act_fp8', 'd_act_scale', name + '.wo_a.weight', name + '.wo_a.scale'] or
        list(map(int, a[1:12:2])) != [m * 512, m * 256, 2097152, 32768, m * 512, m * 64] or
        list(map(int, a[12:])) != [m, 1024, 128, rank * 2048, 0, 128, 256, 128, 2048, 1024, 1024]):
        sys.exit(f'unexpected wo_a inputs or dimensions: {launch}')
    start = f'{prefix}launch sent_64 grid 320 block 256 ('
    if not after.startswith(start) or not after.endswith(') on stream\n'):
        sys.exit(f'unexpected launch after wo_a: {after}')
    b = after.removeprefix(start).removesuffix(') on stream\n').split(', ')
    # Compare the entire sent_64 call, including the ring handles and final controls.
    expected = [a[8], m * 128, a[10], m * 64, name + '.wo_b.weight', 2621440,
                name + '.wo_b.scale', 40960, 'ring_control', 1, 'ring_state', 1,
                'd_wormhole_wave_sync', 1, 'ring_control', 65536, 0, 0, 0, 1, 0,
                m, 5120, 64, 0, rank * 64, 256, 64, 0, 5120, 0, 0, 1]
    if b != list(map(str, expected)):
        sys.exit(f'wo_b does not consume this wo_a: {after}')
    return m, layer, prefix


# These are the boundary passes in traced.rs. At 48 slots the graph already exists.
BOUNDARIES = {
    'decode_48_rows': ('| ', '> '), 'decode_48_slots': ('> ',),
    'decode_49_rows': ('',), 'decode_49_slots': ('',),
    'decode_64_rows': ('| ', '> '), 'decode_64_slots': ('| ', '> '),
    'decode_65_rows': ('',),
}


def boundary(groups, phase, line, rank):
    if phase not in BOUNDARIES or '.attn.wo_a.weight,' not in line or 'launch ' not in line:
        return
    prefix, _, launch = line.partition('launch ')
    shape, _, body = launch.partition(' (')
    args = body.partition(') on ')[0].split(', ')
    m = int(phase.split('_')[1])
    expected = {48: 'coded_48_wide_early grid 32x2 block 384 overlaps',
                65: 'decode_96x32_codes grid 32x2 block 384'}.get(m, 'decode_64x32_codes grid 32x2 block 512')
    if (prefix not in BOUNDARIES[phase] or shape != expected or len(args) != (24 if m == 48 else 23)
            or (m == 48 and args[-1] != '2') or (m in (48, 65) and args[8] != JOINED)
            or args[12] != str(m) or args[15] != str(rank * 2048)):
        sys.exit(f'{phase}: wrong default projection: {line}')
    groups[phase, prefix].append(args[4])


def coverage(groups):
    expected = [f'layers.{i}.attn.wo_a.weight' for i in range(40)]
    for phase, prefixes in BOUNDARIES.items():
        for prefix in prefixes:
            if groups[phase, prefix] != expected:
                sys.exit(f'{phase}: incomplete or reordered wo_a layers for {prefix or "direct"}')


def compare(rank, original, wide):
    changed = collections.Counter()
    counts = calls(original)
    phase = None
    groups = collections.defaultdict(list)
    previous = ''
    pending = None
    layers = collections.defaultdict(list)
    for i, (a, b) in enumerate(itertools.zip_longest(records(original), records(wide)), 1):
        if a is None or b is None: sys.exit(f'only one trace reaches record {i}')
        if pending:
            before, launch = pending
            m, layer, prefix = handoff(rank, before, launch, a)
            if phase not in (f'decode_{m}_rows', f'decode_{m}_slots'):
                sys.exit(f'unexpected wo_a in {phase}')
            layers[phase, prefix].append(layer)
            pending = None
        if a.startswith('== '): phase = a[3:].strip()
        boundary(groups, phase, a, rank)
        want = projection(a, rank)
        if want != a:
            pending = previous, a
            changed[phase] += 1
            if not a.startswith('> '):  # Replaying a graph doesn't call cuLaunchKernel again.
                counts['cuLaunchKernel'] -= 1
                counts['cuLaunchKernelEx'] += 1
        previous = a
        if b != want: sys.exit(f'{phase}, record {i}: expected {want}got {b}')
    if pending: sys.exit('missing wo_b')
    for group, actual in layers.items():
        if actual != list(range(40)): sys.exit(f'{group}: unexpected wo_a layers {actual}')
    coverage(groups)
    for rows in (49, 64):
        for kind in ('rows', 'slots'):
            if not changed[f'decode_{rows}_{kind}']: sys.exit(f'no wo_a for {rows} {kind}')
    if phase != 'stop' or counts != calls(wide): sys.exit('incomplete trace or unexpected driver call counts')
    ranks.end(False, f'{i} records, {sum(changed.values())} wide wo_a launches including replays')


if __name__ == '__main__': compare(ranks.each(), *sys.argv[1:])
