"""Whether a kernel leaves work out when it has fewer blocks than work: one_block.py CRATE [NAME...]

ds41-fast limits the blocks of many launches, and those kernels go round: a block does the work that has its number, and then that of the
block after the last. A port that does its work only once leaves the rest out. All else looks right then, and the traces are equal.

So this runs each test of the crate again with a single block in the grid's first dimension, and then with a single one in the second, for
the C++ and for ours. A test fails if the results differ, unless our kernel does all its work so. `MAY_DIFFER` has the exceptions. Each has a
relation between the arguments and the grid without which nothing may be launched, and that is tried: with the fewest blocks that it allows,
the kernel has to do all its work, and with one less in a dimension it may not. An exception that isn't needed any more fails too.

Kernels that leave something out just as the C++ does pass for now, and their names are printed as OPEN. See README.md.

If blocks hand something over (`handover`), then the launch also runs with all blocks but one. Where the last block does something for all,
nobody may do it then.

At the end come the names of the tests that say nothing, since one block does all the work of their cases in one round.

RECORDINGS has traces of the mover, if there are any: each launch in them has to keep to the relations that nothing refuses yet."""
import glob, importlib, os, re, sys
import numpy as np
import ptx

LIMIT = 20_000_000_000
MANY = 100_000  # So many blocks that each has only one round.

# {crate: {test: relations}}, each written as in `requires`. REFUSED stands for those in the kernel's source, which the launcher looks at: a
# `requires` that names the grid, or `writes_all_elems`. All others wait until cuda-oxide knows the grid in `requires`, and go there then.
# With ROOM they ask for more than the work needs, since no argument says how much of a buffer is in use.
# With OTHER the C++ leaves work out in the same cases, but other work, since it numbers the blocks by the grid that it gets. Nothing refuses
# too few blocks of these.
REFUSED = ()
ROOM = 'room'
OTHER = 'other'
MAY_DIFFER = {
    'core': {
        'embed_tokens': ('80 <= grid.x', 'tokens.len() <= grid.y'),  # A block writes to one of the four streams, and in the C++ to all.
        'project': ('rows <= grid.x',),  # A block for each row, as in the C++, which has them in the second dimension.
        # A row of blocks for each stream of a row, and in the C++ for each row of the image, which goes to all four streams.
        'place_image': ('20 <= grid.x', '4 * sources.len() <= grid.y'),
        'snapshot_win_ring': ('40 * rows <= grid.x',),  # A block for each row of a layer. The C++ has two, in three dimensions.
        'restore_win_ring': ('40 * rows <= grid.x',),
    },
    'streams': {
        'cast': REFUSED, 'swiglu_split': REFUSED, 'add_ranks': REFUSED,
        # A thread for each value, where the C++ has rows in the second dimension.
        'add_bias': ('values.len() <= 256 * grid.x',), 'add_branch': ('to.len() <= 256 * grid.x',), 'cast_add_bias': ('to.len() <= 256 * grid.x',),
        'swiglu': ('out.len() <= 256 * grid.x',), 'gelu': ('values.len() <= 256 * grid.x',),
        # The C++ goes round in these.
        'pack_output': ('packed.len() <= 256 * grid.x',), 'unpack_output': ('528 * rows <= 256 * grid.x',),
        'pack_activations': ('rows * wide <= 256 * grid.x',), 'unpack_activations': ('rows * wide <= 256 * grid.x',),
        # No relation can name the counts in a buffer, but none is over `room`.
        'pack_stream_rows': ('2561 * room <= 256 * grid.x', '4 <= grid.y'), 'unpack_stream_rows': ('2561 * room <= 256 * grid.x', '4 <= grid.y'),
    },
    'attention': {
        # The kernel after it gets too few keys if blocks of this one are missing, and what it does then depends on the order.
        'filter_keys': ('parts <= grid.x', 'positions.len() <= grid.y'),
        # The C++ has the splits, the heads and the rows in three dimensions.
        **{f'attend_{n}{kind}{early}': (f'heads * splits <= {n} * grid.x', 'positions.len() <= grid.y')
           for n in (4, 8, 16) for kind in ('', '_shared', '_fine') for early in ('', '_early') if (n, kind) != (16, '_shared')},
        **{f'attend_{n}_in_turn{fine}': (f'heads <= {n} * grid.x', 'positions.len() <= grid.y') for n in (4, 8) for fine in ('', '_fine')},
        # The C++ has the blocks of a product in two dimensions, columns and rows. This is too few if both numbers of blocks were rounded up. For
        # that the kernel would have to get them as arguments.
        **{it: ('rows * columns <= 16384 * grid.x', 'all_columns <= group_columns * grid.y') for it in ('project_groups', 'project_groups_once')},
    },
    'draft_body': {
        # The C++ has the 24 products and their eight parts in two dimensions.
        'project_streams_wide': ('192 <= grid.x',), 'project_streams_narrow': ('192 <= grid.x',),
        # Ours take the number of shares of the vocabulary as an argument, and the C++ makes one for each block.
        **{f'best_token_{n}': ('parts <= grid.x', f'drafts <= {n} * grid.y') for n in (1, 8, 16)},
    },
    'draft_head': {
        # The C++ has the groups in the third dimension, and here they are next to each other.
        **{f'grouped{n}': ('columns * groups <= 32 * grid.x', f'rows <= {n} * grid.y') for n in (8, 16, 32)},
        'forget': ('weights.len() <= 256 * grid.x', 'biases.len() <= 256 * grid.x'),  # A thread for each 16 bytes. The C++ goes round.
    },
    'moe': {
        # The C++ takes the rows of tiles from the grid, and ours from the number of rows. No argument says how many groups there are.
        **{f'coded_{n}x{n}{kind}': (OTHER,) for n in (64, 128) for kind in ('', '_bf16', '_codes')},
    },
    'prefill': {
        'pool_pairs': ('pooled.len() <= 256 * grid.x',), 'pool_pairs of two ranks': ('pooled.len() <= 256 * grid.x',),  # A thread for each value. The C++ has pairs in the second dimension.
        # The C++ takes the rows of tiles from the grid, and ours get them as an argument. No argument says how many groups there are.
        'dense_bf16': (OTHER,), 'dense_f32': (OTHER,), 'dense_codes': (OTHER,), 'send_middle': (OTHER,),
        'tile_scales': ('tiled.len() <= 256 * grid.x',),  # A thread for each word, as in the C++, but in another order.
        # A block for each row, as in the C++, which has them in the second dimension. At most 128 have work.
        'commit_window': ('128 <= grid.x',), 'keep_window': ('128 <= grid.x',),
        # The C++ goes round in these.
        'deal_streams': ('4 * capacity <= grid.x', ROOM), 'gather_streams': ('mix.len() <= grid.x', ROOM), 'share_streams': ('my_mix.len() <= grid.x',),
        'pack_streams_and_mixes': ('mix.len() <= grid.x',), 'unpack_streams_and_mixes': ('mix.len() <= grid.x',),
        'deal_middle': ('packed.len() <= 256 * grid.x',), 'unpack_routed': ('rows <= grid.x',), 'deal_wide': ('4 * stride <= grid.x',),
        'share_queries': ('my_rows <= 2 * grid.x',), 'deal_queries': ('packed.len() <= 256 * grid.x', ROOM), 'unpack_queries': ('rows <= grid.x',),
        # Ours have as many shares of the words as there are places for them. The C++ makes as many as it has blocks.
        'count_bits': ('counts.len() <= grid.x',), 'list_bits': ('places.len() <= grid.x',),
        # Ours go round too, but take the number of blocks as an argument.
        'sum_words': ('blocks == grid.x',), 'sum_pages': ('blocks == grid.x',), 'drop_lines': ('blocks == grid.x',),
    },
}


def three(it): it = tuple(it) if hasattr(it, '__len__') else (it,); return (it + (1, 1))[:3]


def resized(grid, blocks, axis): grid = list(three(grid)); grid[axis] = blocks; return tuple(grid)
def one_row(grid): return (three(grid)[0], 1, 1)


def run(calls, buffers, links, first={}, without={}, limit=LIMIT, rows=()):
    """What the launches of (module, call) leave, and how many instructions ran. `first` has the blocks in the first dimension, for launches that get others
    than the test says, `without` a block that is left out, and `rows` has the launches that get a single row of blocks."""
    ran = 0; mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links)
    for nth, (module, it) in enumerate(calls):
        for a in it.args:
            if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
        for a, n in it.aligned.items(): module.align(it.name, a, n)
        x, y, z = one_row(it.grid) if nth in rows else three(it.grid); few = first.get(nth); blocks = [k * few for k in range(y * z)] if few == MANY else None if few else [k for k in range(x * y * z) if k != without[nth]] if nth in without else it.only
        ran += module.run(it.name, (few or x, y, z), it.block, it.args, mine, it.shared, only=blocks, sets=it.sets, jobs=it.jobs, limit=limit)
    return ptx.unlinked(mine, links), ran


def split(text):
    """The parts between the commas that aren't in brackets."""
    out, depth = [''], 0
    for c in text:
        depth += (c in '([{<') - (c in ')]}>')
        if c == ',' and depth == 0: out.append('')
        else: out[-1] += c
    return [it.strip() for it in out if it.strip()]


def macro_of(text, kernel):
    """The body of the macro that makes a kernel, if one does."""
    def body(name):
        found = re.search(rf'^macro_rules! {name} \{{.*?^\}}', text, re.S | re.M); inner = found and not re.search(r'\bpub fn ', found[0]) and re.search(r'^ +(\w+)! \{', found[0], re.M)
        return body(inner[1]) if inner else found and found[0]
    for call in re.finditer(r'^(\w+)! ?[{(].*?^[})]', text, re.S | re.M):
        if re.search(rf'\b{kernel}\b\s*[,;}}]', re.sub(r'//.*', '', call[0])): return body(call[1])


def source(crate, kernel):
    """The attributes of a kernel, and the names of its arguments with whether they are slices."""
    texts = [open(path).read() for path in sorted(glob.glob(f'{os.environ["RUST"]}/{crate}/src/**/*.rs', recursive=True))]
    found = [(text, at) for text in texts if (at := re.search(rf'\bpub fn {kernel}\s*\(', text))]
    found = found or [(made, re.search(r'\bpub fn \$?\w+\s*\(', made)) for text in texts if (made := macro_of(text, kernel))]
    for text, at in found[:1]:
        end = re.compile(r'\)\s*\{').search(text, at.end()); args = split(text[at.end():end.start() if end else at.end()] or '?')
        args = [re.sub(r'^(#\[\w+\]\s*)?(mut )?', '', it).split(':', 1) for it in args]
        if any(len(it) != 2 or not it[0].strip().isidentifier() for it in args): raise ptx.Wrong(f'the arguments of {kernel} can\'t be read from the source')
        return text[:at.start()].rsplit('\n\n', 1)[-1], [(name.strip(), bool(re.match(r'\s*(&(mut )?\[|DisjointSlice)', kind))) for name, kind in args]
    raise ptx.Wrong(f'the source has no `pub fn {kernel}`')


def in_source(attributes):
    """The relations with the grid that the launcher looks at."""
    found = re.search(r'requires = \((.*?)\)\)?\]', attributes, re.S); out = [it for it in split(found[1]) if 'grid.' in it] if found else []
    whole = re.search(r'writes_all_elems\(([^)]*)\)', attributes)
    if whole and 'domain = 1' in attributes: out += [f'{it}.len() <= grid.x * block.x' for it in split(whole[1])]
    return out


def holds(relation, grid, block, lengths, numbers):
    """Whether a relation is true for a launch."""
    def value(it):
        if it[1]: return str(dict(grid=grid, block=block)[it[1]]['xyz'.index(it[2])])
        if it[3]: return str(lengths[it[3]])
        return str(numbers[it[4]])
    return bool(eval(re.sub(r'\b(?:(grid|block)\.([xyz])|(\w+)\.len\(\)|([A-Za-z_]\w*))', value, relation), {'__builtins__': {}}))


def arguments(rust, names, call, buffers):
    """The lengths and the numbers that a launch gives a kernel, as `Module.run` does."""
    lengths, numbers, params = {}, {}, iter(rust.params(call.name))
    for (name, is_slice), arg in zip(names, call.args):
        size = next(params)[4]
        if not is_slice: numbers[name] = arg; continue
        next(params); b = buffers[arg.name]; lengths[name] = (b.nbytes - arg.offset) // (size if size > 1 else b.itemsize) if arg.length is None else arg.length
    return lengths, numbers


def fewest(rust, relations, names, call, buffers, axis):
    """The fewest blocks in a dimension that the relations allow."""
    lengths, numbers = arguments(rust, names, call, buffers); there = three(call.grid)[axis]
    def ok(n): return all(holds(it, resized(call.grid, n, axis), three(call.block), lengths, numbers) for it in relations)
    if not ok(there): raise ptx.Wrong(f'{call.name} with {call.grid} blocks isn\'t allowed by {relations}, and the test launches it so')
    low, high = 0, there  # Not allowed, and allowed.
    while high - low > 1: at = (low + high) // 2; low, high = (low, at) if ok(at) else (at, high)
    return high


def cases_of(make, cases):
    for sizes in cases:
        buffers, theirs, ours, *rest = make(np.random.default_rng(0), **sizes); loose = rest[0] if rest else (); links = rest[1] if len(rest) > 1 else {}
        yield sizes, buffers, *([it] if isinstance(it, ptx.Call) else it for it in (theirs, ours)), loose, links


def hangs(end): return isinstance(end, ptx.Wrong) and 'no end after' in str(end)
def stops(end): return isinstance(end, ptx.Wrong) and 'trap [' in str(end)


def ends_of(go, theirs, ours, limit):
    """What both leave, or how they end. A warp that waits for another block runs on, and how long that takes is chance. So if only one of them
    doesn't end, it gets more time."""
    def end(calls, limit):
        try: return go(calls, limit)
        except ptx.Wrong as e: return e
    ends = [end(calls, limit) for calls in (theirs, ours)]
    for more in 8, 64:
        if hangs(ends[0]) != hangs(ends[1]): ends = [end(calls, more * limit) if hangs(it) else it for calls, it in zip((theirs, ours), ends)]
    return ends


def whole_ones(ends):
    for it in ends:
        if isinstance(it, ptx.Wrong): raise it
    return ends


class Seen:
    """What one block does in the cases of a test, or one row of blocks. If a case launches several kernels, then each of them gets one block in its turn,
    and all others are the C++ ones. If the C++ does the same in fewer launches or in more, then all of its launches get one, and of ours that of the kernel
    that the test is named after, if there is one. `leaves` and `differs` have what each dimension has shown."""
    def __init__(self, name, cpp, rust, make, cases):
        self.differs, self.leaves, apart, same = [None, None], [None, None], [None, None], [0, 0]; self.also = True; self.hangs = self.stops = False; self.rounds = [0, 0]; self.blocks = 1
        for sizes, buffers, theirs, ours, loose, links in cases_of(make, cases):
            self.blocks = max(self.blocks, *(max(three(it.grid)[:2]) for it in ours)); self.names = ', '.join(sorted({it.name for it in theirs}))
            theirs, ours = [(cpp, it) for it in theirs], [(rust, it) for it in ours]; whole, ran = run(ours, buffers, links); self.limit = 10 * ran + 1_000_000; went = [False, False]
            def differ(a, b): return next((it for it in buffers if it not in loose and not np.array_equal(a[it], b[it])), None)
            one = len(ours) == len(theirs); each = [([k], [k]) for k in range(len(ours))] if one else [(range(len(theirs)), [k for k, (_, it) in enumerate(ours) if it.name == name] or range(len(ours)))]
            for axis, (cut, turns) in [(axis, turns) for axis in (0, 1) for turns in each]:
                if axis and all(three(ours[k][1].grid) == one_row(ours[k][1].grid) for k in turns): continue
                def go(calls, limit, first=1): at = cut if calls is theirs else turns; return run(calls, buffers, links, {} if axis else {k: first for k in at}, limit=limit, rows=at if axis else ())[0]
                mixed = [mine if k in turns else other for k, (mine, other) in enumerate(zip(ours, theirs))] if one else ours
                ends = ends_of(go, theirs, mixed, self.limit)
                if stops(ends[1]): self.stops = True; continue
                if all(hangs(it) for it in ends): self.hangs = True; continue
                a, b = whole_ones(ends)
                leaves = not any(it.only for _, it in ours) and differ(whole, b); it = differ(a, b); self.leaves[axis] = self.leaves[axis] or leaves and f'{sizes}'
                # The C++ often has groups in the third dimension that are behind each other in the second one here. That's the same order.
                grids = [[(x, y * z) for k in at for x, y, z in [three(calls[k][1].grid)]] for calls, at in ((theirs, cut), (ours, turns))]
                if grids[0] == grids[1]: self.also &= not leaves or differ(whole, a) is not None
                if not it: same[axis] += bool(leaves)
                elif grids[0] == grids[1]: self.differs[axis] = self.differs[axis] or f'case {sizes}: {it}: {ptx.differ(a[it], b[it], np.ascontiguousarray(buffers[it]))}'
                elif leaves: apart[axis] = f'case {sizes}, where {grids[0]} blocks became {grids[1]}'
                if axis: continue
                for k, (calls, full) in enumerate(((theirs, a), (mixed, b))):
                    try: went[k] |= differ(full, go(calls, self.limit, MANY)) is not None
                    except ptx.Wrong: pass  # The number of a block that isn't there goes past the end of something.
            self.rounds = [n + it for n, it in zip(self.rounds, went)]
        # If the C++ has another number of blocks in some case, then one of ours needn't do the same there.
        self.differs = [it or not n and other for it, n, other in zip(self.differs, same, apart)]


# In what the blocks left over leave, a list that is in the order in which they finished. The whole launch empties it: buffer, and where the list begins.
FINISHED = {name: ('counts', 400) for name in ('both_16', 'both_32', 'both_full', 'both_8_down', 'both_8_up', 'both_8', 'both_512_16', 'both_512_32', 'both_512_full')}


def one_short(cpp, rust, make, cases, name):
    """Leaves out the first block of each launch. If a kernel lets the last block do something for all, then nobody may do it. It has to be as in
    the C++. The first block has the same work in both, also if one counts the rest in another order. Returns how many launches were compared,
    how many don't end in either, since the others wait for that block, and how many have another number of blocks there."""
    _, buffers, theirs, ours, loose, links = max(cases_of(make, cases), key=lambda it: sum(np.prod(three(call.grid)) for call in it[3])); done = wait = other = 0
    theirs, ours = [(cpp, it) for it in theirs], [(rust, it) for it in ours]; limit = 10 * run(ours, buffers, links)[1] + 1_000_000
    for k, (_, call) in enumerate(ours):
        n = int(np.prod(three(call.grid)))
        if n == 1 or call.only: continue
        if len(ours) != len(theirs) or n != np.prod(three(theirs[k][1].grid)): other += 1; continue
        ends = ends_of(lambda calls, limit: run(calls, buffers, links, without={k: 0}, limit=limit)[0], theirs, theirs[:k] + ours[k:k + 1] + theirs[k + 1:], limit)
        if all(hangs(it) for it in ends): wait += 1; continue
        done += 1
        a, b = whole_ones(ends)
        if name in FINISHED: which, at = FINISHED[name]; a[which][at:].sort(); b[which][at:].sort()
        it = next((it for it in buffers if it not in loose and not np.array_equal(a[it], b[it])), None)
        if it: raise ptx.Wrong(f'without the first of {n} blocks it does something else than the C++: {it}: {ptx.differ(a[it], b[it], np.ascontiguousarray(buffers[it]))}')
    return done, wait, other


def meant(name, calls):
    """The launches that the relations of a test are about."""
    return calls if len(calls) == 1 else [it for it in calls if it.name == name]


def keeps_to(crate, name, relations, rust, make, cases, room):
    """Fails if a kernel leaves something out with the fewest blocks that the relations allow, or never does with one less in a dimension that they name."""
    def named(call): return relations or in_source(source(crate, call.name)[0])
    needed = [False, False]; several = [False, False]
    for sizes, buffers, _, ours, loose, links in cases_of(make, cases):
        def go():
            now, _ = run([(rust, it) for it in ours], buffers, links)
            return next((it for it in buffers if it not in loose and not np.array_equal(whole[it], now[it])), None)
        whole, _ = run([(rust, it) for it in ours], buffers, links); mine = meant(name, ours); axes = [axis for axis in (0, 1) if any(f'grid.{"xy"[axis]}' in it for it in named(mine[0]))]
        for it in mine:
            for axis in axes: it.grid = resized(it.grid, fewest(rust, named(it), source(crate, it.name)[1], it, buffers, axis), axis)
        if wrong := go(): raise ptx.Wrong(f'the relation allows {[it.grid for it in mine]} blocks in the case {sizes}, and then {wrong} isn\'t whole')
        for axis in axes:
            grids = [it.grid for it in mine]; most = max(it[axis] for it in grids); several[axis] |= most > 1
            if needed[axis] or most == 1: continue
            for it in mine: it.grid = resized(it.grid, max(1, it.grid[axis] - 1), axis)
            try: needed[axis] = go() is not None
            except ptx.Wrong as e:
                if not stops(e): raise
                needed[axis] = True
            for it, grid in zip(mine, grids): it.grid = grid
    for axis in axes:
        if not several[axis]: raise ptx.Wrong(f'no case needs more than one block in grid.{"xy"[axis]}, which the relation names')
        if needed[axis] == room: raise ptx.Wrong('the relation is exact, so ROOM is wrong' if room else f'one block less in grid.{"xy"[axis]} than the relation allows is enough in all cases')


def launches():
    """Each launch in the recordings: the kernel, its grid, its block, its arguments and the line."""
    for path in os.environ.get('RECORDINGS', '').split():
        for line in open(path):
            found = 'launch ' in line and re.search(r'\blaunch (\w+) grid (\S+) block (\S+) .*?\((.*)\) on ', line)
            if found: yield found[1], *(three(tuple(map(int, it.split('x')))) for it in (found[2], found[3])), found[4].split(', '), line


def recorded(crate, rust, waiting, others):
    """Compares the relations with each launch in the recordings. Returns how many launches each of the kernels has there, and the first ones
    that don't keep to the relations. A kernel of another crate may have the same name, but hardly as many arguments."""
    known = {it: source(crate, it)[1] for it in waiting}; seen = dict.fromkeys([*waiting, *others], 0); wrong = {}; counts = {it: len(rust.params(it)) for it in seen}
    for kernel, grid, block, args, line in launches():
        if counts.get(kernel) != len(args): continue
        seen[kernel] += 1
        if kernel not in waiting: continue
        lengths, numbers, at = {}, {}, 0
        for name, is_slice in known[kernel]:
            if is_slice: lengths[name] = int(args[at + 1])
            elif re.fullmatch(r'-?\d+', args[at]): numbers[name] = int(args[at])
            at += 1 + is_slice
        if not all(holds(it, grid, block, lengths, numbers) for it in waiting[kernel]): wrong.setdefault(kernel, line.strip()[:300])
    return seen, wrong


def main():
    crate, only = sys.argv[1], sys.argv[2:]; importlib.import_module(crate); may = MAY_DIFFER.get(crate, {})
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); cpp = {}; bad = n = 0; blind = []; both = {}; hang = []; stop = []; waiting = {}; short = [0, 0, 0]
    for name, (part, make, how) in ptx.TESTS.items():
        if only and not any(it in name for it in only): continue
        if part not in cpp: cpp[part] = ptx.Module(f'{os.environ["CPP"]}/{part}.ptx')
        n += 1; cases = how.get('cases', ({},)); said = name
        try:
            seen = Seen(name, cpp[part], rust, make, cases); said = f'{name}: up to {seen.blocks} blocks, C++ goes round in {seen.rounds[0]} cases, Rust in {seen.rounds[1]}, of {len(cases)} ({seen.names})'
            if name in may:
                relations = tuple(it for it in may[name] if it not in (ROOM, OTHER))
                if not any(leaves and (differs or OTHER not in may[name]) for leaves, differs in zip(seen.leaves, seen.differs)): raise ptx.Wrong('it may differ, and it doesn\'t need that any more')
                for axis, letter in enumerate('xy'):
                    if relations and seen.leaves[axis] and not any(f'grid.{letter}' in it for it in relations): raise ptx.Wrong(f'nothing says how many blocks grid.{letter} needs, as in the case {seen.leaves[axis]}')
                if OTHER not in may[name]: keeps_to(crate, name, relations, rust, make, cases, ROOM in may[name])
                elif not seen.also: raise ptx.Wrong('the C++ does all its work in a case in which ours doesn\'t')
                said += ', may differ'
                if relations: waiting |= {it.name: relations for _, _, _, ours, *_ in cases_of(make, cases[:1]) for it in meant(name, ours)}
            else:
                for what, leaves, differs in zip(('one block', 'one row of blocks'), seen.leaves, seen.differs):
                    if leaves and differs: raise ptx.Wrong(f'with {what} it leaves something out, as in the case {leaves}, and the C++ does something else, as in the {differs}')
            short = [n + it for n, it in zip(short, one_short(cpp[part], rust, make, cases, name) if how.get('handover') else (0, 0, 0))]
            if seen.stops: stop.append(name)
            elif seen.hangs: hang.append(name)
            elif any(seen.leaves) and OTHER in may.get(name, (OTHER,)): both[name] = {it.name for _, _, _, ours, *_ in cases_of(make, cases[:1]) for it in ours}
            elif not any(seen.rounds) and not any(seen.leaves): blind.append(name)
            print(f'ok   {said}', flush=True)
        except ptx.Wrong as e: bad += 1; print(f'FAIL {said}: {e}', flush=True)
    for name in set(may) - set(ptx.TESTS): bad += 1; print(f'FAIL {name}: it may differ, and there is no such test')
    others = sorted(set().union(*both.values())); seen, wrong = recorded(crate, rust, waiting, others); used = [it for it in others if seen[it]]
    for name, line in wrong.items(): bad += 1; print(f'FAIL {name}: too few blocks in a recording: {line}')
    if waiting: print(f'{len(waiting)} wait for the grid in `requires`, with so many launches in the recordings: ' + ', '.join(f'{it} {seen[it]}' for it in waiting))
    print(f'{short[0]} launches with all blocks but one do the same as in the C++. {short[1]} don\'t end in either then, since the others wait for that block, and '
          f'{short[2]} can\'t be compared, since the C++ has another number of blocks')
    if stop: print(f'{len(stop)} stop by themselves with one block: ' + ', '.join(stop))
    if hang: print(f'{len(hang)} don\'t end with one block, since blocks wait for each other, and neither does the C++: ' + ', '.join(hang))
    if both:
        print(f'OPEN: {len(both)} tests, of {len(others)} kernels, leave something out with one block or one row of blocks, and so does the C++. Nothing refuses too few blocks: ' + ', '.join(both))
        print(f'{len(used)} of these kernels are launched in the recordings: ' + ', '.join(used))
    if blind: print(f'{len(blind)} have no case with more than one block\'s work, so this says nothing about them: ' + ', '.join(blind))
    print(f'{"FAIL" if bad or not n else "PASS"}: {n} tests with one block, {bad} wrong'); sys.exit(bool(bad or not n))


if __name__ == '__main__': main()
