"""What moves a prefill between the ranks, kernels/prefill."""
from inputs import *
from ptx import TESTS, At, Call, Slice, Struct, main, test
from ring import CONTROL, SLAB, STATE, Ring, reserve
TESTS.clear()  # Those of ring.py.


def share(offset, rows, rank): return sum((offset + i) % 4 == rank for i in range(rows))
def blocks(n, size=256): return -(-n // size)
def u32(rng, shape): return junk(rng, shape, np.uint32)
def whole(b, names): return [Slice(k, b[k].size) for k in names]  # for DisjointSlice, whose PTX doesn't say how large an element is
def quarters(b, *names): return [Slice(k, b[k].nbytes // 16) for k in names]
def rows_of(name, b, size): return Slice(name, b[name].nbytes // size)
def quads(rng, shape): return raw(rng, (*np.atleast_1d(shape)[:-1], np.atleast_1d(shape)[-1] * 4), np.uint32)


# ---------------------------------------------------------------- cyclic.rs
DEALS = [dict(offset=o, rows=n, rank=r) for o, n, r in ((0, 1100, 0), (5, 1031, 2), (7, 9, 1), (2, 3, 1))]


@test('share_meta', cases=DEALS)
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank); grid = max(blocks(n), 1)
    b = dict(slots=u32(rng, rows), positions=u32(rng, rows), my_slots=u32(rng, max(n, 1)), my_positions=u32(rng, max(n, 1)))
    return b, Call('rt_cyclic4_extract_meta_kernel<4>', grid, 256, ['slots', 'positions', 'my_slots', 'my_positions', offset, rank, n]), \
        Call('share_meta', grid, 256, [Slice('slots'), Slice('positions'), Slice('my_slots', n), Slice('my_positions', n), offset, rank])


@test('share_candidates', cases=[dict(offset=0, rows=14, rank=0), dict(offset=5, rows=9, rank=3), dict(offset=6, rows=9, rank=1)])
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank)
    b = dict(blocks=u32(rng, (rows, 2048)), counts=u32(rng, rows), my_blocks=u32(rng, (n, 2048)), my_counts=u32(rng, n))
    return b, Call('rt_cyclic4_gather_cand_kernel<4>', (8, n), 256, ['blocks', 'counts', 'my_blocks', 'my_counts', offset, rank, n, 2048]), \
        Call('share_candidates', (8, n), 256, [Slice(k) for k in ('blocks', 'counts', 'my_blocks', 'my_counts')] + [offset, rank])


@test('deal_streams', cases=[dict(offset=5, rows=11), dict(offset=8, rows=2), dict(offset=8, rows=12, spare=0)], flips=12)
def _(rng, offset, rows, spare=1):
    firsts = [(offset + 3 - r) // 4 for r in range(4)]; counts = [share(offset, rows, r) for r in range(4)]; cap = max(counts) + spare
    b = dict(streams=quads(rng, (rows, 2560)), mix=quads(rng, (rows, 1)), packed=quads(rng, (4 * cap, 2561)))
    return b, Call('rt_cyclic4_pack_block_to_c4_h4_kernel<4>', (7, 4), 256, ['streams', 'mix', 'packed', i32(*firsts, *counts).tobytes(), offset, cap]), \
        Call('deal_streams', 4 * cap, 256, [Slice('streams'), Slice('mix'), Slice('packed'), i32(*firsts).tobytes(), i32(*counts).tobytes(), offset, cap])



@test('gather_streams', cases=[dict(first=7, counts=(2, 0, 3, 1)), dict(first=0, counts=(0, 1, 0, 0)), dict(first=3, counts=(1, 1, 2, 1), spare=0)], flips=12)
def _(rng, first, counts, spare=1):
    n = sum(counts) + spare; cap = max(counts) + 1; order = [2, 0, 3, 1]; firsts = [first + sum(counts[q] for q in order[:order.index(r)]) for r in range(4)]
    b = dict(packed=quads(rng, (4 * cap, 2561)), streams=quads(rng, (n, 2560)), mix=quads(rng, (n, 1)))
    return b, Call('rt_cyclic4_unpack_block_to_c4_h4_kernel', (5, 4), 256, ['packed', 'streams', 'mix', i32(*firsts, *counts).tobytes(), first, cap]), \
        Call('gather_streams', n, 256, [Slice('packed'), Slice('streams'), Slice('mix'), i32(*firsts).tobytes(), i32(*counts).tobytes(), first, cap])


@test('share_streams', cases=[dict(offset=0, rows=9, rank=0), dict(offset=5, rows=9, rank=3), dict(offset=6, rows=9, rank=1)], flips=12)
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank)
    b = dict(streams=quads(rng, (rows, 2560)), mix=quads(rng, (rows, 1)), my_streams=quads(rng, (n, 2560)), my_mix=quads(rng, (n, 1)))
    return b, Call('rt_cyclic4_gather_local_h4_pm_kernel<4>', 11, 256, ['streams', 'mix', 'my_streams', 'my_mix', offset, rank, n]), \
        Call('share_streams', n, 256, [Slice('streams'), Slice('mix'), Slice('my_streams'), Slice('my_mix'), offset, rank])


@test('pack_streams_and_mixes', flips=12)
def _(rng, n=3):
    return dict(streams=quads(rng, (n, 2560)), mix=quads(rng, (n, 1)), packed=quads(rng, (n, 2561))), Call('rt_cyclic4_pack_h4_pm_kernel', 9, 256, ['streams', 'mix', 'packed', n]), Call('pack_streams_and_mixes', n, 256, [Slice('streams'), Slice('mix'), Slice('packed')])


@test('unpack_streams_and_mixes', cases=[dict(offset=0, rows=6), dict(offset=5, rows=9), dict(offset=6, rows=3)], flips=12)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1
    return dict(packed=quads(rng, (4 * stride, 2561)), streams=quads(rng, (rows, 2560)), mix=quads(rng, (rows, 1))), Call('rt_cyclic4_unpack_h4_pm_kernel<4>', 9, 256, ['packed', 'streams', 'mix', offset, rows, stride]), \
        Call('unpack_streams_and_mixes', rows, 256, [Slice('packed'), Slice('streams'), Slice('mix'), offset, stride])


SPANS = [dict(offset=0, rows=26), dict(offset=5, rows=29), dict(offset=6, rows=3)]
# A chunk as the mover has it: at most 96 blocks, `BLOCKS` in mover/src/layers/attention/shared.rs, and more rows than fit in them once.
MANY = dict(offset=258, rows=382, grid=96)


@test('deal_middle', cases=SPANS)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(codes=quads(rng, (rows, 128)), scales=quads(rng, (rows, 4)), packed=quads(rng, (4 * stride, 132)))
    return b, Call('rt_cyclic4_wo_a2a_pack_kernel', 7, 256, ['codes', 'scales', 'packed', offset, rows, stride]), \
        Call('deal_middle', blocks(4 * stride * 132), 256, [Slice('codes'), Slice('scales'), Slice('packed'), offset, rows, stride])


def says(row):
    """The number of the broken row plus one, in `bad`. No kernel of ds41-fast's says that, so one that copies words does it here."""
    return [] if row is None else [Call('rt_cyclic4_unpack_i32_rows_kernel<4>', 1, 256, ['said', 'bad', 0, 1, 1, 1])]


@test('unpack_routed', cases=SPANS + [dict(offset=5, rows=29, how=how) for how in BROKEN] + [dict(offset=6, rows=3, row=2, how='twice')])
def _(rng, offset, rows, row=17, how=None):
    stride = blocks(rows, 4) + 1; row = row if how else None; packed = quads(rng, (4 * stride, 333)); packed[:, 1320:1326] = six(rng, 4 * stride); old = packed.copy()
    if how:
        rank = (offset + row) % 4; at = rank * stride + share(offset, row, rank)
        old[:, 1320:1326], packed[:, 1320:1326], packed[:, 1326:1332] = broken(packed[:, 1320:1326], packed[:, 1326:1332], at, how)
    b = dict(packed=packed, old=old, codes=quads(rng, (rows, 320)), scales=quads(rng, (rows, 10)), experts=u32(rng, (rows, 6)), weights=u32(rng, (rows, 6)), **saying(row))
    return b, [Call('rt_cyclic4_unpack_moe_ag_kernel<4>', 7, 256, ['packed', 'codes', 'scales', 'experts', 'weights', offset, rows, stride]), *says(row)], \
        Call('unpack_routed', rows, 256, [Slice(k) for k in ('old', 'codes', 'scales', 'experts', 'weights', 'bad')] + [offset, rows, stride])


@test('deal_wide', cases=SPANS)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(values=u32(rng, (rows, HIDDEN)), packed=u32(rng, (4 * stride, HIDDEN)))
    return b, Call('rt_cyclic4_pack_f32_rows_kernel<4>', 7, 256, ['values', 'packed', offset, rows, stride, HIDDEN]), Call('deal_wide', 4 * stride, 256, [Slice('values'), Slice('packed'), offset, rows, stride])


@test('unpack_rows', cases=[dict(it, width=w) for it in SPANS for w in (640, 2560)] + [dict(offset=258, rows=790, width=33, grid=96)], flips=12)
def _(rng, offset, rows, width, grid=7):
    stride = blocks(rows, 4) + 1; b = dict(packed=quads(rng, (4 * stride, width)), values=quads(rng, (rows, width)))
    return b, Call('rt_cyclic4_unpack_bf16_rows_kernel<4>', grid, 256, ['packed', 'values', offset, rows, stride, width * 8]), Call('unpack_rows', grid, 256, [Slice('packed'), *quarters(b, 'values'), offset, stride, width])


@test('unpack_word_rows', cases=[dict(it, width=w) for it in SPANS for w in (1, 4, 512, 2048)] + [dict(MANY, width=2048)], flips=12)
def _(rng, offset, rows, width, grid=7):
    stride = blocks(rows, 4) + 1; b = dict(packed=u32(rng, (4 * stride, width)), values=u32(rng, (rows, width)))
    return b, Call('rt_cyclic4_unpack_i32_rows_kernel<4>', grid, 256, ['packed', 'values', offset, rows, stride, width]), Call('unpack_word_rows', grid, 256, [Slice('packed'), Slice('values'), offset, stride, width])


@test('share_queries', cases=DEALS[1:])
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank); b = dict(codes=quads(rng, (rows, 80)), scales=raw(rng, (rows, 5), np.uint64), my_codes=quads(rng, (n, 80)), my_scales=raw(rng, (n, 5), np.uint64))
    return b, Call('rt_cyclic4_gather_qr_kernel<4>', 7, 256, ['codes', 'scales', 'my_codes', 'my_scales', offset, rank, n]), Call('share_queries', blocks(n, 2), 256, [Slice(k) for k in b] + [offset, rank, n])


@test('pack_best', cases=[dict(cpp='rt_cyclic4_pack_idx_topk_kernel'), dict(cpp='rt_p15q_idx_a2a_pack_topk_kernel'), dict(cpp='rt_cyclic4_pack_idx_topk_kernel', n=492, grid=96)])
def _(rng, cpp, n=21, grid=7):
    b = dict(best=quads(rng, (n, 128)), counts=u32(rng, n), packed=quads(rng, (n, 129))); return b, Call(cpp, grid, 256, ['best', 'counts', 'packed', n]), Call('pack_best', grid, 256, [Slice('best'), Slice('counts'), *quarters(b, 'packed')])


@test('unpack_best', cases=[dict(it, cpp='rt_cyclic4_unpack_idx_topk_kernel<4>') for it in SPANS + [MANY]] + [dict(offset=0, rows=27, cpp=k) for k in ('rt_p15q_idx_a2a_unpack_topk_kernel', 'rt_p15q_idx_ag_unperm_packed_topk_kernel')])
def _(rng, cpp, offset, rows, grid=7):
    stride = blocks(rows, 4) + 1; b = dict(packed=quads(rng, (4 * stride, 129)), best=quads(rng, (rows, 128)), counts=u32(rng, rows))
    return b, Call(cpp, grid, 256, ['packed', 'best', 'counts'] + [offset] * ('cyclic4' in cpp) + [rows, stride]), Call('unpack_best', grid, 256, [Slice('packed'), *quarters(b, 'best'), Slice('counts')] + [offset, stride])


@test('deal_queries', cases=[{}, dict(rows=24, spare=0)])
def _(rng, rows=22, spare=1):
    stride = blocks(rows, 4) + spare; b = dict(queries=quads(rng, (rows, 136)), weights=quads(rng, (rows, 8)), packed=quads(rng, (4 * stride, 144)))
    return b, Call('rt_p15q_idx_a2a_pack_q_kernel', 7, 256, ['queries', 'weights', 'packed', rows, stride]), Call('deal_queries', blocks(4 * stride * 144), 256, [Slice(k) for k in b] + [rows, stride])


@test('unpack_queries')
def _(rng, rows=22):
    b = dict(packed=quads(rng, (rows + 1, 144)), queries=quads(rng, (rows, 136)), weights=quads(rng, (rows, 8)))
    return b, Call('rt_p15q_idx_a2a_unpack_q_kernel', 7, 256, ['packed', 'queries', 'weights', rows]), Call('unpack_queries', rows, 256, [Slice(k) for k in b] + [rows])


# ---------------------------------------------------------------- routes.rs
EXPERTS = 384
ROW, OF, BY = 16, 3, 9  # words of a row, and where its experts and their weights start. A row that a rank sends has 1344, 1320 and 1326


def routed(rng, tokens, none=0.01):
    """The six experts of each token. Some experts are popular, some never picked, and a few pairs have none."""
    odds = rng.permutation(1 / np.arange(1, EXPERTS + 1)) * (rng.random(EXPERTS) < 0.8); it = rng.choice(EXPERTS, (tokens, 6), p=odds / odds.sum()).astype(np.int32)
    it[rng.random(it.shape) < none] = -1; it[rng.random(it.shape) < none] = 384; return it


def counted(experts):
    """How many pairs of each expert the 48 blocks find."""
    e = experts.reshape(-1); at = np.arange(e.size) // -(-e.size // 48); ok = (e >= 0) & (e < EXPERTS); it = np.zeros((48, EXPERTS), np.uint32); np.add.at(it, (at[ok], e[ok]), 1); return it


def places(counts):
    """Where the first pair of each block, part and expert goes, for the counts of all parts."""
    whole = np.stack(counts).transpose(2, 0, 1); it = np.cumsum(whole.reshape(-1)) - whole.reshape(-1); it = it.reshape(whole.shape).transpose(1, 2, 0); return [x.astype(np.uint32) for x in it]


def sent(rng, tokens, experts, weights):
    it = u32(rng, (tokens, ROW)); it[:, OF:OF + 6] = experts.view(np.uint32); it[:, BY:BY + 6] = weights.view(np.uint32); return it


def parts(rng, sizes, row=None, how=None):
    """Each part's experts, weights and rows: for ds41-fast's kernels, and then for ours. With `how`, row `row` of the last part is broken."""
    experts = [six(rng, n) for n in sizes]; weights = [np.abs(floats(rng, (n, 6))).view(np.uint32) for n in sizes]; old = list(experts), list(weights)
    if how: old[0][-1], experts[-1], weights[-1] = broken(experts[-1], weights[-1], row, how)
    seeds = rng.integers(0, 1 << 30, len(sizes)); return [(*of, [sent(np.random.default_rng(s), len(e), e, w) for s, e, w in zip(seeds, *of)]) for of in ((experts, weights), old)]


@test('count_two', cases=[dict(sizes=(9000, 8500), packed=True), dict(sizes=(9000, 8500), packed=False), dict(sizes=(3, 0), packed=False)] + [dict(sizes=(300, 210), packed=True, row=170, how=how) for how in BROKEN])
def _(rng, sizes, packed, row=None, how=None):
    (m, n) = (6 * k for k in sizes); theirs, mine = (it[2 if packed else 0] for it in parts(rng, sizes, row, how)); none = u32(rng, 6)
    b = dict(a=theirs[0], b=theirs[1] if n else none, old_a=mine[0], old_b=mine[1] if n else none, counts_a=u32(rng, (48, 384)), counts_b=u32(rng, (48, 384)), **saying(row))
    cpp = Call('rt_moe_pack_csr_hist_ab_packed_kernel', 48, 256, ['a', m, 'b', n, 4 * ROW, 4 * OF, 'counts_a', 'counts_b']) if packed else Call('rt_moe_pack_csr_hist_ab_kernel', 48, 256, ['a', m, 'b', n, 'counts_a', 'counts_b'])
    return b, [cpp, *says(row)], Call('count_two', 48, 256, whole(b, ('old_a', 'old_b', 'counts_a', 'counts_b', 'bad')) + [m, n] + ([ROW, OF] if packed else [6, 0]))


@test('count_four', cases=[dict(sizes=(9000, 8500, 8300, 9)), dict(sizes=(300, 210, 100, 9), row=5, how='twice')])
def _(rng, sizes, row=None, how=None):
    theirs, mine = (it[2] for it in parts(rng, sizes, row, how)); pairs = [6 * n for n in sizes]; names = [f'counts_{k}' for k in 'abcd']; old = [f'old_{k}' for k in 'abcd']
    b = dict(zip('abcd', theirs)) | dict(zip(old, mine)) | {k: u32(rng, (48, 384)) for k in names} | saying(row)
    return b, [Call('rt_moe_pack_csr_hist_ab4_packed_kernel', 48, 256, [x for it in zip('abcd', pairs) for x in it] + [4 * ROW, 4 * OF] + names), *says(row)], Call('count_four', 48, 256, whole(b, old + names + ['bad']) + pairs + [ROW, OF])


def lists(rng, pairs): return dict(tokens=u32(rng, pairs), weights=u32(rng, pairs), slots=junk(rng, pairs, np.uint8))


# The threads of a block take places in the order in which they come, which neither kernel fixes. Here it is the same for both unless
# lanes of a warp part, as they do if a block has more than 256 pairs and not a multiple of that. So the long chunks don't.
@test('place_two', cases=[dict(sizes=s, packed=p) for s in ((8192, 4096), (300, 210)) for p in (True, False)] + [dict(sizes=(300, 210), packed=True, row=170, how=how) for how in BROKEN])
def _(rng, sizes, packed, row=None, how=None):
    (theirs, its, rows), (mine, my, my_rows) = parts(rng, sizes, row, how); (m, n) = (6 * k for k in sizes); at = places([counted(e) for e in theirs])
    if packed: b = dict(a=rows[0], b=rows[1], old_a=my_rows[0], old_b=my_rows[1]); given = ('old_a', 'old_a', 'old_b', 'old_b')
    else: b = dict(a=theirs[0], b=theirs[1], weight_a=its[0], weight_b=its[1]); given = ('a', 'weight_a', 'b', 'weight_b')
    b |= dict(at_a=at[0], at_b=at[1]) | lists(rng, m + n); out = ['tokens', 'weights', None, 'slots']
    mine = [Slice(k) for k in given] + whole(b, ('at_a', 'at_b', 'tokens', 'weights', 'slots')) + [m, 0, n, sizes[0]]
    if packed: return b, Call('rt_moe_pack_csr_scatter_ab_packed_kernel', 48, 256, ['a', m, 'b', n, sizes[0], 4 * ROW, 4 * OF, 4 * BY, 'at_a', 'at_b'] + out), Call('place_two', 48, 256, mine + [ROW, OF, BY])
    return b, Call('rt_moe_pack_csr_scatter_ab_kernel', 48, 256, ['a', 'weight_a', m, 'b', 'weight_b', n, sizes[0], 'at_a', 'at_b'] + out), Call('place_two', 48, 256, mine + [6, 0, 0])


@test('place_four', cases=[dict(sizes=(8192, 4096, 8192, 8192)), dict(sizes=(300, 210, 100, 9)), dict(sizes=(300, 210, 100, 9), row=5, how='none')])
def _(rng, sizes, row=None, how=None):
    (theirs, _, rows), (*_, my_rows) = parts(rng, sizes, row, how); at = places([counted(e) for e in theirs]); firsts = [sum(sizes[:k]) for k in range(4)]; names = [f'at_{k}' for k in 'abcd']; given = [x for n, f in zip(sizes, firsts) for x in (6 * n, f)]
    old = [f'old_{k}' for k in 'abcd']; b = dict(zip('abcd', rows)) | dict(zip(old, my_rows)) | dict(zip(names, at)) | lists(rng, 6 * sum(sizes)); out = ['tokens', 'weights', 'slots']
    return b, Call('rt_moe_pack_csr_scatter_ab4_packed_kernel', 48, 256, [x for i, k in enumerate('abcd') for x in (k, *given[2 * i:2 * i + 2])] + [4 * ROW, 4 * OF, 4 * BY] + names + out), \
        Call('place_four', 48, 256, [Slice(k) for name in old for k in (name, name)] + whole(b, names + out) + given + [ROW, OF, BY])


# How the list of work is made: columns, whole, sized, group, mixed. The last is only for sized lists and one tile to an item.
WORK = [dict(columns=3, whole=False, sized=False, group=1, mixed=False), dict(columns=3, whole=True, sized=False, group=1, mixed=False), dict(columns=3, whole=False, sized=True, group=1, mixed=False),
        dict(columns=3, whole=False, sized=False, group=3, mixed=False), dict(columns=3, whole=False, sized=True, group=3, mixed=False), dict(columns=3, whole=False, sized=True, group=1, mixed=True)]


def sizes_of_work(rng, columns, sized): room = 4096 * columns + (2 * (EXPERTS * columns + 1) if sized else 0); return dict(items=junk(rng, room, np.uint64), made=u32(rng, 1))
def work_struct(b, columns, whole, sized, group, mixed): return Struct('QQ8s4s8s4s', 'items', 'made', i32(columns, len(b['items'])).tobytes(), bytes([whole, sized, 0, 0]), i32(-1, group).tobytes(), bytes([mixed, 0, 0, 0]))


def counts_of(rng, sizes, scale=1):
    """Counts as from pairs, with more to a pair, so that experts have several tiles without a long test."""
    return [counted(routed(rng, n)) * scale for n in sizes]


@test('scan_two', cases=[dict(split=False, work=None), dict(split=False, work=None, room=30)] + [dict(split=k % 2 == 0, work=it) for k, it in enumerate(WORK)])
def _(rng, split, work, room=4096):
    a, c = counts_of(rng, (300, 210), 9)
    b = dict(counts_a=a, counts_b=c, active=u32(rng, 384), starts=u32(rng, 385), middles=u32(rng, 385), actives=u32(rng, 1), tile_expert=u32(rng, room), tile_first=u32(rng, room), tiles=u32(rng, 1),
             later_expert=u32(rng, room), later_first=u32(rng, room), later=u32(rng, 1), counters=u32(rng, 64), items=junk(rng, 1, np.uint64), made=u32(rng, 1))
    if work: b |= sizes_of_work(rng, work['columns'], work['sized'])
    w = work or WORK[0]; space = 'ds41::prefill_w1w3_p24d::CsrWork96T<576>' if work else 'ds41::runtime::'
    later = ['later_expert', 'later_first', 'later'] if split else [None] * 3
    return b, Call(f'rt_moe_pack_csr_scan_ab_kernel<{str(split).lower()}, {space}', 1, 384, ['counts_a', 'counts_b', 'active', 'starts', 'middles', 'actives', 128, room, 'tile_expert', 'tile_first', 'tiles', 'counters', work_struct(b, **w) if work else bytes(1)] + later), \
        Call('scan_two', 1, 384, whole(b, ('counts_a', 'counts_b', 'active', 'starts', 'middles', 'actives', 'tile_expert', 'tile_first', 'tiles')) + (whole(b, later) if split else [Slice('later', 0)] * 3)
             + [Slice('counters', 64 if split else 32), Slice('items', b['items'].size if work else 0), Slice('made', 1), 128, w['columns'], w['whole'], w['sized'], w['group'], w['mixed']])


@test('scan_four', cases=WORK[:3] + WORK[5:])
def _(rng, **work):
    names = [f'counts_{k}' for k in 'abcd']; starts = [f'starts_{k}' for k in 'abcd']
    b = dict(zip(names, counts_of(rng, (300, 210, 100, 9), 9))) | dict(active=u32(rng, 384)) | {k: u32(rng, 385) for k in starts} | dict(actives=u32(rng, 1), counters=u32(rng, 64)) | sizes_of_work(rng, work['columns'], work['sized'])
    return b, Call('rt_moe_pack_csr_scan_ab4_kernel<ds41::prefill_w1w3_p24d::CsrWork96T<576>', 1, 384, names + ['active'] + starts + ['actives', 'counters', work_struct(b, **work)]), \
        Call('scan_four', 1, 384, whole(b, b) + [work['columns'], work['whole'], work['sized'], work['group'], work['mixed']])


def starts_of(rng, active, high, low=1):
    """Where the pairs of each active expert start, and how many are active."""
    rows = np.minimum(rng.integers(low, 33, 384) * rng.choice([1, 2, 8, 40], 384, p=(0.5, 0.2, 0.2, 0.1)), high); rows[active:] = 0; return np.concatenate([[0], np.cumsum(rows)]).astype(np.uint32)


@test('list_tiles_of_96', cases=[dict(it, cutoff=c, few=c >= 0) for it, c in zip(WORK + WORK[2:3] + WORK[4:5], (-1, -1, -1, -1, 8, -1, 20, 40))])
def _(rng, cutoff, few, **work):
    columns, _, sized, group, mixed = work.values(); b = dict(starts=starts_of(rng, 300, 1200), actives=np.array([300], np.uint32)) | sizes_of_work(rng, columns, sized) | dict(few_experts=u32(rng, 384), few_made=u32(rng, 1), counter=u32(rng, 1))
    return b, Call('rt_p24d_build_work_96_kernel<576>', 1, 384, ['starts', 'actives', columns, len(b['items']), work['whole'], 'items', 'made', sized, cutoff] + (['few_experts', 'few_made', 'counter'] if few else [None] * 3) + [group, mixed]), \
        Call('list_tiles_of_96', 1, 384, whole(b, ('starts', 'actives', 'items', 'made')) + (whole(b, ('few_experts', 'few_made', 'counter')) if few else [Slice('counter', 0)] * 3) + [columns, work['whole'], sized, cutoff, group, mixed])


@test('list_tiles_in_order', cases=[dict(ends=False, counters=0, tile=128), dict(ends=True, counters=32, tile=64), dict(ends=True, counters=32, tile=128, room=40)])
def _(rng, ends, counters, tile, room=4096):
    starts = starts_of(rng, 300, 1200); b = dict(starts=starts, actives=np.array([300], np.uint32), tile_expert=u32(rng, room), tile_first=u32(rng, room), tiles=u32(rng, 1), counters=u32(rng, 32))
    b['ends'] = (starts[:-1] + (starts[1:] - starts[:-1]) * rng.random(384)).astype(np.uint32) if ends else starts[1:].copy()
    return b, Call('rt_moe_build_tiles_seq_kernel', 1, 384, ['starts', 'actives', tile, room, 'tile_expert', 'tile_first', 'tiles', 'counters' if counters else None, 'ends' if ends else None]), \
        Call('list_tiles_in_order', 1, 384, whole(b, ('starts', 'ends', 'actives', 'tile_expert', 'tile_first', 'tiles')) + [Slice('counters', counters), tile])


@test('list_tiles_by_one', cases=[dict(tile=64, room=8192), dict(tile=128, room=100)])
def _(rng, tile, room):
    b = dict(starts=starts_of(rng, 100, 700, 0), actives=np.array([100], np.uint32), items=junk(rng, room, np.uint64), made=u32(rng, 1))
    return b, Call('rt_p16a_build_expert_work_kernel', 1, 1, ['starts', 'actives', tile, 6, room, 'items', 'made']), Call('list_tiles_by_one', 1, 1, whole(b, b) + [tile, 6])


@test('list_tiles_from_both_ends', cases=[dict(active=300, room=4096), dict(active=17, room=30)])
def _(rng, active, room, tile=128):
    b = dict(starts=starts_of(rng, active, 1200), actives=np.array([active], np.uint32), tile_expert=u32(rng, room), tile_first=u32(rng, room), tiles=u32(rng, 1))
    return b, Call('p15o_zipf_interleave_tile_order_kernel', 1, 384, ['starts', 'actives', tile, room, 'tile_expert', 'tile_first', 'tiles']), Call('list_tiles_from_both_ends', 1, 384, whole(b, b) + [tile])


# ---------------------------------------------------------------- state.rs
@test('sum_words', cases=[dict(n=70000, blocks=96), dict(n=2560, blocks=1)])
def _(rng, n, blocks):
    b = dict(words=u32(rng, n), sum=np.array([5], np.uint64)); return b, Call('rt_prefill_slice_sum_kernel', blocks, 256, ['words', n, 3 << 40, 'sum']), Call('sum_words', blocks, 256, [Slice('words'), Slice('sum'), 3 << 40, blocks])


@test('sum_pages')
def _(rng, pages=7, page=9216, blocks=96):
    table = rng.permutation(20)[:pages].astype(np.int32); table[2] = -1; b = dict(pool=u32(rng, (20, page)), table=table, sum=np.array([5], np.uint64))
    return b, Call('rt_prefill_slice_page_sum_kernel', blocks, 256, ['pool', 'table', pages, 4 * page, 3 << 48, 'sum']), Call('sum_pages', blocks, 256, [Slice('pool'), Slice('table'), Slice('sum'), page, 3 << 48, blocks])


@test('take_positions', cases=[dict(n=700, rank=2, slots=True), dict(n=5, rank=0, slots=False)])
def _(rng, n, rank, slots):
    b = dict(positions=u32(rng, 4 * n), slots=u32(rng, 4 * n), my_positions=u32(rng, n), my_slots=u32(rng, n)); k = None if slots else 0
    return b, Call('p15o_idx_strided_gather_meta_kernel', blocks(n), 256, ['positions', 'slots' if slots else None, 'my_positions', 'my_slots' if slots else None, n, rank, 4]), \
        Call('take_positions', blocks(n), 256, [Slice('positions'), Slice('slots', k), Slice('my_positions'), Slice('my_slots', k), rank, 4])


@test('drop_lines')
def _(rng, lines=30000, blocks=80):
    b = dict(it=raw(rng, (lines + 1, 128))); return b, Call('p15o_discard_l2_range_kernel', blocks, 256, [At('it'), lines]), Call('drop_lines', blocks, 256, [Slice('it', lines), blocks])


# ---------------------------------------------------------------- encode.rs
def f32(it): return np.asarray(it, np.float32)
KIND = {1: 0, 0: 1}  # what a pack calls f32 and bf16
def speeds(): return f32(1 / 10000 ** (np.arange(32) / 32))
def norms(rng, n, wide): return dict(weights=floats(rng, n, -2, 2) if wide else bf16(rng, n, -2, 2))
def either(wide): return [Slice('weights'), Slice('weights', 0)] if wide else [Slice('weights', 0), Slice('weights')]


def pooling(rng, rows, scores):
    b = dict(values=floats(rng, (rows, 512)), scores=floats(rng, (rows, scores), -4, 3)); b['scores'][0, 0] = 90; b['scores'][1, 0] = -90
    return b


# Why it's all the same whether ptxas fuses some sums with their products.
POWERS = 'the products are those of a power of two in `exp`, so they are exact, and if one is too small for that, the other term is 1'
ADDS_ZERO = 'the sum adds a zero to make +0 of -0, which rounds nothing'


@test('pool_pairs', cases=[dict(first=0, pairs=3, scores=512), dict(first=1, pairs=2, scores=512), dict(first=0, pairs=2, scores=1), dict(first=1, pairs=2, scores=1)], pairs=POWERS)
def _(rng, first, pairs, scores):
    b = pooling(rng, first + 2 * pairs, scores); b['pooled'] = junk(rng, (pairs, 512), np.uint16)
    cuda = Call('rt_prefill_csa2_local_pool_2to1_off_kernel', (2, pairs), 256, ['values', 'scores', 'pooled', first, pairs, scores]) if first else \
        Call('rt_prefill_csa2_local_pool_2to1_kernel', (2, pairs), 256, ['values', 'scores', 'pooled', pairs, scores])
    return b, cuda, Call('pool_pairs', 2 * pairs, 256, [Slice('values'), Slice('scores'), Slice('pooled'), first * 512, 512, first * scores, scores, scores])


@test('pool_pairs of two ranks', cases=[dict(scores=512), dict(scores=1)], pairs=POWERS)
def _(rng, scores):
    row, before = blocks(512 + scores, 4) * 4, 356; step = before + 2 * row
    b = dict(sent=floats(rng, (4, step), -4, 4), pooled=junk(rng, (2, 512), np.uint16))
    return b, Call('rt_prefill_csa2_pool_straddle2_kernel', (2, 2), 256, ['sent', step * 4, before * 4, 'pooled', scores]), \
        Call('pool_pairs', 4, 256, [Slice('sent'), Slice('sent'), Slice('pooled'), before, step, before + 512, step, scores])


@test('pack_row', cases=[dict(scores=s, row=r) for s in (1, 512) for r in (-1, 2)])
def _(rng, scores, row):
    b = dict(values=floats(rng, (3, 512)), scores=floats(rng, (3, scores)), row=floats(rng, 512 + scores)); grid = blocks(512 + scores)
    return b, Call('rt_prefill_csa2_pack_raw_row_kernel', grid, 256, ['values', 'scores', 'row', row, scores]), Call('pack_row', grid, 256, [Slice('values'), Slice('scores'), Slice('row'), row, scores])


@test('keep_row', cases=[dict(scores=1), dict(scores=512)])
def _(rng, scores, slot=1, source=2):
    b = dict(row=floats(rng, 512 + scores), values=floats(rng, (9, 512)), scores=floats(rng, (9, 512)), positions=i32(*range(9))); at = slot * 3 + source
    return b, Call('rt_prefill_csa2_save_trailer_carry_kernel', 2, 256, ['row', 'values', 'scores', 'positions', slot, source, scores, 4321]), \
        Call('keep_row', 2, 256, [Slice('row'), Slice('values', 512, at * 2048), Slice('scores', scores, at * 2048), Slice('positions', 1, at * 4), 4321])


@test('place_edges', cases=[dict(rank=r) for r in range(4)])
def _(rng, rank, rows=560, stride=140):
    edge = 128 * 33; b = dict(edges=quads(rng, (4, edge)), window=quads(rng, (rows, 33))); grid = blocks(edge * ((rank > 0) + (rank < 3)))
    before = Slice('window', edge if rank else 0, (rank * stride - 128) * 528 if rank else 0); last = Slice('window', edge if rank < 3 else 0, (rows - 128) * 528)
    return b, Call('rt_swa_boundary_scatter_mxfp8_kernel<4>', grid, 256, ['edges', 'window', rank, rows, stride]), Call('place_edges', grid, 256, [Slice('edges'), before, last, rank])


@test('unpack_rows of the window', cases=SPANS, flips=12)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(packed=quads(rng, (4 * stride, 33)), values=quads(rng, (rows, 33)))
    return b, Call('rt_cyclic4_unpack_kv_mxfp8_kernel<4>', 2, 256, ['packed', 'values', offset, rows, stride]), Call('unpack_rows', 2, 256, [Slice('packed'), *quarters(b, 'values'), offset, stride, 33])


@test('turns', cases=[dict(copies=1), dict(copies=4)])
def _(rng, copies, rows=11):
    b = dict(positions=rng.integers(0, 1 << 20, rows, np.int32), speeds=speeds(), table=u32(rng, (rows, 64 * 128)).view(np.uint64)); b['positions'][0] = 0
    return b, Call('rt_prefill_cqsp64_inv_rope_table_kernel', 2, 256, ['positions', 'speeds', 'table', rows, copies]), Call('turns', 2, 256, [Slice('positions'), Slice('speeds'), *whole(b, ['table']), copies])


@test('norm_and_pack', cases=[dict(wide=0), dict(wide=1)])
def _(rng, wide, rows=5):
    b = dict(x=bf16(rng, (rows, 512)), **norms(rng, 512, wide), positions=rng.integers(0, 1 << 20, rows, np.int32), speeds=speeds(), packed=quads(rng, (rows, 33)))
    b['x'][1] = 0; b['x'][2, :64] = bf16(rng, 64, -40, -30); b['positions'][0] = 0
    return b, Call('rt_kv_win_norm_rope_mxfp8_emit_kernel', rows + 1, 256, ['x', 'weights', KIND[wide], 'positions', 'speeds', 'packed', None, rows, 1e-6]), \
        Call('norm_and_pack', rows + 1, 256, [Slice('x'), *either(wide), Slice('positions'), Slice('speeds'), Slice('packed', rows * 33), rows, 1e-6])


@test('commit_window', cases=[dict(rows=5), dict(rows=140)])
def _(rng, rows, layer=1, layers=3):
    count = min(rows, 128); n = 3 * layers * 128
    b = dict(packed=np.concatenate([fp8(rng, (rows, 512)), scales(rng, (rows, 16))], 1), slots=np.full(rows, 2, np.int32), positions=i32(*range(1000, 1000 + rows)), ring=quads(rng, (n, 64)))
    b['packed'][-1, 512:515] = 0, 255, 254; b['slots'][-3:] = 0
    return b, Call('rt_prefill_kv_win_ring_commit_mxfp8_contig_kernel', (1, count), 32, ['packed', 'slots', 'positions', 'ring', rows, layer, layers]), \
        Call('commit_window', 128, 32, [Slice('packed'), Slice('slots'), Slice('positions'), Slice('ring', n * 64), rows, layer, layers])


@test('pack_entries', cases=[dict(wide=0, count=11, ratio=1), dict(wide=1, count=3, ratio=2), dict(wide=1, count=24, ratio=1, first=690, close=True)], pairs=ADDS_ZERO)
def _(rng, wide, count, ratio, first=70, close=False):
    b = dict(pooled=bf16(rng, (count, 512)), matrix=bf16(rng, (128, 512)), **norms(rng, 128, wide), speeds=speeds(), entries=junk(rng, (count, 356), np.uint8))
    b['pooled'][1, :256] = 0; b['pooled'][2] = bf16(rng, 512, -30, -9)
    if close: close_turns(rng, b['pooled'], [(first + row) * ratio for row in range(count)], b['speeds'])
    return b, Call('rt_prefill_csa2_pack_356b_local_kernel', blocks(count, 8), 128, ['pooled', 'matrix', 'weights', KIND[wide], 'speeds', 'entries', count, first, 1e-6, ratio]), \
        Call('pack_entries', blocks(count, 8), 128, [Slice('pooled'), Slice('matrix'), *either(wide), Slice('speeds'), Slice('entries', count * 356), count, first, 1e-6, ratio])


def entries(rng, n):
    it = junk(rng, (n, 356), np.uint8); it[:, 256:288] = fp8(rng, (n, 32)); it[:, 352:] = scales(rng, (n, 4)); it[0, 352:354] = 0, 255
    return it


POOLS = [dict(empty=()), dict(empty=('codes', 'keys')), dict(empty=('values', 'packed'))]


def place(rng, sent, empty, count, first, slots=2, most=3, pages=20):
    slot, source = 1, 2; row = (slot * 4 + source) * most; table = np.full((slots * 4, most), -1, np.int32); table[slot * 4 + source] = 7, 3, 11
    b = dict(sent=sent, pages=table, values=junk(rng, (pages, 64, 512), np.uint16), codes=junk(rng, (pages, 64, 288), np.uint8), keys=junk(rng, (pages, 64, 128), np.uint16), packed=junk(rng, (pages, 4352), np.uint8))
    c = lambda k: None if k in empty else k
    r = lambda k, size: Slice(k, 0 if k in empty else b[k].nbytes // size)
    return b, slot, source, row, most, [c(k) for k in ('values', 'codes', 'keys', 'packed')], [Slice('sent'), Slice('pages'), r('values', 4), r('codes', 1), r('keys', 4), r('packed', 1), row]


@test('place_entries', cases=POOLS, flips=12)
def _(rng, empty, count=13, first=58):
    b, slot, source, row, most, c, r = place(rng, entries(rng, count), empty, count, first)
    return b, Call('rt_prefill_csa2_scatter_356b_to_pools_kernel', 2, 256, ['sent', 'pages', *c, slot, source, first, count, most]), \
        Call('place_entries', 2, 256, [*r, 0, i32(count, 0, 0, 0).tobytes(), i32(first, 0, 0, 0).tobytes()])


@test('place_entries of four ranks', cases=POOLS, flips=12)
def _(rng, empty, counts=(3, 2, 4, 3), first=58):
    stride = 5 * 356 + 64; sent = np.concatenate([np.concatenate([entries(rng, 5).ravel(), junk(rng, 64, np.uint8)]) for _ in counts]); firsts = [0, 4, 7, 12]; count = sum(counts)
    b, slot, source, row, most, c, r = place(rng, sent, empty, count, first)
    return b, Call('rt_prefill_csa2_scatter_356b_any_m_kernel', 2, 256, ['sent', 'pages', *c, slot, source, first, most, stride, *counts, *firsts]), \
        Call('place_entries', 2, 256, [*r, stride // 4, i32(*counts).tobytes(), i32(*(first + it for it in firsts)).tobytes()])


# ---------------------------------------------------------------- dense.rs
@test('tile_scales', cases=[dict(cpp=k, each=e, rows=r, blocks=c, tiles=-(-c // 4) + t) for k, e in (('rt_prefill_swizzle_sfa', 1), ('sb_swizzle_sfa', 1), ('rt_prefill_swizzle_sfb_blk32', 32), ('sb_swizzle_sfb_blk32', 32))
                            for r, c, t in ((200, 12, 0), (96, 8, 1), (130, 10, 0))])
def _(rng, cpp, each, rows, blocks, tiles):
    if cpp.startswith('rt') and blocks % 4: blocks = 12  # That one reads four at a time from any row.
    tall = -(-rows // 128) * 128; b = dict(scales=raw(rng, (-(-rows // each), blocks)), tiled=u32(rng, tall * tiles))
    return b, Call(f'{cpp}_kernel', -(-tall * tiles // 256), 256, ['scales', 'tiled', rows, blocks, tall, tiles]), Call('tile_scales', -(-tall * tiles // 256), 256, [Slice('scales'), Slice('tiled'), rows, blocks, tiles, each])


LAYERS = [dict(m=100, n=160, k=192), dict(m=64, n=128, k=64), dict(m=70, n=96, k=384), dict(m=33, n=256, k=320, groups=2)]


def folded(grid):
    """The grid of a Rust kernel, whose groups lie below each other. The C++ kernel has them along z."""
    return grid[0], grid[1] * grid[2]


def layer(rng, port, cpp, wide, m, n, k, groups=1, keep=0, pack=0):
    """Codes and weights, both with a part before and after what is used."""
    row, column, cols = 32 * (groups > 1), 64 * (groups > 1), k + 64 * (groups > 1); far = groups * k + 64; out = groups * n + 32
    w_rows = row + groups * (n + 32); value = [np.uint16, np.uint32][wide]
    b = dict(x=fp8(rng, (m, far)), x_scales=scales(rng, (m, far // 32)), w=fp8(rng, (w_rows, cols)), w_scales=scales(rng, (w_rows // 32, cols // 32)))
    b['x'][3] = 0; b['x_scales'][5, :3] = 0, 255, 254
    grid = (blocks(n, 128), blocks(m, 64), groups)
    if pack: b |= dict(y=junk(rng, (m, out), np.uint8), y_scales=junk(rng, (m, out // 32), np.uint8))
    else: b |= dict(y=junk(rng, (m, out), value))
    w = [row, column, cols]; y = [None, 'y', 'y_scales'] if pack else ['y', None, None]
    c = ['x', 'x_scales', 'w', 'w_scales', y[0], m, n, k, *w, far, k, out, n, n + 32, y[1], y[2], keep]
    r = [Slice('x'), Slice('x_scales'), Slice('w'), Slice('w_scales'), Slice('y', b['y'].nbytes // (4 if pack else 16)), *([Slice('y_scales', b['y_scales'].size)] if pack else []),
         m, n // 32, k // 64, row, column // 64, cols // 64, far // 64, k // 64, out // 32, n // 32, n + 32, keep, grid[1]]
    return b, Call(f'rt_prefill_linear_mxfp8_64x128_k128_kernel{cpp}', grid, 256, c), Call(port, folded(grid), 256, r)


@test('dense_bf16', cases=LAYERS)
def _(rng, **c): return layer(rng, 'dense_bf16', '<true, false>', 0, **c)
@test('dense_f32', cases=[dict(it, keep=i % 2) for i, it in enumerate(LAYERS)])
def _(rng, **c): return layer(rng, 'dense_f32', '<false, false>', 1, **c)
@test('dense_codes', cases=LAYERS)
def _(rng, **c): return layer(rng, 'dense_codes', '<true, true>', 0, pack=1, **c)


@test('shared_gate', cases=[dict(m=100, n=128, k=256), dict(m=70, n=192, k=384)])
def _(rng, m, n, k):
    b = dict(x=fp8(rng, (m, k)), x_scales=scales(rng, (m, k // 32)))
    for w in ('w1', 'w3'): b |= {w: fp8(rng, (n, k)), w + '_scales': scales(rng, (n // 32, k // 32), 112, 121)}
    b |= dict(codes=junk(rng, (m, n), np.uint8), scales=junk(rng, (m, n // 32), np.uint8)); b['x'][3] = 0
    grid = (blocks(n, 64), blocks(m, 64)); names = [*b]
    return b, Call('rt_prefill_shared_w1w3_64x64_k128_kernel', grid, 256, [*names, m, n, k]), \
        Call('shared_gate', grid, 256, [Slice(it) for it in names[:6]] + [Slice('codes', m * n // 16), Slice('scales', m * n // 32), m, n // 64, k // 128])


@test('narrow', cases=[dict(port=p, cpp=t, m=m, n=n, k=k) for p, t in (('narrow_bf16', '<true, 0>'), ('narrow_f32', '<false, 0>'), ('narrow_chance', '<false, 2>')) for m, n, k in ((100, 96, 192), (30, 70, 64))])
def _(rng, port, cpp, m, n, k):
    b = dict(x=bf16(rng, (m, k), -4, 1), w=bf16(rng, (n, k), -4, 0), y=junk(rng, (m, n), np.uint16 if port == 'narrow_bf16' else np.uint32)); grid = (blocks(n, 64), blocks(m, 64))
    b['x'][2] = 0x4120; b['w'][5] = 0x3F80; b['w'][6] = 0xBF80
    return b, Call(f'rt_prefill_bf16_gemm_64x64_kernel{cpp}', grid, 128, ['x', 'w', 'y', m, n, k, 0.75, None]), Call(port, grid, 128, [Slice('x'), Slice('w'), Slice('y', m * n // 2), m, n // 2, k // 64, 0.75])


# ---------------------------------------------------------------- What the kernels of the experts read
NEVER = 0xFFFFFFFF
def said(*it): return '<' + ', '.join(str(x).lower() for x in it) + '>'
def flat(args): return [x for it in args for x in (it if isinstance(it, (list, tuple)) else [it])]
NOTHING = [None, 0]


def packed_rows(rng, rows, count, kinds=(1, 1, 2, 0, 3)):
    """Rows of `count` scales: a least scale and a bit for each, a least scale and two bits for each, or plain bytes. Returns the bytes, and where each row starts."""
    out, at = [], []
    for row in range(rows):
        kind = int(rng.choice(kinds)); at.append(sum(map(len, out))); base = int(rng.integers(115, 128))
        if kind in (0, 3): out.append(bytes([kind]) + scales(rng, count).tobytes()); continue
        out.append(bytes([kind, base]) + np.packbits(rng.integers(0, 2, count * kind).astype(np.uint8), bitorder='little').tobytes())
    return np.frombuffer(b''.join(out) + bytes(rng.integers(0, 256, 8, np.uint8)), np.uint8).copy(), np.array(at, np.uint32)


class Experts:
    """Rows by the expert that they picked, and the experts' weights. `sizes` has how many rows each expert has. Some experts share their weights, since a test needs only a few.
    Their scales have a byte each (`plain`, or `odd` at an address that isn't a multiple of 16), or are `packed`. Those that are `usual` are packed too, in the three ways that ds41-fast's checkpoints have."""
    def __init__(self, rng, m, sizes, kinds=('plain', 'packed', 'odd')):
        self.b, self.links, self.rng, self.kinds = {}, {}, rng, kinds; n = len(sizes); self.ids = sorted(rng.choice(384, n, replace=False).tolist()); self.pairs = sum(sizes); self.sizes = sizes
        self.b |= dict(rows=np.concatenate([rng.choice(m, it, replace=it > m) for it in sizes]).astype(np.uint32), shares=rng.uniform(0.02, 1.5, self.pairs).astype(np.float32),
                       starts=np.concatenate([[0], np.cumsum(sizes), np.full(384 - n, 7)]).astype(np.int32), active=np.array(self.ids + [9999] * (384 - n), np.uint32))

    def table(self, name, arrays, size, skip=()):
        """An array for each expert: pointers to them as C++ has them in `name_at`, and with lengths in elements of `size` bytes in `name_of` for Rust. An array begins `skip` bytes after a multiple of 16."""
        at, of = np.zeros(384, np.uint64), np.zeros((384, 2), np.uint64); places, out = [], np.zeros(0, np.uint8)
        for it, more in zip(arrays, skip or [0] * len(arrays)):
            places.append(len(out) + more); out = np.concatenate([out, np.zeros(more, np.uint8), it.reshape(-1).view(np.uint8)]); out = np.concatenate([out, np.zeros(-len(out) % 16, np.uint8)])
        self.b |= {name: out if len(out) else np.zeros(16, np.uint8), name + '_at': at, name + '_of': of}; self.links |= {name + '_at': {}, name + '_of': {}}
        for k, e in enumerate(self.ids):
            it = arrays[k % len(arrays)]
            if len(it): of[e, 1] = it.nbytes // size; self.links[name + '_at'][8 * e] = self.links[name + '_of'][16 * e] = (name, places[k % len(arrays)])

    def scales(self, name, rows, columns):
        """The scales of a layer, and where the packed rows start."""
        both = [packed_rows(self.rng, rows, columns // 32, (1, 1, 2, 0) + (3,) * (it == 'packed')) if it in ('packed', 'usual') else (scales(self.rng, rows * columns // 32), np.zeros(0, np.uint32)) for it in self.kinds]
        self.table(name + 's', [it for it, _ in both], 1, [dict(odd=4, usual=3).get(it, 0) for it in self.kinds]); self.table(name + 'o', [it for _, it in both], 4)

    def maps(self, name, rows, columns, box, swizzle, stacked=False):
        """The weights of a layer and a tensor map for each expert, or one for all."""
        line = columns // 2; place = name + '_map'; self.links[place] = {}
        if stacked:
            self.b[name] = np.zeros((384 * rows, line), np.uint8); self.b[place] = tensor_map(384 * rows, line, box, swizzle).copy(); self.links[place][8] = (name, 0)
            for e in self.ids: self.b[name][e * rows:(e + 1) * rows] = raw(self.rng, (rows, line))
            return
        self.b[name] = raw(self.rng, (len(self.kinds) * rows, line)); self.b[place] = np.zeros((384, 128), np.uint8)
        for k, e in enumerate(self.ids): self.b[place][e] = tensor_map(rows, line, box, swizzle); self.links[place][128 * e + 8] = (name, k % len(self.kinds) * rows * line)


def chunk(rng, m, parts, packed):
    """The rows of a chunk's codes and scales, in up to four buffers one after another, or the scales in a buffer of their own. Returns the buffers, C++'s arguments and `AgSplit4`, and those of Rust."""
    codes, its = fp8(rng, (m, HIDDEN)), scales(rng, (m, 160)); codes[1] = 0; its[2, :3] = 0, 254, 255; ends = [m * i // parts for i in range(1, parts)] + [m] * (4 - parts); firsts = [0, *ends[:3]]
    if not packed: return dict(x=codes, xs=its), ['x', 'xs'], [None, 0, 0], Struct('QQQQiiii', *[None] * 4, *[0] * 4), [Slice('x', m * 320), *NOTHING * 3, Slice('xs', m * 10), u32s(*[NEVER] * 3), 320]
    rows = np.concatenate([codes, its, junk(rng, (m, 96), np.uint8)], 1); b = {f'x{i}': rows[a:z] for i, (a, z) in enumerate(zip(firsts, ends + [m])) if z > a}; has = lambda i: f'x{i}' if f'x{i}' in b else None
    slices = [it for i in range(4) for it in ([Slice(f'x{i}', b[f'x{i}'].size // 16)] if has(i) else NOTHING)]
    return b, ['x0', At('x0', HIDDEN)], [has(1), ends[0], 5376], Struct('QQQQiiii', *map(has, range(4)), *ends[:3], 5376), [*slices, *NOTHING, u32s(*(ends[i] if has(i + 1) else NEVER for i in range(3))), 336]


def u32s(*it): return np.array(it, np.uint32).tobytes()


# ---------------------------------------------------------------- tiled.rs
def tasks_96(sizes, columns, tile, together):
    """The tasks for blocks of 96 rows and 192 columns, for `together` tiles of rows at a time or, with 0, all of an expert's."""
    out = []
    for e, rows in enumerate(sizes):
        for part in range(-(-columns // 192)):
            if not together: out.append((-1, e, part)); continue
            for row in range(0, rows, 96 * together): out.append((row | min((rows - 1 - row) // 96, together - 1), e, part))
    it = np.zeros((len(out) + 2, 2), np.uint32); it[:len(out)] = [(a & NEVER, e | part << 16) for a, e, part in out]; it[len(out):] = 0, 0; return it


def boxes(rust, cpp, block, cases, **how):
    name = rust.split()[0]
    @test(rust, cases=cases, **{'seeds': 1, 'flips': 12} | how)
    def _(rng, sizes, tile=96, together=1, width=576, m=150, stacked=False, parts=1, packed=False, four=False, **more):
        it = Experts(rng, m, sizes); x, theirs, split, all_four, mine = chunk(rng, m, parts, packed); links = it.links
        for w in ('w1', 'w3'): it.maps(w, width, HIDDEN, (64, 96), 64, stacked); it.scales(w, width, HIDDEN)
        tasks = tasks_96(sizes, width, tile, together); n = len(tasks) - 2; b = x | it.b | dict(codes=junk(rng, (it.pairs, width), np.uint8), scales=junk(rng, (it.pairs, width // 32), np.uint8), tasks=tasks, count=np.array([n], np.uint32))
        one = lambda w: Struct('16Q', *np.frombuffer(b[w + '_map'].tobytes()[:128], np.uint64).tolist()[:1], w, *np.frombuffer(b[w + '_map'].tobytes()[:128], np.uint64).tolist()[2:]) if stacked else bytes(128)
        each = lambda w: [None if stacked else w + '_map', w + 's_at', w + 'o_at']; ours = lambda w: [Slice(w + '_map', b[w + '_map'].size // 128), Slice(w + 's_of', 384), Slice(w + 'o_of', 384)]
        size = {96: 79616, 64: 70528, 32: 61440}.get(tile) if block == 384 else 90368
        return b, Call(cpp(stacked, tile, four, more), n + 1, block, [one('w1'), one('w3'), *theirs, 'rows', 'shares', 'starts', 'active', *each('w1'), *each('w3'), 'codes', 'scales', HIDDEN, width, 'tasks', 'count', *split, all_four], size), \
            Call(name, n + 1, block, [*mine, Slice('rows'), Slice('shares'), Slice('starts'), Slice('active'), *ours('w1'), *ours('w3'), stacked, Slice('codes', it.pairs * width // 16), Slice('scales', it.pairs * width // 32), width, Slice('tasks', n + 2), Slice('count'), *more.values()], size), (), links


# The first one is a full tile, since a flipped result is looked for in one after the other.
WAYS = [dict(width=192), dict(stacked=True, parts=2, packed=True, width=128, sizes=(5, 20)), dict(parts=4, packed=True, four=True, width=320), dict(stacked=True, parts=4, packed=True, four=True, width=64, sizes=(7,))]
for tile, sizes in ((96, (3, 97)), (64, (33, 5)), (32, (17, 32))):
    boxes(f'up_{tile}', lambda stacked, tile, four, _: 'rt_prefill_moe_w1w3_p24d_384t_kernel' + said(stacked, tile, four), 384,
          [dict(sizes=(tile - 5,) if it == WAYS[0] else sizes, tile=tile) | it for it in WAYS] + ([dict(sizes=(98,), together=2, width=64)] if tile == 96 else []), flips=8)


for prime in (False, True):
    boxes('up_team' + ' first' * prime, lambda stacked, tile, four, more: 'rt_prefill_moe_w1w3_p24d_ws_kernel' + said(stacked, more['prime'], four), 512,
          [dict(sizes=(91,) if it == WAYS[0] else (3, 97), prime=prime) | it for it in WAYS] + [dict(sizes=(98,), together=2, width=64, prime=prime)], flips=8)


# ---------------------------------------------------------------- pipe.rs
# Each of four ranks has 576 of an expert's 2304 columns, and each of two 1152.
@test('up_by_sm', cases=[dict(sizes=(20, 9), parts=2, columns=192), dict(sizes=(40, 17, 97), parts=4)], seeds=1, flips=8)
@test('up_by_sm_1152', cases=[dict(sizes=(97,), parts=2, columns=192, width=1152), dict(sizes=(9,), parts=4, width=1152, columns=1152)], seeds=1, flips=4)
def _(rng, sizes, parts, m=150, blocks=2, width=576, columns=576):
    it = Experts(rng, m, sizes, ('usual',) * len(sizes)); x, _, _, all_four, mine = chunk(rng, m, parts, True); links = it.links
    for w in ('w1', 'w3'): it.maps(w, width, HIDDEN, (32, 96), 32); it.scales(w, width, HIDDEN)
    for w in ('w1', 'w3'):
        at, of = f'{w}_at', f'{w}_of'; it.b |= {at: np.zeros(384, np.uint64), of: np.zeros((384, 2), np.uint64)}; links |= {at: {}, of: {}}
        for k, e in enumerate(it.ids): it.b[of][e, 1] = width * HIDDEN // 32; links[at][8 * e] = links[of][16 * e] = (w, k % len(it.kinds) * width * HIDDEN // 2)
    tasks = tasks_96(sizes, columns, 96, 1); n = len(tasks) - 2; size = 94720
    b = x | it.b | dict(codes=junk(rng, (it.pairs, width), np.uint8), scales=junk(rng, (it.pairs, width // 32), np.uint8), tasks=tasks, count=np.array([n], np.uint32), next=np.zeros(1, np.uint32))
    return b, Call(f'rt_prefill_moe_w1w3_pipe_kernel<{width}>', blocks, 512, ['w1_map', 'w3_map', all_four, 'rows', 'shares', 'starts', 'active', 'w1_at', 'w3_at', 'w1s_at', 'w1o_at', 'w3s_at', 'w3o_at', 'codes', 'scales', 'tasks', 'count', 'next'], size), \
        Call('up_by_sm' + '_1152' * (width == 1152), blocks, 512, [Slice('w1_map', 384), Slice('w3_map', 384), *mine[:-4], *mine[-2:], Slice('rows'), Slice('shares'), Slice('starts'), Slice('active'), *(Slice(f'{w}_of', 384) for w in ('w1', 'w3')),
            *(Slice(f'{w}{of}_of', 384) for w in ('w1', 'w3') for of in 'so'), Slice('codes', it.pairs * width // 16), Slice('scales', it.pairs * width // 32), Slice('tasks', n + 2), Slice('count'), Slice('next', 1)], size), (), links


# ---------------------------------------------------------------- copied.rs
def copied(name, cpp, rows, size, cases, columns=96, ahead=False):
    @test(name, cases=cases, seeds=1, flips=12)
    def _(rng, sizes, width, m=150):
        it = Experts(rng, m, sizes); its = [(e, at) for e, n in enumerate(sizes) for at in range(0, n, rows)]; parts = width // columns; grid = (width // columns, len(its) + 1); links = it.links
        for w in ('w1', 'w3'): it.table(w, [raw(rng, (width, HIDDEN // 2)) for _ in it.kinds], 16); it.scales(w, width, HIDDEN)
        b = it.b | dict(x=fp8(rng, (m, HIDDEN)), xs=scales(rng, (m, 160)), codes=junk(rng, (it.pairs, width), np.uint8), scales=junk(rng, (it.pairs, width // 32), np.uint8)); b['x'][1] = 0; b['xs'][2, :3] = 0, 254, 255
        if ahead: b['tasks'] = np.array([(e | part << 16, at) for e, n in enumerate(sizes) for part in range(parts) for at in range(0, n, rows)] + [(0, 0)], np.uint32); grid = len(b['tasks']); b['count'] = i32(grid - 1); theirs, more = [None] * 3, ['tasks', 'count']; tasks = ['tasks', 'count']
        else: b |= dict(tile_expert=i32(*(e for e, _ in its), 0), tile_row=i32(*(at for _, at in its), 0), count=i32(len(its))); theirs, more = ['tile_expert', 'tile_row', 'count'], []; tasks = theirs
        ours = [Slice('tasks', grid) if k == 'tasks' else Slice(k) for k in tasks]; w_of = [w + of for w in ('w1', 'w3') for of in ('_', 's_', 'o_')]
        return b, Call(cpp, grid, 384, ['x', 'xs', 'rows', 'shares', 'starts', 'active', *theirs, *(k + 'at' for k in w_of), 'codes', 'scales', HIDDEN, width, *more, *([None] if ahead else [])], size), \
            Call(name, grid, 384, [Slice('x', m * 320), Slice('xs', m * 40), Slice('rows'), Slice('shares'), Slice('starts'), Slice('active'), *ours, *(Slice(k + 'of', 384) for k in w_of), Slice('codes', it.pairs * width // 16), Slice('scales', it.pairs * width // 32), width], size), (), links


copied('copied_128', 'rt_prefill_moe_w1w3_a4_opt_kernel<128>', 128, 57344, [dict(sizes=(3, 131), width=192), dict(sizes=(97,), width=96, m=200)])
copied('copied_64', 'rt_prefill_moe_w1w3_a4_opt_kernel<64>', 64, 40960, [dict(sizes=(33, 5), width=192)])
copied('copied_96', 'rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>', 96, 73728, [dict(sizes=(3, 97), width=192), dict(sizes=(50,), width=384)], columns=192)
copied('copied_ahead_128', 'rt_prefill_moe_w1w3_p16a_kernel<128, false>', 128, 86016, [dict(sizes=(3, 131), width=96), dict(sizes=(97,), width=192)], ahead=True)
copied('copied_ahead_64', 'rt_prefill_moe_w1w3_p16a_kernel<64, false>', 64, 61440, [dict(sizes=(33, 5, 70), width=96)], ahead=True)


# ---------------------------------------------------------------- down.rs
class Picks(Experts):
    """Rows that each picked six experts. A pair's slot is the place of its expert among the row's six. With `half`, only the rows of the first or the second prompt, which begins at row `second`. The numbers of the rows then begin at 0."""
    def __init__(self, rng, m, n, second=0, half=None, tile=128):
        rows = [np.sort(rng.choice(n, 6, replace=False)) for _ in range(m)]; of = [[r for r in range(m) if e in rows[r]] for e in range(n)]; super().__init__(rng, m, [len(it) for it in of]); self.kinds = ('packed', 'plain', 'odd')
        self.b |= dict(rows=np.array(sum(of, []), np.uint32), slots=np.array([rows[r].tolist().index(e) for e in range(n) for r in of[e]], np.uint8)); del self.b['shares']; starts = self.b['starts']
        middle = np.array([starts[e] + sum(r < second for r in of[e]) for e in range(n)] + [3] * (384 - n), np.int32); self.b['ends'] = np.append(starts[1:n + 1], np.full(384 - n, 9, np.int32)).astype(np.int32)
        if half == 0: self.b['ends'] = middle
        if half == 1: self.b['starts'] = np.append(middle, 5).astype(np.int32)
        its = [(e, at) for e in range(n) for at in range(0, int(self.b['ends'][e] - self.b['starts'][e]), tile)]; self.tiles = len(its)
        self.b |= dict(tile_expert=np.array([e for e, _ in its] + [77] * 3, np.int32), tile_row=np.array([at for _, at in its] + [55] * 3, np.int32), count=i32(len(its)), next=np.zeros(1, np.uint32))


def ring_state(rank, sends, links, ok=(1, 1, 1)):
    """`GpuRingDevState`, of which the kernels read three reservations at byte 256. `sends` has where the buffers are."""
    it = np.zeros(640, np.uint8)
    for i, at in enumerate(sends): it[256 + 64 * i:][:32] = np.frombuffer(np.array([0, 0, rank, i, ok[i], 0, 7 + i, 0], np.uint32).tobytes(), np.uint8); links[256 + 64 * i] = at
    return it


def down(label, name, cpp, cases, tile=128, **how):
    """`cpp` makes the C++ kernel's name and arguments from what the test has chosen."""
    @test(label, cases=cases, **{'seeds': 1, 'flips': 12, 'handover': 'a row has a counter for each tile of columns, which says whose turn it is to add'} | how)
    def _(rng, m=30, n=7, first=1, tiles=2, group=2, width=1280, blocks=2, shared='', ring=True, rank=2, which=4, split=0, turn=-1, half=None, in_place=False, ok=(1, 1, 1), two=False, header=0, stride=0, column=None, coded=False, inner=576, **more):
        ranks = 2304 // inner; band_from = first * 256 if column is None else column
        it = Picks(rng, m, n, split, half, tile); b, links = it.b, it.links; columns = (first + tiles) * 256; second = split if half is not None else 0; rows = m if half is None else split if half == 0 else m - split; stride = stride or tiles * 256
        it.table('w', [raw(rng, (columns, inner // 2)) for _ in it.kinds], 16); it.scales('s', columns, inner); b |= dict(x=fp8(rng, (it.pairs, inner)), xs=scales(rng, (it.pairs, inner // 32)))
        if half == 1: b['rows'] = b['rows'] + 1000
        first_row = 1000 + second if half == 1 else 0; at_second = split if half is None else 0; parts = [-(-split // ranks), -(-(m - split) // ranks)] if at_second else [-(-rows // ranks) + (turn > 0), 0]; q = sum(parts) if ring else rows
        b |= dict(own=floats(rng, (rows if in_place else q, stride)) if (in_place or 'in_own' in more) and shared else junk(rng, (rows if in_place else q, stride), np.float32), turns=np.zeros((rows, tiles if in_place else group), np.uint32))
        if not in_place: b['band'] = floats(rng, (rows, group * 256))
        if 'outside' in shared: b['outside'] = floats(rng, (rows, width))
        if coded: b |= dict(rest=junk(rng, 3 * q * stride, np.uint16), more=junk(rng, 3 * q * stride, np.uint16)); b['outside'][:, ::37] = np.tile([np.inf, np.nan, 1e-30, 1e-42, 0.0, -np.inf, 1e-9], width)[:b['outside'][:, ::37].shape[1]]
        if ring: b['slab'] = junk(rng, 4096 * 3 + 3 * 3 * q * stride * 4 + 4096, np.uint8); size = 4096 + 3 * q * stride * 4 // 4096 * 4096; links['ring'] = {}; b['ring'] = ring_state(rank, [('slab', 16 * i + i * 3 * q * stride * 4) for i in range(3)], links['ring'], ok)
        how = dict(b=b, outside='outside' if 'outside' in shared else None, first=first, tiles=tiles, group=group, width=width, stride=stride, band_from=band_from, in_band='band' in shared, ring='ring' if ring else None, which=which, q=q if ring else rows, split=at_second, parts=parts if at_second else [0, 0],
                   turn=turn, ends='ends' if half is not None else None, first_row=first_row, limit=more.pop('limit', 0), m=m, rows=rows, peer=(q * stride * 4 + 256) * (header > 0), codes=[2 * q * stride, 'rest', 'more'] if coded else [0, None, None], inner=inner, **more)
        if 'expert' in shared: b |= dict(shx=fp8(rng, (rows, 576)), shxs=scales(rng, (rows, 18)), shw=fp8(rng, (columns, 576)), shws=scales(rng, (columns // 32, 18)))
        flags = {it: more.get(it, False) for it in ('keep', 'early', 'one_fence', 'full_fence', 'in_own', 'drop')}; slice_or = lambda name, *size: Slice(name, *size) if name in b else NOTHING; size = {128: 65536, 64: 49152}[tile]; called, theirs = cpp(how)
        return {k: v for k, v in b.items() if k != 'ends' or half is not None}, Call(called, blocks, 512, ['x', 'xs', 'rows', 'slots', 'starts', 'active', 'tile_expert', 'tile_row', 'count', 'w_at', 'ss_at', 'so_at', how['outside'], None if in_place else 'band', 'turns', 'own', 'next', width, first, tiles, stride, band_from, how['in_band'], *theirs], size), \
            Call(name, blocks, 512, flat([Slice('x', it.pairs * inner // 16), Slice('xs', it.pairs * inner // 64), Slice('rows'), Slice('slots'), Slice('starts'), Slice('ends') if half is not None else NOTHING, Slice('active'), Slice('tile_expert'), Slice('tile_row'), Slice('count'), Slice('w_of', 384), Slice('ss_of', 384), Slice('so_of', 384),
                slice_or('outside', rows * width // 4), how['limit'], how['in_band'], slice_or('band', rows * group * 64), Slice('turns', b['turns'].size), Slice('own', b['own'].size // 4), in_place, Slice('next', 1), first, tiles, group, width, stride, band_from, first_row, u32s(parts[0] if two else how['q'], at_second, *how['parts'], turn & NEVER),
                Slice('ring', 3, 256) if ring else NOTHING, which, slice_or('slab', b['slab'].size // 16 if ring else 0), header // 16, how['peer'] // 16, parts[0] * stride // 4 if two else 0, two, *flags.values(), slice_or('shx', rows * 36), slice_or('shxs', rows * 9), slice_or('shw', columns * 36), slice_or('shws', columns // 32 * 9), how['codes'][0], slice_or('rest', 3 * q * stride // 4), slice_or('more')]), size), (), links


def tail_24a(it, extra=bytes(1), second=0):
    shared = ['shx', 'shxs', 'shw', 'shws', it['rows']] if 'shx' in it['b'] else [None] * 4 + [0]
    return [it['group'], it['ring'], it['which'], it['q'], it['split'], *it['parts'], it['ends'], it['first_row'], it['m'], it['turn'], it['limit'], *shared, second, it.get('keep', False), extra]


def raw_24a(it):
    return f"rt_prefill_moe_w2_p24a_kernel{said(it.get('drop', False), 'shx' in it['b'], False, False)[:-1]}, ds41::runtime::P24aRawTx, {said(it.get('early', False), it.get('one_fence', False), False)[1:-1]}, {it['inner']}>", tail_24a(it)
def two_24a(it):
    q, _ = it['parts']; mine = {**it, 'q': q, 'parts': [0, it['parts'][1]]}
    return f"rt_prefill_moe_w2_p24a_kernel{said(it.get('drop', False), False, True, it['tiles'] == 1)[:-1]}, ds41::runtime::P24aRawTx, {said(False, False, it['ends'] is not None)[1:-1]}, 576>", tail_24a(mine, second=q * it['stride'])
def band_24a(it):
    return f"rt_prefill_moe_w2_p24a_kernel{said(it.get('drop', False), False, False, False)[:-1]}, ds41::prefill_p16l::cuda::BandTx<{str(it['codes'][0] > 0).lower()}>, false, false, false, 576>", tail_24a(it, Struct('4Q', it['peer'], *it['codes']))
def of_16b(tile):
    def make(it):
        ring = it['ring'] is not None; mode = int(it['peer'] > 0) + (it['codes'][0] > 0)
        return 'rt_prefill_moe_w2_p16b_kernel' + said(tile, False, ring, it.get('drop', False), mode), [it['group'], it['ring'], it['which'], it['q'] if ring else 0, it['split'], *it['parts'], it['peer'], *it['codes'], it['ends'], it['first_row'], it['m'], it['turn'], it['limit']]
    return make
def older(kernel, *forced):
    return lambda it: (kernel, [*(it['group'] for _ in forced), it['ends'], it['first_row'], it['m']])


# A band with more than 9728 rows is made in two halves, by a launch each: `column` is where the whole band starts.
down('down, half a band', 'down', raw_24a, [dict(shared='expert', first=first, tiles=1, group=1, stride=512, column=512, drop=True) for first in (2, 3)], flips=24)
down('down', 'down', raw_24a, [dict(m=151, tiles=1, group=1, drop=True, keep=True), dict(shared='band', tiles=3, blocks=3, one_fence=True), dict(shared='band outside', limit=11, split=13, drop=True, early=True), dict(shared='outside', ring=False, one_fence=True, drop=True),
                               dict(turn=3, half=1, split=12), dict(half=0, split=17, early=True, ok=(1, 0, 1))])
for name, how in (('', {}), (' early', dict(early=True)), (' with one fence', dict(one_fence=True))):
    down('down with the shared expert' + name, 'down', raw_24a, [dict(shared='expert', drop=True, m=131 if not name else 20, tiles=2 if name else 1, group=2, **how), dict(shared='expert', tiles=2 if 'early' in how else 3, blocks=3, m=20, **how)], flips=12 if not name else 4)
for name, how in ((' early', dict(early=True)), (' with one fence', dict(one_fence=True)), ('', {})): down('down without it' + name, 'down', raw_24a, [dict(m=12, drop=True, **how), dict(m=12, tiles=3 if not how else 2, **how)], flips=2)
# Up to 768 rows that the ranks share go another way than more rows: a kernel for the shared expert, and then the one for few rows. The sums have to be the same.
# The C++ has the shared expert's part in `shared`, and ours in `band`, where each block adds to it in turn. In the tests above the C++ does that too.
@test('down, for few rows', cases=[dict(m=30), dict(m=150, tiles=1), dict(m=40, n=20, tiles=1)], seeds=2, flips=12, over=('band',), handover='a row has a counter for each tile of columns, which says whose turn it is to add')
def _(rng, m, n=7, tiles=2):
    width = tiles * 256; it = Picks(rng, m, n); it.table('w', [raw(rng, (width, 288)) for _ in it.kinds], 16); it.scales('s', width, 576); b = it.b; del b['ends']
    b |= dict(x=fp8(rng, (it.pairs, 576)), xs=scales(rng, (it.pairs, 18)), shx=fp8(rng, (m, 576)), shxs=scales(rng, (m, 18)), shw=fp8(rng, (width, 576)), shws=scales(rng, (width // 32, 18)), sums=junk(rng, (m, width), np.float32))
    alone = dict(experts=i32(n), next_64=np.zeros(1, np.uint32), turns_64=np.zeros((m, width // 64), np.uint32), shared=junk(rng, (m, width), np.float32), next_=b.pop('next'), turns=np.zeros((m, tiles), np.uint32), band=junk(rng, (m, width), np.float32))
    cpp = [Call('rt_linear_mxfp8_mma_tiled_kernel<false, 128, 128, false>', (width // 128, -(-m // 128)), 256, ['shx', 'shxs', 'shw', 'shws', 'shared', m, width, 576, 0, 0, 576, 576, 0, width, 0, 0, 0, 0, 0]),
           Call('rt_moe_decode_w2_fast_p13c_kernel<576, 2, 2, true, false, false>', 6, 128, ['x', 'xs', 'starts', 'active', 'experts', 'w_at', 'ss_at', 'so_at', 'sums', width, 'next_64', 'rows', 'slots', 'shared', 'turns_64', None, None])]
    return b | alone, cpp, Call('down', 2, 512, flat([Slice('x', it.pairs * 36), Slice('xs', it.pairs * 9), Slice('rows'), Slice('slots'), Slice('starts'), NOTHING, Slice('active'), Slice('tile_expert'), Slice('tile_row'), Slice('count'), Slice('w_of', 384), Slice('ss_of', 384), Slice('so_of', 384), NOTHING, 0, False,
        Slice('band', m * width // 4), Slice('turns'), Slice('sums', m * width // 4), False, Slice('next_', 1), 0, tiles, tiles, width, width, 0, 0, u32s(m, 0, 0, 0, NEVER), NOTHING, 0, NOTHING, 0, 0, 0, False, False, False, False, False, False, True,
        Slice('shx', m * 36), Slice('shxs', m * 9), Slice('shw', width * 36), Slice('shws', width // 32 * 9), 0, NOTHING, NOTHING]), 65536), tuple(alone), it.links


# Each of two ranks has 1152 of an expert's 2304 columns, and half of the rows is the other's. The mover sends one tile of columns at a time.
down('down_1152', 'down_1152', raw_24a, [dict(it, inner=1152) for it in (dict(m=151, tiles=1, group=1, rank=1, drop=True, keep=True), dict(m=40, tiles=1, group=1, rank=0, shared='outside', limit=40, early=True, drop=True), dict(shared='band', tiles=3, blocks=3, rank=1, one_fence=True), dict(shared='band outside', limit=11, split=13, rank=0, early=True, one_fence=True),
                                         dict(shared='outside', ring=False, drop=True), dict(half=1, split=12, rank=0), dict(half=0, split=17, rank=1, early=True, ok=(0, 1, 1)))])


down('down to a band', 'down', band_24a, [dict(header=128, m=20, drop=True), dict(header=128, split=9, shared='band')], flips=4)
down('down, coded', 'down_coded', band_24a, [dict(header=128, m=20, coded=True, shared='outside', drop=True), dict(header=128, split=9, m=40, coded=True, shared='band outside')])
down('down for two', 'down_two', two_24a, [dict(two=True, split=13, drop=True, tiles=2, ok=(1, 1, 1)), dict(two=True, split=22, tiles=1, group=1, stride=512, m=41), dict(two=True, split=22, tiles=1, group=1, stride=512, m=41, drop=True, which=2), dict(two=True, split=9, shared='outside', tiles=4, m=14)])
for tile, name in ((128, 'down'), (64, 'down_64')):
    full = dict(full_fence=True, m=20); alone = dict(in_place=True, ring=False, m=20)
    down(f'{name}, first', name, of_16b(tile), [dict(full, m=77 if tile == 64 else 20, drop=True), dict(full, shared='band', tiles=3), dict(full, turn=2, header=128, drop=True), dict(full, header=128, m=9, split=4)] + ([dict(full, ring=False)] if tile == 128 else []), tile=tile, flips=12 if tile == 64 else 2)
    down(f'{name}, first, coded', f'{name}_coded', of_16b(tile), [dict(full, header=128, coded=True, shared='outside', drop=drop) for drop in (True, False)], tile=tile, flips=6)
    for kernel, forced, how in ((f'rt_prefill_moe_w2_p13e_kernel<{tile}, true>', [1], full), (f'rt_prefill_moe_w2_c4_opt_kernel<{tile}, true>', [], full), (f'rt_prefill_moe_w2_p15l_ldmat_kernel<{tile}, 256, true, false>', [1], {})):
        down(f'{name}, {kernel[18:-6]}', name, older(kernel, *forced), [dict(alone, shared='band', tiles=3, group=3) | how, dict(alone, shared='outside') | how], tile=tile, flips=2)
    # With a band of its own for the sums. The oldest one takes the shared expert's part from that band and has no groups.
    for kernel, forced, how, group in ((f'rt_prefill_moe_w2_p13e_kernel<{tile}, false>', [1], full, 2), (f'rt_prefill_moe_w2_c4_opt_kernel<{tile}, false>', [], full, 3),
                                       (f'rt_prefill_moe_w2_p15l_ldmat_kernel<{tile}, 256, false, false>', [1], {}, 2)):
        down(f'{name}, {kernel[18:-6]} apart', name, older(kernel, *forced), [dict(how, ring=False, m=20, tiles=3, group=group), dict(how, ring=False, m=20, shared='band') | (dict(in_own=True) if forced else {})], tile=tile, flips=8 if 'p13e' in kernel else 2)


# ---------------------------------------------------------------- down_small.rs
for name, (drop, pair, fused), cases, flips in (
        ('down_32_by_64', (True, True, True), [dict(m=75, tiles=1, most=NEVER, blocks=2), dict(m=70, tiles=2, split=34, ok=(1, 0, 1)), dict(m=30, tiles=3, turn=2, ring=False)], 12),
        ('down_32_by_64, one slice', (True, False, True), [dict(m=40, tiles=2, turn=3)], 2), ('down_32_by_64, kept', (False, True, True), [dict(m=40, tiles=2)], 2), ('down_32_by_64, one slice, kept', (False, False, True), [dict(m=40, tiles=2)], 2),
        ('down_32_by_64 without the shared expert', (True, True, False), [dict(m=45, tiles=16, n=6, shared='outside', blocks=3), dict(m=45, tiles=2, shared='band', most=NEVER)], 8),
        ('down_32_by_64 without it, one slice', (True, False, False), [dict(m=40, tiles=2)], 2), ('down_32_by_64 without it, kept', (False, True, False), [dict(m=40, tiles=2)], 2), ('down_32_by_64 without it, one slice, kept', (False, False, False), [dict(m=40, tiles=2)], 2)):
    @test(name, cases=cases, seeds=1, flips=flips, handover='a row has a counter for each tile of columns, which says whose turn it is to add')
    def _(rng, m=30, n=7, first=1, tiles=2, blocks=3, shared='', ring=True, rank=2, which=4, split=0, turn=-1, ok=(1, 1, 1), most=0, width=1280, drop=drop, pair=pair, fused=fused):
        most = most or (64 if pair else 32); it = Picks(rng, m, n, 0, None, min(most, 4096)); b, links = it.b, it.links; columns, stride = (first + tiles) * 64, tiles * 64; del b['ends']
        it.table('w', [raw(rng, (columns, 288)) for _ in it.kinds], 16); it.scales('s', columns, 576); parts = [-(-split // 4), -(-(m - split) // 4)] if split else [-(-m // 4) + (turn > 0), 0]; q = sum(parts)
        b |= dict(x=fp8(rng, (it.pairs, 576)), xs=scales(rng, (it.pairs, 18)), band=floats(rng, (m, stride)), own=junk(rng, (q, stride), np.float32), turns=np.zeros((m, tiles), np.uint32))
        if shared == 'outside': b['outside'] = floats(rng, (m, width))
        if fused: b |= dict(shx=fp8(rng, (m, 576)), shxs=scales(rng, (m, 18)), shw=fp8(rng, (columns, 576)), shws=scales(rng, (columns // 32, 18)))
        if ring: b['slab'] = junk(rng, 3 * 3 * q * stride * 4 + 64, np.uint8); links['ring'] = {}; b['ring'] = ring_state(rank, [('slab', 16 * i + i * 3 * q * stride * 4) for i in range(3)], links['ring'], ok)
        slice_or = lambda name, *size: Slice(name, *size) if name in b else NOTHING; name_or = lambda it: it if it in b else None
        theirs = Struct('4QQ', *map(name_or, ('shx', 'shxs', 'shw', 'shws')), m if fused else 0)
        return b, Call('rt_ced_w2_direct_mr_p24b_kernel' + said(576, 2, 2, drop, pair, fused), blocks, 128, ['x', 'xs', 'rows', 'slots', 'starts', 'active', 'tile_expert', 'tile_row', 'count', 'w_at', 'ss_at', 'so_at', name_or('outside'), 'band', 'turns', 'own', 'next',
                width, first * 64, stride, shared == 'band', name_or('ring'), which, q, turn, most == NEVER, theirs, split, *(parts if split else (0, 0))]), \
            Call('down_32_by_64', blocks, 128, flat([Slice('x', it.pairs * 36), Slice('xs', it.pairs * 9), Slice('rows'), Slice('slots'), Slice('starts'), Slice('active'), Slice('tile_expert'), Slice('tile_row'), Slice('count'), Slice('w_of', 384), Slice('ss_of', 384), Slice('so_of', 384),
                slice_or('outside', m * width // 4), shared == 'band', Slice('band', m * stride // 4), Slice('turns', m * tiles), Slice('own', q * stride // 4), Slice('next', 1), width, first * 64, stride, u32s(q, split, *(parts if split else (0, 0)), turn & NEVER),
                Slice('ring', 3, 256) if ring else NOTHING, which, slice_or('slab', b['slab'].size // 16 if ring else 0), most, drop, slice_or('shx', m * 36), slice_or('shxs', m * 9), slice_or('shw', columns * 36), slice_or('shws', columns // 32 * 9)])), (), links


# The original has kernels for up to 64 rows at a time only for four ranks, and with two it takes the large one. The sums have to be the same. The C++ gets a list
# of tiles, counters and a band of its own, for its tiles are larger.
def as_large(name, block, cases, size=0, **how):
    @test(name, cases=cases, over=('band',), handover='a row has a counter for each tile of columns, which says whose turn it is to add', **{'seeds': 1, 'flips': 12} | how)
    def _(rng, m, n=7, first=0, tiles=2, blocks=3, shared='', ring=False, rank=1, which=4, split=0, ok=(1, 1, 1), most=32, inner=1152):
        wide, width = (64, 1280) if block == 128 else (256, HIDDEN); large = Picks(rng, m, n); b, links = large.b, large.links; columns, stride = (first + tiles) * 256, tiles * 256; del b['ends']; b['starts'][n:] = large.pairs
        its = [(e, at) for e in range(n) for at in range(0, int(b['starts'][e + 1] - b['starts'][e]), most)]; parts = [-(-split // 2), -(-(m - split) // 2)] if split else [-(-m // 2), 0]; q = sum(parts) if ring else m; turn = -1 if ring else NEVER - 2 ** 32
        large.table('w', [raw(rng, (columns, inner // 2)) for _ in large.kinds], 16); large.scales('s', columns, inner); mine = tiles * 256 // wide
        b |= dict(x=fp8(rng, (large.pairs, inner)), xs=scales(rng, (large.pairs, inner // 32)), own=junk(rng, (q, stride), np.float32)); begun = floats(rng, (m, stride))
        alone = dict(tile_expert_=b.pop('tile_expert'), tile_row_=b.pop('tile_row'), count_=b.pop('count'), next_=b.pop('next'), turns_=np.zeros((m, tiles), np.uint32), band_=begun.copy(), band=begun, next=np.zeros(1, np.uint32), turns=np.zeros((m, mine), np.uint32))
        if block == 128: b |= dict(tile_expert=np.array([e for e, _ in its] + [77], np.int32), tile_row=np.array([at for _, at in its] + [55], np.int32), count=i32(len(its)))
        if shared == 'outside': b['outside'] = floats(rng, (m, width))
        if ring: b['slab'] = junk(rng, 3 * 3 * q * stride * 4 + 64, np.uint8); links['ring'] = {}; b['ring'] = ring_state(rank, [('slab', 16 * i + i * 3 * q * stride * 4) for i in range(3)], links['ring'], ok)
        outside = 'outside' if shared == 'outside' else None; tail = dict(b=b, inner=inner, group=tiles, ring='ring' if ring else None, which=which, q=q, split=split, parts=parts if split else [0, 0], ends=None, first_row=0, m=m, turn=turn, limit=0, rows=m); called, theirs = raw_24a(tail)
        cpp = Call(called, blocks, 512, ['x', 'xs', 'rows', 'slots', 'starts', 'active', 'tile_expert_', 'tile_row_', 'count_', 'w_at', 'ss_at', 'so_at', outside, 'band_', 'turns_', 'own', 'next_', width, first, tiles, stride, first * 256, shared == 'band', *theirs], 65536)
        head = [Slice('x', large.pairs * inner // 16), Slice('xs', large.pairs * inner // 64), Slice('rows'), Slice('slots'), Slice('starts')]; table = [Slice(f'{k}_of', 384) for k in ('w', 'ss', 'so')]; places = u32s(q, split, *(parts if split else (0, 0)), NEVER)
        out = [Slice('outside', m * width // 4) if outside else NOTHING]; band, own = Slice('band', m * stride // 4), Slice('own', q * stride // 4); reserved, slab = (Slice('ring', 3, 256), Slice('slab', b['slab'].size // 16)) if ring else (NOTHING, NOTHING); in_band = shared == 'band'
        port = Call(name, blocks, 128, flat([*head, Slice('active'), Slice('tile_expert'), Slice('tile_row'), Slice('count'), *table, *out, in_band, band, Slice('turns', m * mine), own, Slice('next', 1), width, first * 256, stride, places, reserved, which, slab, most, False, *[NOTHING] * 4])) if block == 128 else \
            Call(name, blocks, 512, flat([*head, NOTHING, Slice('active'), 0, *table, *out, band, Slice('turns', m * mine), own, Slice('next', 1), reserved, which, places, 0, slab, first, tiles, stride, first * 256, in_band, False]), size)
        return b | alone, cpp, port, tuple(alone), links


FEW = [dict(m=70, tiles=1, shared='outside'), dict(m=40, tiles=5, n=6, shared='outside'), dict(m=33, tiles=2, first=1, shared='band', ring=True, rank=0), dict(m=45, tiles=1, split=20, ring=True, ok=(1, 0, 1))]
as_large('down_32_by_64_1152', 128, FEW + [dict(m=75, tiles=1, most=64, ring=True, rank=1)]); as_large('down_by_expert_1152', 512, FEW, 96848)


# ---------------------------------------------------------------- slots.rs
def to_parts(rng, m, n, first, width, tile):
    """Picks of experts whose outputs from column `first` on go to a place for each pair."""
    it = Picks(rng, m, n, 0, None, tile); columns = first + width; b = it.b; del b['ends']
    it.table('w', [raw(rng, (columns, 288)) for _ in it.kinds], 16); it.scales('s', columns, 576)
    b |= dict(x=fp8(rng, (it.pairs, 576)), xs=scales(rng, (it.pairs, 18)), parts=junk(rng, (m, 6, width), np.float32)); return it, b


def table_of(it, *names): return [Slice(f'{k}_of', 384) for k in names]


@test('few_rows_to_parts', cases=[dict(m=60, n=7, width=256, blocks=3), dict(m=20, n=9, first=256, width=512, blocks=2)], seeds=1, flips=12)
def _(rng, m, n, width, blocks, first=0):
    it, b = to_parts(rng, m, n, first, width, 32); links = it.links; del b['tile_expert'], b['tile_row']; listed = np.flatnonzero(np.diff(b['starts'][:n + 1].astype(np.int64)) >= 0)[::-1].astype(np.int32); b |= dict(listed=np.append(listed, 99).astype(np.int32), count=i32(len(listed)))
    return b, Call('rt_ced_w2_sparse_slot_p18b_kernel<576, 2, 2>', blocks, 128, ['x', 'xs', 'rows', 'slots', 'starts', 'active', 'listed', 'count', 'w_at', 'ss_at', 'so_at', 'parts', 'next', HIDDEN, first, width]), \
        Call('few_rows_to_parts', blocks, 128, [Slice('x', it.pairs * 36), Slice('xs', it.pairs * 9), Slice('rows'), Slice('slots'), Slice('starts'), Slice('active'), Slice('listed'), Slice('count'), *table_of(it, 'w', 'ss', 'so'), *quarters(b, 'parts'), Slice('next', 1), first, width]), (), links


@test('many_rows_to_parts', cases=[dict(m=150, n=7, width=256), dict(m=40, n=6, first=256, width=512)], seeds=1, flips=12)
def _(rng, m, n, width, first=0):
    it, b = to_parts(rng, m, n, first, width, 128); links = it.links; del b['next']; grid = (width // 256 + 1, it.tiles + 2)
    return b, Call('rt_ced_w2_dense_slot_p18b_kernel<128, 256>', grid, 512, ['x', 'xs', 'rows', 'slots', 'starts', 'active', 'tile_expert', 'tile_row', 'count', 'w_at', 'ss_at', 'so_at', 'parts', HIDDEN, first, width], 65536), \
        Call('many_rows_to_parts', grid, 512, [Slice('x', it.pairs * 36), Slice('xs', it.pairs * 9), Slice('rows'), Slice('slots'), Slice('starts'), Slice('active'), Slice('tile_expert'), Slice('tile_row'), Slice('count'), *table_of(it, 'w', 'ss', 'so'), *quarters(b, 'parts'), first, width], 65536), (), links


for width_, drop_, cases_ in ((256, True, [dict(m=9, ok=(1, 0, 1)), dict(m=7, shared='band', turn=2), dict(m=5, failed=1, shared='all')]), (512, True, [dict(m=6, shared='all')]), (1024, False, [dict(m=5, shared='all', turn=1)]), (256, False, [dict(m=5)])):
    @test(f'sum_parts_{width_}' + ('' if drop_ else ', kept'), cases=cases_, seeds=1, flips=12)
    def _(rng, m, shared=None, turn=-1, ok=(1, 1, 1), failed=0, rank=2, which=4, width=width_, drop=drop_):
        q = -(-m // 4) + (turn > 0); stride = 2 * width; links = {}; first = 3 * width
        b = dict(parts=floats(rng, (m, 6, width)), own=junk(rng, (q, stride), np.float32), slab=junk(rng, 3 * 3 * q * stride * 4 + 64, np.uint8)); links['ring'] = {}
        b['ring'] = ring_state(rank, [('slab', 16 * i + i * 3 * q * stride * 4) for i in range(3)], links['ring'], ok); b['ring'][20] = failed
        if shared: b['shared'] = floats(rng, (m, width if shared == 'band' else HIDDEN))
        band = shared == 'band'
        return b, Call(f'rt_ced_w2_slot6_combine_p18b_kernel<true, {str(drop).lower()}>', m + 1, width // 4, ['parts', 'shared' if shared else None, 'own', m, HIDDEN, first, width, stride, first - width, 'ring', which, q, turn, width if band else 0, first if band else 0]), \
            Call(f'sum_parts_{width}', m + 1, width // 4, flat([*quarters(b, 'parts'), *(quarters(b, 'shared') if shared else NOTHING), width if band else HIDDEN, 0 if band else first, *quarters(b, 'own'), m, stride, width, u32s(q, 0, 0, 0, turn & 0xFFFFFFFF),
                Slice('ring', 3, 256), which, Slice('ring', 1, 20), Slice('slab', b['slab'].size // 16), drop])), (), links


# ---------------------------------------------------------------- chunks.rs
@test('two_chunks_to_parts', cases=[dict(m=160, n=7, second=70), dict(m=20, n=9, second=12, tiles=2, first=128, strides=(256, 640)), dict(m=9, n=8, second=0)], seeds=1, flips=12)
def _(rng, m, n, second, tiles=1, first=0, strides=(128, 128)):
    it = Picks(rng, m, n, second, 0); b, links, columns = it.b, it.links, first + tiles * 128; b['middles'] = b.pop('ends'); starts = b['starts']; starts[n:] = it.pairs
    for name in ('tile_expert', 'tile_row', 'count', 'next'): del b[name]
    it.table('w', [raw(rng, (columns, 288)) for _ in it.kinds], 16); it.scales('s', columns, 576)
    b |= dict(x=fp8(rng, (it.pairs, 576)), xs=scales(rng, (it.pairs, 18)), a=junk(rng, (max(second, 1), 6, strides[0]), np.float32), b=junk(rng, (m - second, 6, strides[1]), np.float32)); grid = (n + 2, tiles)
    return b, Call('rt_dual_mb_w2_pairs', grid, 256, [Struct('4Q', 'x', 'xs', 'rows', 'slots'), Struct('3Q', 'w_at', 'ss_at', 'so_at'), 'starts', 'middles', 'active', second, first, 'a', strides[0], 'b', strides[1]], 69632), \
        Call('two_chunks_to_parts', grid, 256, [Slice('x', it.pairs * 36), Slice('xs', it.pairs * 9), Slice('rows'), Slice('slots'), Slice('starts'), Slice('middles'), Slice('active'), *table_of(it, 'w', 'ss', 'so'), second, first, *quarters(b, 'a'), strides[0], *quarters(b, 'b'), strides[1]], 69632), (), links


@test('sum_chunk_parts', cases=[dict(m=9), dict(m=7, shared=True, columns=128, offset=128, ok=(1, 0, 1)), dict(m=10, shared=True, split=6, first_row=0, which=5), dict(m=5, split=6, first_row=6, columns=256, offset=256), dict(m=6, sends=False)], seeds=1, flips=12)
def _(rng, m, shared=False, columns=256, offset=0, first_row=0, split=0, rank=2, which=4, ok=(1, 1, 1), sends=True, column=512):
    of = [-(-split // 4), 2] if split else [-(-m // 4), 0]; q, stride, links = sum(of), 512, {}; size = 3 * q * stride * 4; parts = of if split else [0, 0]
    b = dict(parts=floats(rng, (m, 6, columns)), own=junk(rng, (q, stride), np.float32), slab=junk(rng, 3 * size + 64, np.uint8)); links['ring'] = {}
    b['parts'][0, 0, :9] = -0.0; b['parts'][0, 1:, :5] = -0.0; b['ring'] = ring_state(rank, [('slab', 16 * i + i * size) for i in range(3)], links['ring'], ok)
    if not sends: del links['ring'][256 + 64 * (which % 3)]
    if shared: b['shared'] = floats(rng, (m, HIDDEN))
    plan = Struct('?3x5iQQ4iI2i4xQQ', True, 5, 2, stride, 2, q, q * stride, q * stride * 4, split, *parts, -1, 0, 0, 0, 0, 0); blocks = -(-m * columns // 1024) + 1
    return b, Call('rt_dual_mb_w2_reduce', blocks, 256, ['parts', 'shared' if shared else None, m, columns, offset, column, first_row, 'own', 'ring', which, plan]), \
        Call('sum_chunk_parts', blocks, 256, flat([*quarters(b, 'parts'), *(quarters(b, 'shared') if shared else NOTHING), m, columns, offset, column, first_row, *quarters(b, 'own'), Slice('ring', 3, 256), which, u32s(q, split, *parts, 0xFFFFFFFF), stride, q * stride // 4,
            Slice('slab', b['slab'].size // 16)])), (), links


@test('down_by_expert', cases=[dict(m=70, tiles=1), dict(m=24, tiles=2, shared='outside', split=9, drop=True, ok=(1, 0, 1)), dict(m=20, shared='band', ring=False), dict(m=22, two=True, split=13, drop=True, half=None), dict(m=22, half=1, split=8, tiles=1), dict(m=12, n=6, half=0, split=9, sends=False)],
      seeds=1, flips=12, handover='a row has a counter for each tile of columns, which says whose turn it is to add')
def _(rng, m, n=7, first=1, tiles=2, blocks=3, shared='', ring=True, rank=2, which=4, split=0, half=None, two=False, drop=False, ok=(1, 1, 1), sends=True):
    it = Picks(rng, m, n, split, half); b, links = it.b, it.links; columns, rows, stride = (first + tiles) * 256, m if half is None else split if half == 0 else m - split, tiles * 256 + 256
    for name in ('tile_expert', 'tile_row', 'count'): del b[name]
    b['starts'][n:] = b['ends'][n:] = b['starts'][n]  # This kernel looks at all 384 experts, also at those that nobody picked.
    if half is None: del b['ends']
    it.table('w', [raw(rng, (columns, 288)) for _ in it.kinds], 16); it.scales('s', columns, 576); at_second = split if half is None else 0; of = [-(-split // 4), -(-(m - split) // 4)] if at_second else [-(-rows // 4), 0]; q = sum(of) if ring else rows; size = 3 * q * stride * 4
    b |= dict(x=fp8(rng, (it.pairs, 576)), xs=scales(rng, (it.pairs, 18)), band=floats(rng, (rows, tiles * 256)), turns=np.zeros((rows, tiles), np.uint32), own=junk(rng, (q, stride), np.float32))
    first_row = split if half == 1 else 0; second = of[0] * stride if two else 0; name_or = lambda it: it if it in b else None
    if shared == 'outside': b['outside'] = floats(rng, (rows, HIDDEN))
    if ring: b['slab'] = junk(rng, 3 * size + 64, np.uint8); links['ring'] = {}; b['ring'] = ring_state(rank, [('slab', 16 * i + i * size) for i in range(3)], links['ring'], ok)
    if not sends: del links['ring'][256 + 64 * (which % 3)]
    parts = of if at_second else [0, 0]; its_q = of[0] if two else q
    return b, Call('ds41::prefill_p42a::resident', blocks, 512, [Struct('7Qi4x3Q', 'x', 'xs', 'rows', 'slots', 'starts', name_or('ends'), 'active', first_row, 'w_at', 'ss_at', 'so_at'),
            Struct('6Q5i4xQ', name_or('outside'), 'band', 'turns', 'own', 'next', name_or('ring'), which, its_q, at_second, *parts, second), Struct('4i2?2x', first, tiles, stride, first * 256, shared == 'band', drop)], 96848), \
        Call('down_by_expert', blocks, 512, flat([Slice('x', it.pairs * 36), Slice('xs', it.pairs * 9), Slice('rows'), Slice('slots'), Slice('starts'), Slice('ends') if 'ends' in b else NOTHING, Slice('active'), first_row, *table_of(it, 'w', 'ss', 'so'), *(quarters(b, 'outside') if 'outside' in b else NOTHING),
            *quarters(b, 'band'), Slice('turns', b['turns'].size), *quarters(b, 'own'), Slice('next', 1), Slice('ring', 3, 256) if ring else NOTHING, which, u32s(its_q, at_second, *parts, 0xFFFFFFFF), second // 4, Slice('slab', b['slab'].size // 16 if ring else 0) if ring else NOTHING,
            first, tiles, stride, first * 256, shared == 'band', drop]), 96848), (), links


# ---------------------------------------------------------------- mapped.rs
def mapped(rng, m, n, k, width=None, w_rows=None, w_width=None, slices=1):
    """`x` and the weights in e4m3 with their scales, and what adds tensor maps for them."""
    width, w_rows, w_width = width or k * slices, w_rows or n, w_width or k * slices; b = dict(x=fp8(rng, (m, width)), x_scales=scales(rng, (m, width // 32)), w=fp8(rng, (w_rows, w_width)), w_scales=scales(rng, (-(-w_rows // 32), w_width // 32), 112, 121))
    b['x'][min(3, m - 1)] = 0; return b


def by_value(b, name, box, wide=64):
    """A tensor map as an argument."""
    rows, columns = b[name].shape; its = np.frombuffer(tensor_map(rows, columns, (wide, box), wide).tobytes(), np.uint64).tolist(); return Struct('16Q', its[0], name, *its[2:])


@test('mapped_queries', cases=[dict(m=140, n=512, k=192, w_row=32), dict(m=30, n=640, k=64, turn=False), dict(m=300, n=256, k=128)], flips=12)
def _(rng, m, n, k, w_row=0, turn=True):
    b = mapped(rng, m, n, k, w_rows=w_row + n) | dict(y=junk(rng, (m, n), np.uint16), positions=rng.integers(0, 200000, m).astype(np.int32), speeds=(1e4 ** (-np.arange(32) / 32)).astype(np.float32)); grid = (n // 128, blocks(m, 128)); maps = [by_value(b, 'x', 128), by_value(b, 'w', 128)]
    return b, Call('rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, true, false, true, true, true>', grid, 256, [*maps, 'x_scales', 'w_scales', 'y', m, n, k, w_row, 0, k, k, 0, n, 0, 0, None, None, False, 'positions' if turn else None, 'speeds' if turn else None], 50048), \
        Call('mapped_queries', grid, 256, [*maps, Slice('x_scales'), Slice('w_scales'), Slice('y', m * n // 8), m, n, k, w_row, *([Slice('positions'), Slice('speeds')] if turn else NOTHING * 2)], 50048)


@test('mapped_codes', cases=[dict(m=140, n=256, k=256), dict(m=60, n=512, k=128, groups=2), dict(m=20, n=256, k=192)], flips=12)
def _(rng, m, n, k, groups=1):
    b = mapped(rng, m, n, k, width=groups * k, w_rows=32 + groups * n, w_width=k) | dict(codes=junk(rng, (m, groups * n + 32), np.uint8), scales=junk(rng, (m, groups * n // 32 + 1), np.uint8)); grid = (n // 256, blocks(m, 128), groups); maps = [by_value(b, 'x', 128, 128), by_value(b, 'w', 256, 128)]
    return b, Call('rt_tma_256t_dense_kernel<128, 256, 128, 2, 1, true, true, false, false, false>', grid, 256, [*maps, 'x_scales', 'w_scales', None, m, n, k, 32, 0, k, groups * k, k, groups * n + 32, n, n, 'codes', 'scales', False, None, None], 99456), \
        Call('mapped_codes', folded(grid), 256, [*maps, Slice('x_scales'), Slice('w_scales'), Slice('codes', b['codes'].size // 4), Slice('scales', b['scales'].size), m, n, k, 32, groups * k, k, groups * n + 32, n, n, grid[1]], 99456)


@test('mapped_floats', cases=[dict(m=200, n=256, k=128, keep=True), dict(m=40, n=128, k=192)], flips=12)
def _(rng, m, n, k, keep=False):
    b = mapped(rng, m, n, k, width=k + 64, w_rows=64 + n, w_width=k + 128) | dict(y=junk(rng, (m, n + 4), np.float32)); grid = (n // 128, blocks(m, 128)); maps = [by_value(b, 'x', 128), by_value(b, 'w', 128)]
    return b, Call('rt_tma_256t_dense_kernel<128, 128, 64, 3, 2, false, false, false, false, false>', grid, 256, [*maps, 'x_scales', 'w_scales', 'y', m, n, k, 64, 128, k + 128, k + 64, 0, n + 4, 0, 0, None, None, keep, None, None], 50048), \
        Call('mapped_floats', grid, 256, [*maps, Slice('x_scales'), Slice('w_scales'), Slice('y', b['y'].size // 4), m, n, k, 64, 128, k + 128, k + 64, n + 4, keep], 50048)


for name, wide, step, cpp, size in (('mapped_two', 128, 64, '<128, 64, 3, 2>', 50048), ('mapped_two_wide', 256, 128, '<256, 128, 2, 1>', 99456)):
    @test(name, cases=[dict(m=150, n_a=2 * wide, n_kv=wide, k=3 * 64), dict(m=20, n_a=wide, n_kv=wide, k=256)], flips=12)
    def _(rng, m, n_a, n_kv, k, name=name, wide=wide, step=step, cpp=cpp, size=size):
        b = mapped(rng, m, n_a, k); other = mapped(rng, 1, n_kv, k); b |= dict(kv=other['w'], kv_scales=other['w_scales'], y=junk(rng, (m, n_a), np.uint16), y_kv=junk(rng, (m, n_kv), np.uint16)); grid = ((n_a + n_kv) // wide, blocks(m, 128))
        maps = [by_value(b, 'x', 128, step), by_value(b, 'w', wide, step), by_value(b, 'kv', wide, step)]
        return b, Call('rt_tma_256t_wq_a_wkv_kernel' + cpp, grid, 256, [*maps, 'x_scales', 'w_scales', 'kv_scales', 'y', 'y_kv', m, n_a, n_kv, k], size), \
            Call(name, grid, 256, [*maps, Slice('x_scales'), Slice('w_scales'), Slice('kv_scales'), Slice('y', m * n_a // 8), Slice('y_kv', m * n_kv // 8), m, n_a, n_kv, k], size)


for name, step, cpp, size, block in (('mapped_sum', 128, 'rt_tma_256t_wob_128x128_k128_s2_regckpt_kernel<4>', 66688, 256), ('mapped_sum_64', 64, 'rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<4>', 98944, 256), ('mapped_sum_kept', 128, 'rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<4>', 99968, 288)):
    @test(name, cases=[dict(m=150, n=256, k=3 * step), dict(m=20, n=128, k=step, apart=True)], flips=12, by_grid=('kept',))
    def _(rng, m, n, k, apart=False, name=name, step=step, cpp=cpp, size=size, block=block):
        b = mapped(rng, m, n, k, slices=4) | dict(y=junk(rng, (m, n), np.uint16)); stride, along = k // 32 + 2 * apart, 0; grid = (n // 128, blocks(m, 128)); maps = [by_value(b, 'x', 128, step), by_value(b, 'w', 128, step)]
        if apart: along = m * stride; b['x_scales'] = scales(rng, 4 * along)  # Each rank's scales are a block of rows.
        else: stride, along = 4 * k // 32, k // 32
        kept = []
        if block == 288: grid = grid[0] * grid[1] - (m > 128); b['kept'] = np.zeros((grid, 32768), np.float32); kept = ['kept']
        return b, Call(cpp, grid, block, [*maps, 'x_scales', 'w_scales', 'y', *kept, m, n, k, stride, along, 4 * k, n], size), \
            Call(name, grid, block, [*maps, Slice('x_scales'), Slice('w_scales'), Slice('y', m * n // 8), *[Slice(it, b[it].size // 2) for it in kept], m, n, k, stride, along, 4 * k, n], size)


# ---------------------------------------------------------------- window.rs
@test('keep_window', cases=[dict(rows=5), dict(rows=140)])
def _(rng, rows, layer=1, layers=3):
    b = dict(rows=quads(rng, (rows, 64)), slots=np.full(rows, 2, np.int32), positions=i32(*range(1000, 1000 + rows)), ring=quads(rng, (3 * layers * 128, 64))); b['slots'][-3:] = 0
    return b, Call('rt_prefill_kv_win_ring_commit_contig_kernel', (1, 128), 64, ['rows', 'slots', 'positions', 'ring', rows, layer, layers]), \
        Call('keep_window', 128, 64, [Slice('rows'), Slice('slots'), Slice('positions'), *quarters(b, 'ring'), rows, layer, layers])


@test('turn_heads', cases=[dict(rows=13, heads=3, dim=512), dict(rows=8, heads=5, dim=128)])
def _(rng, rows, heads, dim):
    b = dict(x=bf16(rng, (rows, heads, dim)), positions=rng.integers(0, 1 << 20, rows, np.int32), speeds=speeds()); b['positions'][0] = 0; n = blocks(rows, 8)
    return b, Call('rt_prefill_rope_tail64_bf16_kernel', n, (32, 8), ['x', 'positions', 'speeds', rows, heads, dim, 0]), Call('turn_heads', n, (32, 8), [rows_of('x', b, 4), Slice('positions'), Slice('speeds'), rows, heads, dim])


@test('norm_and_pack_row', cases=[dict(wide=0), dict(wide=1)])
def _(rng, wide, rows=5):
    b = dict(x=bf16(rng, (rows, 512)), **norms(rng, 512, wide), positions=rng.integers(0, 1 << 20, rows, np.int32), speeds=speeds(), codes=fp8(rng, (rows, 1280)), scales=scales(rng, (rows, 40)), packed=quads(rng, (rows, 116)))
    b['x'][1] = 0; b['x'][2, :64] = bf16(rng, 64, -40, -30); b['x'][3, 40] = 0x7F80; b['positions'][0] = 0
    return b, Call('rt_p15k_kv_win_norm_rope_qkv_ag_pack_kernel', rows + 1, 256, ['x', 'weights', KIND[wide], 'positions', 'speeds', 'codes', 'scales', 'packed', rows, 1e-6]), \
        Call('norm_and_pack_row', rows + 1, 256, [*quarters(b, 'x'), *either(wide), Slice('positions'), Slice('speeds'), *quarters(b, 'codes'), rows_of('scales', b, 8), *quarters(b, 'packed'), rows, 1e-6])


def from_ranks(rng, share, rows):
    its = np.concatenate([fp8(rng, (4 * share, 1280)), scales(rng, (4 * share, 64)), fp8(rng, (4 * share, 512))], 1); its[0, 1328:1331] = 0, 255, 254
    return dict(packed=its, codes=junk(rng, (rows, 1280), np.uint8), scales=junk(rng, (rows, 40), np.uint8), window=junk(rng, (rows, 512), np.uint16))
def of_ranks(b): return [*quarters(b, 'packed', 'codes'), rows_of('scales', b, 8), rows_of('window', b, 8)]


@test('unpack_other_ranks', cases=[dict(rank=2, rows=19), dict(rank=0, rows=11)])
def _(rng, rank, rows, share=5):
    b = from_ranks(rng, share, rows)
    return b, Call('rt_p15k_sp_unpack_qkv_ag_mxfp8_kernel', rows, 128, [*b, rows, share, rank]), Call('unpack_other_ranks', rows, 128, [*of_ranks(b), rows, share, rank])


@test('unpack_all_ranks', cases=[dict(first=2, rows=19, skipped=0), dict(first=1, rows=14, skipped=6)])
def _(rng, first, rows, skipped, share=5):
    b = from_ranks(rng, share, rows)
    return b, Call('rt_p15k_c4_unpack_qkv_ag_mxfp8_kernel<4>', rows, 128, [*b, first, rows, skipped, share]), Call('unpack_all_ranks', rows, 128, [*of_ranks(b), first, rows, skipped, share])


@test('write_eight_entries', cases=[dict(ratio=2, wide=0, at=60), dict(ratio=1, wide=1, at=121, both=False), dict(ratio=2, wide=0, at=117, lost=True), dict(ratio=1, wide=0, at=70, close=True)], flips=12, pairs=ADDS_ZERO)
def _(rng, ratio, wide, at, both=True, lost=False, close=False, n=21, pages=9):
    b = dict(latent=bf16(rng, (n, 512), -4, 3), matrix=bf16(rng, (128, 512), -8, 0), **norms(rng, 128, wide), slots=np.full(n, 1, np.int32), positions=i32(*range(at, at + n)), pages=rng.permutation(2 * 4 * 5)[:].reshape(2, 4, 5).astype(np.int32) % pages, speeds=speeds(),
             entries_bf16=junk(rng, (pages, 64, 512), np.uint16), entries=junk(rng, (pages, 64, 288), np.uint8), keys_bf16=junk(rng, (pages, 64, 128), np.uint16), keys=junk(rng, (pages, 4352), np.uint8))
    b['latent'][1, 32:64] = 0; b['latent'][3, 5] = 0x8000; b['pages'][1, 2] = 7, 3, 5, 1, 0
    if lost: b['pages'][1, 2, 0] = -1
    if close: close_turns(rng, b['latent'], b['positions'], b['speeds'])
    some = lambda name: (name if both else None, Slice(name, b[name].size if both else 0)); e, k = some('entries_bf16'), some('keys_bf16'); blocks_ = blocks((n + (at & 1)) // 2 if ratio == 2 else n, 8)
    return b, Call('rt_prefill_csa2_write_compressed_pool_opt_kernel<ds41::runtime::PrefillIndexWriter>', blocks_, 128, ['latent', 'matrix', 'weights', KIND[wide], 'slots', 'positions', 'pages', 'speeds', e[0], 'entries', k[0], 'keys', n, 2, ratio, 5, 1e-6]), \
        Call('write_eight_entries', blocks_, 128, [*quarters(b, 'latent', 'matrix'), *either(wide), *[Slice(it) for it in ('slots', 'positions', 'pages', 'speeds')], e[1], Slice('entries', b['entries'].size), k[1], Slice('keys', b['keys'].size), n, 2, ratio, 5, 1e-6])


# ---------------------------------------------------------------- slices.rs
for name, cpp, size in (('sum_in_slab', 'rt_prefill_wob_canon4_128x128_persist_2cta_kernel<4>', 0), ('sum_in_shared', 'rt_prefill_wob_canon4_smem_128x128_kernel<4>', 98832)):
    @test(name, cases=[dict(m=150, n=256, k=320), dict(m=20, n=136, k=64, apart=True), dict(m=129, n=128, k=128, apart=True)], flips=12, by_grid=('slab',))
    def _(rng, m, n, k, apart=False, name=name, cpp=cpp, size=size):
        b = dict(x=fp8(rng, (m, 4 * k)), x_scales=scales(rng, (m, k // 8)), w=fp8(rng, (n, 4 * k)), w_scales=scales(rng, (blocks(n, 32), k // 8), 112, 121), y=junk(rng, (m, n + 8), np.uint16)); b['x'][3] = 0; tiles = blocks(m, 128) * blocks(n, 128); grid = (blocks(n, 128), blocks(m, 128)); slab = []
        if not size: grid = min(tiles, 3); b['slab'] = np.zeros((grid, 32768), np.float32); slab = ['slab']
        tail = [m, n, k, *((k, m * k, k // 32, m * k // 32) if apart else (4 * k, k, k // 8, k // 32)), 4 * k, n + 8]
        return b, Call(cpp, grid, 256, ['x', 'x_scales', 'w', 'w_scales', 'y', *slab, *tail], size), \
            Call(name, grid, 256, [*quarters(b, 'x'), rows_of('x_scales', b, 2), *quarters(b, 'w'), rows_of('w_scales', b, 2), *quarters(b, 'y'), *[rows_of(it, b, 8) for it in slab], *tail], size)


@test('send_middle', cases=[dict(m=150, k=192, groups=2, first=-1), dict(m=9, k=64, groups=1, first=3), dict(m=290, k=128, groups=1, first=2)], flips=12)
def _(rng, m, k, groups, first, n=256):
    share = blocks(m, 4) + 1 + 128 * (m == 9); room = 4 * share; w_row = 64; grid = (n // 128, blocks(room, 128), groups)
    b = dict(x=fp8(rng, (m, 2 * k)), x_scales=scales(rng, (m, k // 16)), w=fp8(rng, (w_row + groups * n, k)), w_scales=scales(rng, (w_row // 32 + groups * n // 32, k // 32), 112, 121), sent=junk(rng, (room, 2112), np.uint8)); b['x'][3] = 0; b['x'][5, 7] = 0x7F
    tail = [m, room, n, k, 2 * k, k if groups > 1 else 0, w_row, n, first, share]
    return b, Call('rt_p15k_wo_a_quant_sp_a2a_kernel', grid, 256, ['x', 'x_scales', 'w', 'w_scales', 'sent', *tail]), \
        Call('send_middle', folded(grid), 256, [*quarters(b, 'x'), rows_of('x_scales', b, 2), *quarters(b, 'w'), rows_of('w_scales', b, 2), *quarters(b, 'sent'), *tail, grid[1]])


for group in (16, 24):
    @test(f'sum_of_ranks <{group}>', cases=[dict(m=70, n=136), dict(m=64 * group + 9, n=128)][:1 + (group == 16)], flips=8)
    def _(rng, m, n, group=group):
        share = m + 3; sent = np.concatenate([fp8(rng, (4 * share, 2048)), scales(rng, (4 * share, 64))], 1); sent[2] = 0; grid = (blocks(n, 128), blocks(m, 64))
        b = dict(sent=sent, w=fp8(rng, (n, 8192)), w_scales=scales(rng, (blocks(n, 32), 256), 112, 121), y=junk(rng, (m, n), np.uint16))
        return b, Call(f'rt_p15k_wo_b_sp_a2a_64x128_k128_kernel<{group}>', grid, 256, [*b, m, share, n]), Call('sum_of_ranks', grid, 256, [*quarters(b, 'sent', 'w'), rows_of('w_scales', b, 4), *quarters(b, 'y'), m, share, n, group])


# ---------------------------------------------------------------- attention.rs
def attention(rng, positions, origin, picked, wide=False, wide_sinks=False, heads=64, sinks=64, share=None, turn=True, entries=400):
    """Rows of queries and the keys that they attend to: those of this pass, the ring of two slots with three layers, and compressed ones."""
    rows = len(positions); m = max(positions) - origin + 1; layers = 3; b = dict(q=bf16(rng, (rows, heads, 512), -6, 1), positions=i32(*positions), slots=rng.integers(0, 2, rows, np.int32), counts=i32(*picked))
    b |= dict(coded=np.concatenate([fp8(rng, (m, 512)), scales(rng, (m, 16), 115, 121)], 1), wide=bf16(rng, (m, 512), -6, 1), ring=bf16(rng, (2 * layers, 128, 512), -6, 1), entries=np.concatenate([junk(rng, (entries, 256), np.uint8), rng.integers(0x18, 0x3C, (entries, 32)).astype(np.uint8)], 1))
    b |= dict(found=np.where(rng.random((rows, 512)) < 0.1, -1, rng.integers(0, entries, (rows, 512))).astype(np.int32), sinks=bf16(rng, sinks, -3, 1) if not wide_sinks else floats(rng, sinks, -3, 1), speeds=(1e4 ** (-np.arange(32) / 32)).astype(np.float32))
    b |= dict(out=junk(rng, (rows, heads, 512), np.uint16), codes=junk(rng, (rows, heads, 512), np.uint8), scales=junk(rng, (rows, heads, 16), np.uint8))
    if wide_sinks: b['sinks'][3] = -np.inf
    if share:  # The table of the angles, for each row or for each 16 heads.
        angles = b['positions'][:, None] * b['speeds']; b['codes'][:, ::64 // share, :256] = np.stack([np.sin(angles), np.cos(angles)], -1).astype(np.float32).view(np.uint8).reshape(rows, 1, 256)
    return b


NEAR, FAR = dict(positions=(3, 40, 133, 139, 31), origin=0, picked=(0, 1, 37, 64, 33)), dict(positions=(1000, 1001, 1033, 1127, 1128), origin=1000, picked=(70, 0, 5, 32, 100))
for name, cpp, by, cases in (
        ('attend_rows', '<4, 1, false, false>', 4, [NEAR, dict(FAR, turn=False, wide=True), dict(positions=(-1, 7), origin=0, picked=(40, 0), wide_sinks=True)]),
        ('attend_rows', '<4, 1, true, false>', 4, [dict(FAR, out=True)]),
        # A block asks for the queries of the 48th after it.
        ('attend_rows_early', '<1, 1, false, true>', 1, [NEAR, dict(FAR, turn=False, wide=True), dict(positions=(-1, 7), origin=0, picked=(40, 0), wide_sinks=True), dict(positions=(0, 1) * 25, origin=0, picked=(0, 1) * 25)]),
        ('attend_rows_early', '<1, 1, true, true>', 1, [dict(FAR, out=True)]),
        ('attend_window', '<0, 1, false, true>', None, [NEAR, dict(FAR, turn=False, wide=True)]),
        ('attend_window', '<0, 1, true, true>', None, [dict(FAR, out=True, wide_sinks=True)])):
    @test(f'{name} {cpp}', cases=cases, flips=8, hints=by != 4)
    def _(rng, positions, origin, picked, turn=True, wide=False, wide_sinks=False, out=False, name=name, cpp=cpp, by=by):
        b = attention(rng, positions, origin, picked, wide, wide_sinks, share=4 if turn else None); rows = len(positions); alone = by is None; grid = min(rows, 3) if alone else blocks(rows, by)
        return b, Call(f'rt_prefill_csa2_flash_attn_cqsp64_halfregq_kernel{cpp[:-1]}, false>', grid, 256, ['q', 'coded', 'ring', *([None] * 2 if alone else ['entries', 'found']), 'counts', 'slots', 'positions', 'sinks', KIND[wide_sinks], turn, 'out' if out else None, 'codes', 'scales',
                                                                                             0.05, rows, 1, 3, *((-1, 0) if alone else (2, 4)), origin, 'wide' if wide else None], 100928), \
            Call(name, grid, 256, [*quarters(b, 'q'), rows_of('coded', b, 528), *([rows_of('wide', b, 16)] if wide else NOTHING), *quarters(b, 'ring'), *(NOTHING * 2 if alone else [rows_of('entries', b, 288), Slice('found')]), Slice('counts'), Slice('slots'), Slice('positions'),
                                   *(NOTHING if not wide_sinks else [Slice('sinks')]), *(NOTHING if wide_sinks else [Slice('sinks')]), turn, *([rows_of('out', b, 4)] if out else NOTHING), *quarters(b, 'codes', 'scales'), 0.05, 1, 3, origin], 100928)


def by_page(rng, b, slots=2, most=9):
    """Numbers of keys instead of their entries, and a page table that finds these."""
    pages = rng.integers(0, b['entries'].shape[0] // 64, (slots * 4, most)).astype(np.int32); pages[:, 4] = -1
    b |= dict(pages=pages, keys=np.where(rng.random(b['found'].shape) < 0.1, -1, rng.integers(0, most * 64, b['found'].shape)).astype(np.int32)); return most


def seen(rng, b, positions, origin):
    """Which row of this pass has each token of a row's window, or -1."""
    at = [[max(p - 127, 0) + i - origin for i in range(128)] for p in positions]; it = np.array(at, np.int32); it[it >= len(b['coded'])] = -1; it[it < 0] = -1; it[0, 1] = -1; b['before'] = it


ALL = dict(NEAR, coded=True), dict(FAR, turn=False), dict(positions=(-1, 7), origin=0, picked=(40, 0), wide_sinks=True, coded=True), dict(positions=(1010, 1100), origin=1000, picked=(3, 60), told=True, coded=True)
for each, out, phys, cases in ((1, False, True, ALL), (1, False, False, ALL), (2, True, True, [dict(NEAR, coded=True, none=True)]), (4, True, False, [dict(FAR, coded=True, only_wide=True)]), (4, False, True, [dict(FAR, coded=True)]), (2, False, False, [NEAR])) \
        + tuple((each, out, phys, [dict(FAR if phys else NEAR, coded=True)]) for each, out, phys in ((1, True, False), (1, True, True), (2, False, True), (2, True, False), (4, False, False), (4, True, True))):
    cpp = f'<{each}, {str(out).lower()}, {str(phys).lower()}>'
    @test(f'attend_full {cpp}', cases=cases, flips=8 if len(cases) > 1 else 4)
    def _(rng, positions, origin, picked, turn=True, coded=False, wide_sinks=False, told=False, none=False, only_wide=False, each=each, out=out, phys=phys, cpp=cpp):
        b = attention(rng, positions, origin, picked, not coded, wide_sinks, share=1 if turn and not only_wide else None); turn = turn and not only_wide; rows = len(positions); grid = blocks(rows, each); most = by_page(rng, b); keys = 'found' if phys else 'keys'
        if told: seen(rng, b, positions, origin)
        has = lambda yes, *its: list(its) if yes else NOTHING * len(its)
        return b, Call(f'rt_prefill_csa2_flash_attn_cqsp64_kernel{cpp[:-1]}, false>', grid, 256, ['q', 'coded' if coded else None, None if coded else 'wide', 'ring', 'before' if told else None, None if none else 'entries', 'pages', None if phys else 'keys', 'counts', 'slots', 'positions', 'sinks', KIND[wide_sinks],
                                                                                    turn, 'out' if out else None, *([None] * 2 if only_wide else ['codes', 'scales']), 0.05, rows, 1, 3, 2, 4, most, origin, 'found' if phys else None], 101184), \
            Call('attend_full' if phys else 'attend_full_by_page', grid, 256, [*quarters(b, 'q'), *has(coded, rows_of('coded', b, 528)), *has(not coded, rows_of('wide', b, 16)), *quarters(b, 'ring'), *has(told, Slice('before') if told else None), rows_of('entries', b, 288), Slice('pages'),
                                                                              *has(not none, Slice(keys)), Slice('counts'), Slice('slots'), Slice('positions'), *has(wide_sinks, Slice('sinks')), *has(not wide_sinks, Slice('sinks')), turn, *has(out, rows_of('out', b, 4)),
                                                                              *has(not only_wide, *quarters(b, 'codes', 'scales')), 0.05, 1, 3, 2, most, origin, each], 101184)


@test('attend_sixteen', cases=[dict(NEAR, phys=True, out=True), dict(FAR, phys=False), dict(positions=(1010, 1100), origin=1000, picked=(3, 60), told=True, phys=False, turn=False), dict(positions=(-1, 7), origin=0, picked=(40, 0), wide_sinks=True, only_wide=True, out=True, phys=True),
                               dict(NEAR, none=True, phys=False)], flips=8, pairs='in the Rust a choice lies between the score and the sum, and ptxas fuses the two in neither')
def _(rng, positions, origin, picked, phys, turn=True, wide_sinks=False, told=False, none=False, out=False, only_wide=False, heads=32):
    b = attention(rng, positions, origin, picked, True, wide_sinks, heads=heads); rows = len(positions); most = by_page(rng, b); has = lambda yes, *its: list(its) if yes else NOTHING * len(its)
    if told: seen(rng, b, positions, origin)
    return b, Call('rt_p15k_csa2_flash_attn_opt_kernel<16, false>', (blocks(heads, 16), rows), 128, ['q', 'wide', 'ring', 'before' if told else None, None if none else 'entries', 'pages', 'keys', 'counts', 'slots', 'positions', 'sinks', KIND[wide_sinks], 'speeds' if turn else None, 'out' if out else None,
                                                                                        *([None] * 2 if only_wide else ['codes', 'scales']), 0.05, rows, heads, 32, 1, 3, 2, 4, most, origin, 'found' if phys else None], 50176), \
        Call('attend_sixteen', (blocks(heads, 16), rows), 128, [*quarters(b, 'q', 'wide', 'ring'), *has(told, Slice('before') if told else None), rows_of('entries', b, 288), Slice('pages'), *has(not none and not phys, Slice('keys')), *has(phys, Slice('found')), Slice('counts'), Slice('slots'), Slice('positions'),
                                                               *has(wide_sinks, Slice('sinks')), *has(not wide_sinks, Slice('sinks')), *has(turn, Slice('speeds')), *has(out, rows_of('out', b, 4)), *has(not only_wide, *quarters(b, 'codes', 'scales')), 0.05, heads, 32, 1, 3, 2, most, origin], 50176)


# ---------------------------------------------------------------- halves.rs
def in_three(by):
    """The f32 weights as three bf16 terms, as `split_weights` orders them."""
    def near(x): bits = x.view(np.uint32).astype(np.uint64); return ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16)
    terms = []; rest = by.copy()
    for _ in range(3): terms.append(near(rest)); rest = rest - (terms[-1].astype(np.uint32) << 16).view(np.float32)
    it = np.stack(terms).reshape(3, 24, 4, 80, 64).transpose(3, 2, 0, 1, 4).reshape(80, 4, 3, 24, 8, 8); turned = np.arange(8) ^ np.arange(24)[:, None] % 8
    return np.ascontiguousarray(it[:, :, :, np.arange(24)[:, None], turned].reshape(80, 4, 3, 24, 64))


@test('split_weights', flips=12)
def _(rng):
    b = dict(weights=rng.normal(0, 0.01, (24, 4 * HIDDEN)).astype(np.float32), split=junk(rng, (80, 4, 3, 24, 64), np.uint16))
    return b, Call('rt_mhc_presplit_hc_fn_f32_p21b_kernel', 80, 256, ['weights', 'split', HIDDEN]), Call('split_weights', 80, 256, [rows_of('weights', b, 16), rows_of('split', b, 8)])


def half(rng, m, spread, wide, blocks, stride):
    """What the kernels between the halves of a layer read and write. With `spread` some values are too small or large for exact squares in f32."""
    def values(*shape):
        it = bf16(rng, shape, -5, 2)
        if spread: far = rng.random(shape) < 0.02; it[far] = bf16(rng, int(far.sum()), -100, 50, 0)
        return it
    def by(n): return rng.normal(0.25, 0.4, (m, n)).astype(np.float32)
    factors, offsets = rng.uniform(0.2, 2, 3).astype(np.float32), rng.normal(0, 1, 24).astype(np.float32)
    if not wide: factors, offsets = ((it.view(np.uint32) >> 16 << 16).view(np.float32) for it in (factors, offsets))
    b = dict(streams=values(m, 4 * HIDDEN), sub=values(m, HIDDEN), after=by(4), matrix=by(16), second=values(m, HIDDEN), second_after=by(4), second_matrix=by(16), premix=by(4), split=in_three(rng.normal(0, 0.01, (24, 4 * HIDDEN)).astype(np.float32)),
             factors=factors, offsets=offsets, norm=bf16(rng, HIDDEN, -2, 1), new=junk(rng, (m, 4 * HIDDEN), np.uint16), before=junk(rng, (m, 4), np.float32), next_after=junk(rng, (m, 4), np.float32), next_matrix=junk(rng, (m, 16), np.float32),
             scratch=junk(rng, (16 * blocks, HIDDEN), np.uint16), x=junk(rng, (m, HIDDEN), np.uint16), codes=junk(rng, (m, HIDDEN), np.uint8), scales=junk(rng, (m, 160), np.uint8), packed=junk(rng, (m, stride), np.uint8), inverse=junk(rng, m, np.float32))
    if not wide: b |= {f'{k}_bf16': (b[k].view(np.uint32) >> 16).astype(np.uint16) for k in ('factors', 'offsets')}
    return b


def halves(name, mode, later, cases):
    for piped in (True, False):
        cpp = f'<{mode}, {str(later).lower()}, {str(piped).lower()}>'
        @test(f'{name} {cpp}', cases=cases if piped else cases[1:2], seeds=1, flips=12, by_grid=('scratch', 'x'))
        def _(rng, m, grid=None, spread=False, wide=True, scratch=True, keep=mode == 0, out=(), band=0, band_rows=0, cpp=cpp):
            grid = grid or blocks(m, 16); stride = 5376 if 'packed' in out else 5328; b = half(rng, m, spread, wide, grid, stride); of = '' if wide else '_bf16'
            if band_rows: b['second'] = bf16(rng, (band_rows, HIDDEN), -5, 2)
            some = lambda k: k if k in out else None; maybe = lambda k, size=16: [rows_of(k, b, size)] if k in out else NOTHING; mine = lambda k: maybe(k, 4)
            apart = 'next_after' in out; ends = ['before', 'next_after' if apart or mode == 2 else 'after', 'next_matrix' if apart or mode == 2 else 'matrix']; room = [*quarters(b, 'scratch')] if scratch else NOTHING
            args = ['streams', *(['sub', 'after', 'matrix'] if mode < 2 else [None] * 3), *(['second', 'second_after', 'second_matrix'] if mode == 1 else [None] * 3), 'premix', 'split', 'factors' + of, KIND[wide], 'offsets' + of, KIND[wide],
                    'norm', some('new'), *ends, 'scratch' if scratch else None, 'x', some('codes'), some('scales'), some('packed'), m, HIDDEN, 1e-6, int(keep), mode == 0, band, band_rows, stride, 'inverse']
            shared = [Slice('premix'), *quarters(b, 'split'), Slice('factors'), Slice('offsets'), *quarters(b, 'norm')]; outs = [*room, *quarters(b, 'x'), *maybe('codes'), *maybe('scales'), *maybe('packed'), stride // 16]
            old = [Slice('after', 4 * m), Slice('matrix', 16 * m)]; new = [Slice('before', 4 * m), *([Slice('next_after', 4 * m), Slice('next_matrix', 16 * m)] if apart or mode == 2 else NOTHING * 2)]
            port = {2: lambda: [*quarters(b, 'streams'), *shared, *new, *outs, m, 1e-6, int(keep)],
                    0: lambda: [*quarters(b, 'streams', 'sub'), *old, *shared, *maybe('new'), *new, *outs, Slice('inverse', m), m, 1e-6],
                    1: lambda: [*quarters(b, 'streams', 'sub'), *old, *quarters(b, 'second'), Slice('second_after'), Slice('second_matrix'), (band or HIDDEN) // 8, band_rows or m, *shared, *new, *outs, m, 1e-6, int(keep)]}[mode]()
            return b, Call('rt_mhc_p21b_128t_kernel' + cpp, grid, 128, args), Call(name, grid, 128, port)


CODED = ('codes', 'scales')
halves('start_layer', 2, False, [dict(m=19, out=CODED, keep=True), dict(m=37, grid=2, out=CODED, spread=True, scratch=False), dict(m=21, out=CODED, wide=False)])
halves('between_halves', 0, False, [dict(m=19, out=('new', 'packed', *CODED)), dict(m=37, grid=2, out=('packed', 'next_after'), spread=True), dict(m=21, out=CODED, wide=False, scratch=False)])
halves('between_halves_and_norm_later', 0, True, [dict(m=19, out=('packed', 'next_after')), dict(m=37, grid=2, out=('new',), spread=True)])
halves('end_layer', 1, False, [dict(m=19, out=CODED, keep=True, band=2560), dict(m=37, grid=2, out=(*CODED, 'next_after'), spread=True, scratch=False, band=1280, band_rows=40), dict(m=21, out=CODED, wide=False)])


# ---------------------------------------------------------------- router.rs
@test('pick_and_pack_experts', cases=[dict(m=11, wide=True, bad=(1, 6)), dict(m=8, wide=False), dict(m=5, wide=False, bad=(3,), found=2, told=True)])
def _(rng, m, wide, bad=(), found=0, told=False):
    """Some experts tie, and the rows `bad` have too few scores that are numbers, or none. Only one bad row may be `told`, as all tell it at one place."""
    s = np.abs(floats(rng, (m, 384), -4, 1)); s[:, 100:110] = s[:, 200:210]; bias = floats(rng, 384, -6, -1); bias[200:210] = bias[100:110]
    if not told: s[2 % m, 7] = np.inf; s[3 % m, 9] = -np.inf; s[4 % m, :300] = -bias[:300]
    for k, row in enumerate(bad): s[row, found + 3 * k:] = np.nan
    b = dict(scores=s, bias=bias if wide else (bias.view(np.uint32) >> 16).astype(np.uint16), ids=junk(rng, (m, 6), np.uint32), weights=junk(rng, (m, 6), np.float32), packed=junk(rng, (m, 5376), np.uint8), sink=junk(rng, 3 * 64 + 3, np.uint32))
    return b, Call('rt_prefill_p39e_router_packed_kernel', blocks(m, 4), 128, ['scores', 'bias', KIND[wide], 'ids', 'weights', m, 'packed'], sets=dict(g_fault_sink='sink') if told else {}), \
        Call('pick_and_pack_experts', blocks(m, 4), 128, [Slice('scores'), *([Slice('bias'), *NOTHING] if wide else [*NOTHING, Slice('bias')]), Slice('ids', 6 * m), Slice('weights', 6 * m), m, rows_of('packed', b, 4), Slice('sink', int(told), 4 * (3 * 64 + 2))])  # FaultSink::router_row


# ---------------------------------------------------------------- lost.rs
CDFP = 'ds41::cdfp16::cuda::'


def parts_of_sum(rng, n, far=0.01):
    """The ranks' floats of a sum. Most are close to each other. Some are smaller or zero, and a few tiny, infinite or no numbers."""
    it = rng.normal(0, 1, (4, n)).astype(np.float32); kind = rng.random((4, n)); at = 0
    for share_, make in (0.03, lambda x: x * 2.0 ** -9), (0.02, lambda x: x * 0), (far, lambda x: x * 2.0 ** -30), (far / 4, lambda x: x * 2.0 ** -130), (far / 8, lambda x: x * np.inf), (far / 8, lambda x: x * np.nan):
        here = (kind >= at) & (kind < at + share_); it[here] = make(it[here]); at += share_
    return it


def coded(floats):
    """The codes of each rank's floats, and the largest exponent of each 32. The last group may be shorter."""
    n = floats.shape[-1]; bits = np.zeros((4, -(-n // 32) * 32), np.int64); bits[:, :n] = floats.view(np.uint32); e, m = bits >> 23 & 255, bits & 0x7FFFFF
    most = np.where(e == 255, 0, e).reshape(4, -1, 32).max(2); of = np.repeat(most, 32, 1); below = of - e
    its = np.select([bits & 0x7FFFFFFF == 0, e == 255, e == 0, below <= 6, below <= 13], [0x7E00, 0x7FFF, np.where(of >= 14, 0x7E01, 0x7FFF), below << 12 | m >> 11, 0x7000 | below - 7 << 9 | m >> 14], 0x7E01)
    return (bits >> 31 << 15 | its).astype(np.uint16)[:, :n], most.astype(np.uint8)


def pack_low(low):
    """11 bits of each number, 32 numbers to 11 words."""
    out = []
    for i in range(0, len(low), 32): its = sum((int(x) & 0x7FF) << 11 * j for j, x in enumerate(low[i:i + 32])); out += [its >> 32 * w & 0xFFFFFFFF for w in range(11)]
    return np.array(out, np.uint32)


def each_rank(name, n, size): return [Slice(name, n, r * n * size) for r in range(4)]


@test('clear_count', 'engine')
def _(rng): return dict(count=u32(rng, 1)), Call(CDFP + 'cdfp16_zero_u32_kernel', 1, 1, ['count']), Call('clear_count', 1, 1, [Slice('count', 1)])


@test('place_blocks', 'engine', cases=[dict(n=192), dict(n=70), dict(n=1)])
def _(rng, n):
    b = dict(counts=rng.integers(0, 9000, n).astype(np.uint32), places=u32(rng, n), total=u32(rng, 1))
    return b, Call(CDFP + 'cdfp16_scan_cta_counts_kernel', 1, 256, ['counts', n, 'places', 'total']), Call('place_blocks', 1, 256, [Slice('counts'), Slice('places', n), Slice('total', 1)])


def bits_set(rng, words, share=0.05): return np.packbits(rng.random((words, 32)) < share, axis=1, bitorder='little').view(np.uint32).reshape(-1)
def set_in(bits): return np.flatnonzero(np.unpackbits(bits.view(np.uint8), bitorder='little')).astype(np.uint32)
def in_blocks(words, grid): each = -(-words // grid); return [slice(i * each, min((i + 1) * each, words)) for i in range(grid)]


@test('count_bits', 'engine', cases=[dict(words=1500), dict(words=300, grid=5), dict(words=3)])
def _(rng, words, grid=None):
    grid = grid or blocks(words); b = dict(words=bits_set(rng, words), counts=u32(rng, grid))
    return b, Call(CDFP + 'cdfp16_bitmap_count_kernel', grid, 256, ['words', words, 'counts']), Call('count_bits', grid, 256, [Slice('words'), Slice('counts', grid)])


@test('list_bits', 'engine', cases=[dict(words=1500), dict(words=1300, grid=2), dict(words=300, grid=5, share=0.9), dict(words=3)])
def _(rng, words, grid=None, share=0.05):
    grid = grid or blocks(words); bits = bits_set(rng, words, share); counts = [len(set_in(bits[it])) for it in in_blocks(words, grid)]
    b = dict(words=bits, places=(np.cumsum([5, *counts])[:-1]).astype(np.uint32), list=u32(rng, 8 + sum(counts)))
    return b, Call(CDFP + 'cdfp16_bitmap_compact_kernel', grid, 256, ['words', words, 'places', 'list']), Call('list_bits', grid, 256, [Slice('words'), Slice('places'), Slice('list', b['list'].size)])


def some_of(rng, n, count): return np.sort(rng.permutation(n)[:count]).astype(np.uint32)


@test('pack_lost_bits', 'engine', cases=[dict(count=32), dict(count=900), dict(count=45), dict(count=0)], seeds=1, flips=12)
def _(rng, count, n=4000):
    x = parts_of_sum(rng, n, 0.05); b = dict(floats=x[0], largest=coded(x)[1][0], list=some_of(rng, n, max(count, 1)), count=np.array([count], np.uint32), packed=u32(rng, blocks(count, 32) * 11 + 5), far=u32(rng, (count + 1, 2)), far_count=np.array([0], np.uint32))
    return b, Call(CDFP + 'cdfp16_pack_patch_kernel', 192, 256, list(b)), Call('pack_lost_bits', 192, 256, [Slice('floats'), Slice('largest'), Slice('list'), Slice('count', 1), Slice('packed', b['packed'].size), Slice('far', count + 1), Slice('far_count', 1)]), ('far',) if count > 32 else ()  # Warps add to the list in any order.


@test('sum_unsure', 'engine', cases=[dict(counts=(33, 0, 90)), dict(counts=(300,), room=310), dict(counts=(270,), room=20), dict(counts=(5, 270), room=20)], flips=12)
def _(rng, counts, room=60, n=3000):
    count = sum(counts); grid = len(counts); x = parts_of_sum(rng, n, 0.05); codes, most = coded(x); at = some_of(rng, n, count); places = np.cumsum([0, *counts])[:-1]; kept = u32(rng, (grid * room, 4)); width = count + 9
    for i, (its, first) in enumerate(zip(counts, places)):
        if its <= room: here = at[first:first + its]; c = codes[:, here].astype(np.uint32); e = most[:, here // 32].astype(np.uint32); kept[i * room:][:its] = np.stack([here, c[0] | c[1] << 16, c[2] | c[3] << 16, e[0] | e[1] << 8 | e[2] << 16 | e[3] << 24], 1)
    packed = np.stack([pack_low(it) for it in x.view(np.uint32)[:, at]]); k, w = most.shape[1], packed.shape[1]
    b = dict(kept=kept, counts=np.array(counts, np.uint32), places=places.astype(np.uint32), full=np.array([it > room for it in counts], np.uint32), codes=codes, largest=most, packed=packed, list=at, floats=junk(rng, (4, width), np.float32), far=u32(rng, width), far_at=u32(rng, width), far_count=np.array([0], np.uint32), out=u32(rng, n // 2).view(np.uint16))
    return b, Call(CDFP + 'cdfp16_apply_patch_stashed_4r_kernel', grid, 256, ['kept', room, 'counts', 'places', 'full', *(At(name, r * size) for r in range(4) for name, size in (('codes', 2 * n), ('largest', k), ('packed', 4 * w))), 'list', width, 'floats', 'far', 'far_at', 'far_count', 'out']), \
        Call('sum_unsure', grid, 256, [Slice('kept', grid * room), Slice('counts'), Slice('places'), Slice('full'), *flat(zip(each_rank('codes', n, 2), each_rank('largest', k, 1), each_rank('packed', w, 4))), Slice('list'), Slice('floats', 4 * width), Slice('far', width), Slice('far_at', width), Slice('far_count', 1), Slice('out', n), room]), ('far', 'far_at') if sum(it > 0 for it in counts) > 1 else ()  # Blocks add to these lists in any order.


@test('put_far', 'engine', cases=[dict(counts=(50, 0, 13000, 7)), dict(counts=(1, 2, 3, 4))], seeds=1, flips=12)
def _(rng, counts, n=14000):
    far = u32(rng, (4, n, 2)); far[:, :, 0] = np.stack([rng.permutation(n) for _ in range(4)]); b = dict(far=far, far_counts=np.array(counts, np.uint32), count=np.array([n - 40], np.uint32), floats=junk(rng, (4, n), np.float32))
    return b, Call(CDFP + 'cdfp16_scatter_esc32_4r_kernel', (48, 4), 256, [*flat((At('far', r * n * 8), At('far_counts', 4 * r)) for r in range(4)), 'count', n, 'floats']), \
        Call('put_far', (48, 4), 256, [*flat(zip(each_rank('far', n, 8), each_rank('far_counts', 1, 4))), Slice('count', 1), Slice('floats', 4 * n)])


@test('sum_far', 'engine', cases=[dict(count=700), dict(count=25000)], seeds=1, flips=12)
def _(rng, count):
    n = count + 50; b = dict(floats=parts_of_sum(rng, n), far=some_of(rng, n, count), far_at=some_of(rng, 2 * n, count), count=np.array([count], np.uint32), out=junk(rng, 2 * n, np.uint16))
    return b, Call(CDFP + 'cdfp16_finalize_any_esc_reduce4_kernel', 96, 256, ['floats', n, 'far', 'far_at', 'count', 'out']), Call('sum_far', 96, 256, [Slice('floats'), Slice('far'), Slice('far_at'), Slice('count', 1), Slice('out', 2 * n)])


# ---------------------------------------------------------------- coded.rs
def up(n, by=16): return -(-n // by) * by
def of_codes(n): return up(2 * n), up(2 * n) + up(-(-n // 32))
def put_in(r, at, data): it = np.ascontiguousarray(data).view(np.uint8).reshape(-1); r.slab[at:at + it.size] = it


ENCODED = [dict(rank=k, count=[1000, 2050, 3000, 32][k]) for k in range(4)] + [dict(count=701, at=2, quarter=1001), dict(count=5), dict(count=77, failed=1)]
for name, theirs in ('encode_quarters', 'ds41_cdfp16_encode_4q_ring_tx_kernel'), ('encode_last', 'ds41_cdfp16_encode_4q_ring_tx_tail_kernel'):
    @test(name, 'engine', cases=ENCODED, seeds=1, flips=12)
    def _(rng, count, at=64, quarter=3100, name=name, theirs=theirs, **how):
        codes, part = of_codes(count); groups = blocks(count, 32); r = Ring(rng, send=3 * part + 64, **how); apart = up(groups, 256); last = name == 'encode_last'; grid, block = (4, 32) if last else ((max(1, blocks(count // 32, 32)), 4), 256)
        b = r.buffers(floats=parts_of_sum(rng, quarter).reshape(-1), codes=junk(rng, up(count, 4), np.uint16), largest=junk(rng, groups, np.uint8), sent=junk(rng, 3 * apart, np.uint8)); sizes = [quarter, at, count, codes, part, apart]
        return r.sides(b, Call(CDFP + theirs, grid, block, ['control', 'floats', *sizes, 'codes', 'largest', 'sent', 'state']), Call(name, grid, block, [STATE, SLAB, Slice('floats'), Slice('codes', b['codes'].size // (1 if last else 4)), Slice('largest', groups), Slice('sent', 3 * apart), *sizes]))


def receive(r, codes, most, at):
    """The codes of the other ranks come, their largest exponents from byte `at` on."""
    for k in range(3): place = r.place(r.slot(r.seq), 'receive', k); put_in(r, place, codes[r.rank ^ k + 1]); put_in(r, place + at, most[r.rank ^ k + 1])


@test('sum_codes', 'engine', cases=[dict(count=3000), dict(count=1005, rank=0), dict(count=2100, rank=2, room=30), dict(count=1300, rank=3, off=2, far=0.1), dict(count=64, failed=1)], seeds=1, flips=12, by_grid=('kept', 'counts', 'full'))
def _(rng, count, room=0, off=0, far=0.01, **how):
    at, part = of_codes(count); groups = blocks(count, 32); grid = blocks(groups, 32); r = Ring(rng, receive=part + 64, **how); codes, most = coded(parts_of_sum(rng, count, far)); receive(r, codes, most, at); room = room or (blocks(groups, grid) * 32 + 3) // 4 + 64
    b = r.buffers(codes=codes[r.rank].copy(), largest=most[r.rank].copy(), out=junk(rng, count + 4, np.uint16), unsure=u32(rng, groups), kept=u32(rng, (grid * room, 4)), counts=u32(rng, grid), full=u32(rng, grid))
    return r.sides(b, Call(CDFP + 'ds41_cdfp16_certify_ring_rx_kernel', grid, 256, ['control', 'codes', 'largest', count, at, At('out', off), 'unsure', 'kept', room, 'counts', 'full', 'state']),
                   Call('sum_codes', grid, 256, [STATE, SLAB, Slice('codes'), Slice('largest'), Slice('out', count, off), Slice('unsure', groups), Slice('kept', grid * room), Slice('counts', grid), Slice('full', grid), count, at, room]))


@test('save_codes', 'engine', cases=[dict(full=(0, 1, 0)), dict(full=(0,) * 60 + (1,), count=5000, grid=3), dict(full=(0, 0)), dict(full=(1,), failed=1)], seeds=1, flips=12)
def _(rng, full, count=1000, grid=1, **how):
    _, part = of_codes(count); r = Ring(rng, receive=part + 64, **how); apart = up(part, 256); b = r.buffers(full=np.array(full, np.uint32), saved=u32(rng, (3 * apart // 16, 4)))
    return r.sides(b, Call(CDFP + 'ds41_cdfp16_backup_r1_if_overflow_kernel', grid, 256, ['control', 'full', len(full), part, apart, 'saved', 'state']), Call('save_codes', grid, 256, [STATE, SLAB, Slice('full'), Slice('saved', 3 * apart // 16), part, apart // 16]))


LOST = 'every block finds the same fault, and notes it for the next kernel. A block that sees the note early does nothing either'
def lost_part(count, far): words = blocks(count, 32) * 11; return words, up(4 * words, 8), 16 + up(4 * words, 8) + 8 * far


@test('send_lost_bits', 'engine', cases=[dict(rank=k, last=k + 2) for k in range(4)] + [dict(most=4000), dict(failed=1)], handover=LOST, seeds=1, flips=12)
def _(rng, counts=(700, 33, 0), far=(300, 9, 0, 650), most=12000, grid=2, **how):
    r = Ring(rng, send=3 * 12000, **how); w = lost_part(max(counts), 0)[0]; b = r.buffers(counts=np.array(counts, np.uint32), far_counts=np.array(far, np.uint32), packed=u32(rng, (4, w)), far=u32(rng, (4, 650, 2)))
    return r.sides(b, Call(CDFP + 'ds41_cdfp16_stage_var_patch_tx_kernel', (grid, 3), 256, ['control', most, 'counts', 'far_counts', Struct('8Q', *(At('packed', 4 * w * k) for k in range(4)), *(At('far', 8 * 650 * k) for k in range(4))), 'state']),
                   Call('send_lost_bits', (grid, 3), 256, [CONTROL, STATE, SLAB, Slice('counts'), Slice('far_counts'), *each_rank('packed', w, 4), *each_rank('far', 650, 8), most]), ('slab',) if most == 4000 else ())  # Whether a block does its part depends on whether it sees the fault.


@test('take_lost_bits', 'engine', cases=[dict(rank=k, last=k + 2) for k in range(4)] + [dict(wrong=0), dict(wrong=1), dict(wrong=2), dict(wrong=3), dict(failed=1)], handover=LOST, seeds=1, flips=12)
def _(rng, count=700, far=(300, 0, 650), most=12000, grid=2, wrong=None, **how):
    r = Ring(rng, receive=12000, **how); w = lost_part(count, 0)[0]; b = r.buffers(count=np.array([count], np.uint32), far_counts=u32(rng, 4), packed=u32(rng, (4, w + 3)), far=u32(rng, (4, 660, 2)))
    for k in range(3): head = np.array([0x56415231, lost_part(count, far[k])[2], count, far[k]], np.uint32); head[wrong if wrong is not None else 0] += wrong is not None and k == 1; put_in(r, r.place(r.slot(r.seq), 'receive', k), head)
    return r.sides(b, Call(CDFP + 'ds41_cdfp16_unpack_var_patch_rx_kernel', (grid, 3), 256, ['control', 1024, most, 'count', 'far_counts', Struct('8Q', *(At('packed', 4 * (w + 3) * k) for k in range(4)), *(At('far', 8 * 660 * k) for k in range(4))), 'state']),
                   Call('take_lost_bits', (grid, 3), 256, [CONTROL, STATE, SLAB, Slice('count'), Slice('far_counts', 4), *each_rank('packed', w + 3, 4), *each_rank('far', 660, 8), 1024, most]), ('far_counts', 'packed', 'far') if wrong is not None else ())  # Whether a block does its part depends on whether it sees the fault.


# ---------------------------------------------------------------- bands.rs
BANDS = 'ds41::prefill_p16l::cuda::'
HEADS = 'nobody but the first thread of a block writes a head or the numbers, and all write the same fault'


def head_of(band, elements, payload, map_bytes=0, lost=None, bands=9, rank=1, flags=0):
    """What begins a part. `lost` has the list's length and how many have 16 more bits."""
    map_at = 128 + payload if map_bytes else 0; at = 128 + payload + map_bytes; it = np.zeros(32, np.uint32); it[:8] = 0x56415231, at, flags | 2 * (map_bytes > 0), band, 0x5031364C, elements, payload, map_at; it[8] = map_bytes; it[13:15] = bands, rank
    if lost is not None: count, more = lost; dense = more * 4 > count > 0; bytes_ = lost_bytes(count, more); it[1] += bytes_; it[2] |= 4 | 8 * dense; it[9:13] = at, count, more, bytes_
    return it
def lost_bytes(count, more): return 0 if not count else up(2 * count) + (0 if not more else up(2 * count) if more * 4 > count else up(8 * more))
def payload_of(elements): return up(2 * elements, 128), up(2 * elements, 128) + up(elements // 32, 128)
def lost_of(floats, codes): bits = floats.view(np.uint32); more = codes & 0x7FFF >= 0x7E01; return np.where(more, 0x8000 | bits >> 16 & 0x7FFF, bits & 0x3FFF).astype(np.uint16), (bits & 0xFFFF).astype(np.uint16)
def numbers(rng, **of):
    it = u32(rng, (3, 16)); names = dict(count=0, more=1, next=2, dense=3, at=6, its_more=9, ok=12)
    for name, value in of.items(): it[:, names[name]] = value
    return it


@test('reserve_band', 'engine', cases=[dict(rank=k) for k in range(4)] + [dict(rank=k, floats=1, band=4) for k in (1, 3)] + [dict(clear=0, last=2, settled=False), dict(credit=False), dict(fault=2), dict(failed=1), dict(rank=3, own=False), dict(rest=False)], seeds=1, flips=12)
def _(rng, band=0, floats=0, clear=64, elements=512, own=True, rest=True, **how):
    codes, payload = payload_of(elements); payload = 4 * elements if floats else payload; part = 128 + 8 * elements; r = Ring(rng, send=3 * part, **how); b = r.buffers(own=junk(rng, elements, np.float32), rest=junk(rng, 3 * elements, np.uint16)); sizes = [elements, part, codes, payload, floats, elements - clear, clear]
    return r.sides(b, Call(BANDS + 'p16l_reserve_tx_slot_kernel', 1, 32, ['control', 'state', band, 9, *sizes, 'own' if own else None, 'rest' if rest else None, 40]), Call('reserve_band', 1, 32, [CONTROL, STATE, SLAB, Slice('own', elements if own else 0), Slice('rest', 3 * elements if rest else 0), band, 9, *sizes, 40]))


ROWS = [dict(), dict(rows=(0, 0, 0, 0)), dict(rank=0, rows=(1280, 256, 768, 5)), dict(rank=3, rows=(1280, 256, 256, 0)), dict(rank=2, rows=(1280, 256, 512, 2), two=False), dict(failed=1)]
def out_rows(b, rng, elements, rows, two):
    size = elements // 256 * 1280; b |= dict(out=junk(rng, size, np.uint16), out_b=junk(rng, size, np.uint16)); return ['out', 'out_b' if two else None], [Slice('out', size), Slice('out_b', size if two else 0)]


@test('sum_band', 'engine', cases=ROWS + [dict(map=False, far=0.2), dict(ok=0)], seeds=1, flips=12)
def _(rng, elements=2560, rows=(1280, 256, 512, 2), two=True, map=True, ok=1, band=4, far=0.01, **how):
    at, payload = payload_of(elements); part = 128 + 10 * elements; r = Ring(rng, send=3 * part, receive=part, **how); x = parts_of_sum(rng, elements, far); codes, most = coded(x); reserve(r, (band + 1) % 3, ok)
    for k in range(3): place = r.place(r.slot(r.seq), 'receive', k); put_in(r, place + 128, codes[r.rank ^ k + 1]); put_in(r, place + 128 + at, most[r.rank ^ k + 1])
    b = r.buffers(own=x[r.rank].copy(), unsure=u32(rng, elements // 32), codes=junk(rng, 3 * elements, np.uint16), largest=junk(rng, 3 * elements // 32, np.uint8)); theirs, mine = out_rows(b, rng, elements, rows, two); sizes = [at, part, 128 + payload if map else 0, up(elements // 8, 128) // 4]
    return r.sides(b, Call(BANDS + 'p16l_certify_reduce_direct_kernel', 2, 256, ['state', 'own', *theirs, 'unsure', 'codes', 'largest', band, elements, *sizes, *rows]),
                   Call('sum_band', 2, 256, [STATE, SLAB, Slice('own'), *mine, Slice('unsure', elements // 32), Slice('codes', 3 * elements), Slice('largest', 3 * elements // 32), band, *sizes, i32(*rows).tobytes()]))


@test('sum_band_of_floats', 'engine', cases=ROWS, seeds=1, flips=12)
def _(rng, elements=2560, rows=(1280, 256, 512, 2), two=True, **how):
    r = Ring(rng, receive=128 + 4 * elements, **how); x = parts_of_sum(rng, elements)
    for k in range(3): put_in(r, r.place(r.slot(r.seq), 'receive', k) + 128, x[r.rank ^ k + 1])
    b = r.buffers(own=x[r.rank].copy()); theirs, mine = out_rows(b, rng, elements, rows, two)
    return r.sides(b, Call(BANDS + 'p16l_reduce_fp32_tail_direct_kernel', 2, 256, ['state', 'own', *theirs, elements, *rows]), Call('sum_band_of_floats', 2, 256, [STATE, SLAB, Slice('own', elements // 4), *mine, i32(*rows).tobytes()]))


def maps(rng, r, words, own, share, wrong=None):
    """A map of this rank or those that the others sent, and in which byte of their parts. `wrong` changes a word of a head."""
    its = [bits_set(rng, words, share) for _ in range(1 if own else 3)]; payload = 1024
    for k in range(0 if own else 3):
        head = head_of(6, words * 32, payload, up(4 * words, 128)); place = r.place(r.slot(r.seq), 'receive', k)
        if wrong is not None and k == 1: head[wrong[0]] = wrong[1]
        put_in(r, place, head); put_in(r, place + 128 + payload, its[k])
    return its


@test('count_map', 'engine', cases=[dict(own=True), dict(own=False), dict(own=False, words=8, grid=1)] + [dict(own=False, wrong=it) for it in ((0, 5), (2, 4), (3, 7), (4, 5), (7, 5000), (8, 1500))] + [dict(own=False, failed=1)], handover=HEADS, seeds=1, flips=12)
def _(rng, own, words=512, grid=3, wrong=None, **how):
    part = 1152 + up(4 * words, 128) + 64; r = Ring(rng, receive=part, **how); its = maps(rng, r, words, own, 0.1, wrong); b = r.buffers(own=its[0], counts=u32(rng, 768)); peers = len(its)
    return r.sides(b, Call(BANDS + 'p16l_bmap_count_kernel', (grid, peers), 256, ['state', 'own' if own else None, 6, part, words, 'counts']), Call('count_map', (grid, peers), 256, [STATE, SLAB, Slice('own', words if own else 0), Slice('counts', 768), 6, part, words]), ('counts',) if wrong else ())  # Whether a block does its part depends on whether it sees the fault.


@test('place_maps', 'engine', cases=[dict(n=8, peers=3), dict(n=200, peers=1)])
def _(rng, n, peers):
    b = dict(counts=rng.integers(0, 9000, 768).astype(np.uint32), places=u32(rng, 768), numbers=numbers(rng))
    return b, Call(BANDS + 'p16l_scan_counts_and_reset_scalars_kernel', (1, peers), 256, ['counts', n, 'places', 'numbers']), Call('place_maps', (1, peers), 256, [Slice('counts'), Slice('places', 768), Slice('numbers', 3), n])


@test('list_map', 'engine', cases=[dict(own=True), dict(own=False), dict(own=False, words=1536, grid=2, share=0.02), dict(own=False, words=8, grid=1, share=0.9), dict(own=False, failed=1)], seeds=1, flips=12)
def _(rng, own, words=512, grid=3, share=0.1, **how):
    r = Ring(rng, receive=1152 + up(4 * words, 128) + 64, **how); its = maps(rng, r, words, own, share); places = u32(rng, 768); peers = len(its)
    for k in range(peers): places[256 * k:][:grid] = np.cumsum([0, *(len(set_in(its[k][it])) for it in in_blocks(words, grid))])[:-1]
    b = r.buffers(own=its[0], places=places, list=u32(rng, peers * words * 32))
    return r.sides(b, Call(BANDS + 'p16l_bmap_compact_kernel', (grid, peers), 256, ['state', 'own' if own else None, words, 'places', 'list']), Call('list_map', (grid, peers), 256, [STATE, SLAB, Slice('own', words if own else 0), Slice('places'), Slice('list', b['list'].size), words]))


@test('write_heads', 'engine', cases=[dict(), dict(floats=1, map=0), dict(ok=0), dict(failed=1)], seeds=1, flips=12)
def _(rng, floats=0, map=1, ok=1, band=1, **how):
    r = Ring(rng, send=3 * 4096, **how); reserve(r, band % 3, ok); sizes = [512, 4096, 1152, 128]
    return r.sides(r.buffers(), Call(BANDS + 'p16l_write_next_hdr_nopatch_kernel', 1, 1, ['state', band, 9, *sizes, floats, map]), Call('write_heads', 1, 1, [STATE, SLAB, band, 9, *sizes, floats, map]))


SENT = [dict(), dict(rank=2, far=0.4), dict(rank=0, far=0, counts=(100, 1, 700)), dict(ok=0), dict(failed=1)]
def to_send(rng, elements, counts, far, band, ok, how):
    """The floats that the codes lost bits of, for three ranks, and which of them these want."""
    r = Ring(rng, send=3 * 16384, **how); reserve(r, band % 3, ok); x = parts_of_sum(rng, elements, far); codes, _ = coded(x); rest, extra = lost_of(x, codes); wanted = u32(rng, (3, elements)); more = []
    for k, count in enumerate(counts): wanted[k, :count] = some_of(rng, elements, count); more.append(int((rest[k][wanted[k, :count]] >> 15).sum()))
    extra = np.where(rest >> 15, extra, junk(rng, (4, elements), np.uint16)); return r, r.buffers(rest=rest[:3].copy(), extra=extra[:3].copy(), list=wanted), more


@test('send_rest', 'engine', cases=SENT, seeds=1, flips=12)
def _(rng, elements=1024, counts=(300, 0, 811), far=0.05, band=5, ok=1, grid=2, **how):
    r, b, _ = to_send(rng, elements, counts, far, band, ok, how); b['numbers'] = numbers(rng, count=counts, more=0, next=0)
    return r.sides(b, Call(BANDS + 'p16l_pack_r16_count_extra_kernel', (grid, 3), 256, ['state', band, elements, 16384, 2432, 'rest', 'list', 'numbers']), Call('send_rest', (grid, 3), 256, [STATE, SLAB, Slice('rest'), Slice('list'), Slice('numbers', 3), band, elements, 16384, 2432]))


@test('send_more', 'engine', cases=[dict(floats=1, map=0, counts=(30, 0, 17)), dict(counts=(31, 9, 2), rank=3), *SENT], seeds=1, flips=12)
def _(rng, elements=1024, counts=(300, 0, 811), far=0.05, band=5, ok=1, floats=0, map=1, grid=2, **how):
    # If few elements are far, warps add them to a list in any order. One warp adds them in the same order as in C++.
    listed = far == 0.05 and max(counts) > 32 and ok and not how.get('failed')
    r, b, more = to_send(rng, elements, counts, far, band, ok, how); b['numbers'] = numbers(rng, count=counts, more=more, next=0); sizes = [elements, 16384, 2176, 128]
    return r.sides(b, Call(BANDS + 'p16l_pack_extra_and_hdr_kernel', (grid, 3), 256, ['state', band, 9, *sizes, floats, map, 'rest', 'extra', 'list', 'numbers']), Call('send_more', (grid, 3), 256, [STATE, SLAB, Slice('rest'), Slice('extra'), Slice('list'), Slice('numbers', 3), band, 9, *sizes, floats, map]), ('slab',) if listed else ())


def with_lost(rng, elements, count, far, how, wrong=None):
    """The ring after the others sent the lost bits of `count` elements."""
    r = Ring(rng, receive=16384, **how); x = np.stack([parts_of_sum(rng, elements, it)[0] for it in (0.01, *far)])[[k ^ r.rank for k in range(4)]]
    codes, most = coded(x); at = some_of(rng, elements, max(count, 1))[:count]; rest, extra = lost_of(x, codes); mores = []
    for k in range(3):
        of = r.rank ^ k + 1; its, its_extra = rest[of][at], extra[of][at]; more = int((its >> 15).sum()); mores.append(more); place = r.place(r.slot(r.seq), 'receive', k); head = head_of(6, elements, 2176, 128, (count, more), rank=of)
        if wrong is not None and k == 1: head[wrong[0]] = wrong[1]
        put_in(r, place, head); put_in(r, place + 2432, its); behind = place + 2432 + up(2 * count)
        if more * 4 > count: put_in(r, behind, its_extra)
        else: which = rng.permutation(np.flatnonzero(its >> 15)); put_in(r, behind, np.stack([which, its_extra[which]], 1).astype(np.uint32))
    return r, x, codes, most, at, rest, extra, mores


@test('take_more', 'engine', cases=[dict(), dict(rank=0, count=700), dict(count=0), dict(rank=3, wrong='place')] + [dict(wrong=it) for it in ((0, 5), (2, 1), (3, 5), (4, 0), (10, 299), (11, 301), (12, 16), (9, 16000))] + [dict(failed=1)], handover=HEADS, seeds=1, flips=12)
def _(rng, count=300, far=(0.05, 0.4, 0.1), wrong=None, elements=1024, **how):
    r, *_ = with_lost(rng, elements, count, far, how, wrong if wrong != 'place' else None)
    if wrong == 'place': put_in(r, r.place(r.slot(r.seq), 'receive', 2) + 2432 + up(2 * count), np.array([count], np.uint32))
    b = r.buffers(numbers=numbers(rng, count=count, ok=1), **{f'extra{k}': junk(rng, elements, np.uint16) for k in range(3)}); names = [f'extra{k}' for k in range(3)]
    return r.sides(b, Call(BANDS + 'p16l_validate_and_scatter_sparse_extra_kernel', 3, 256, ['state', 6, 16384, *names, 'numbers']), Call('take_more', 3, 256, [STATE, SLAB, *(Slice(k, elements) for k in names), Slice('numbers', 3), 6, 16384]), ('numbers', *names) if wrong else ())  # Whether a block does its part depends on whether it sees the fault.


@test('sum_unsure_of_band', 'engine', cases=[*ROWS, dict(count=0), dict(ok=0), dict(count=700, far=(0.1, 0.1, 0.5))], seeds=1, flips=12)
def _(rng, count=300, far=(0.05, 0.4, 0.1), elements=1024, rows=(1280, 256, 512, 2), two=True, ok=1, **how):
    r, x, codes, most, at, rest, extra, mores = with_lost(rng, elements, count, far, how); others = [r.rank ^ k + 1 for k in range(3)]; it = numbers(rng, count=count, ok=ok); it[0, 3:12] = [*(more * 4 > count for more in mores), *[2432] * 3, *mores]
    b = r.buffers(own=x[r.rank].copy(), codes=codes[others], largest=most[others], list=np.append(at, np.uint32(0)), numbers=it, **{f'extra{k}': np.append(extra[of][at], np.uint16(7)) for k, of in enumerate(others)}); names = [f'extra{k}' for k in range(3)]; theirs, mine = out_rows(b, rng, elements, rows, two)
    return r.sides(b, Call(BANDS + 'p16l_apply_patch_reduce4_direct_kernel', 2, 256, ['state', 'own', 'codes', 'largest', 'list', *names, 'numbers', elements, *theirs, *rows]),
                   Call('sum_unsure_of_band', 2, 256, [STATE, SLAB, Slice('own'), Slice('codes'), Slice('largest'), Slice('list'), *map(Slice, names), Slice('numbers', 3), *mine, i32(*rows).tobytes()]))


@test('begin_heads', 'engine')
def _(rng): return dict(numbers=numbers(rng)), Call(BANDS + 'p16l_set_hdr_ok_kernel', 1, 1, ['numbers']), Call('begin_heads', 1, 1, [Slice('numbers', 3)])


if __name__ == '__main__': main('prefill')
