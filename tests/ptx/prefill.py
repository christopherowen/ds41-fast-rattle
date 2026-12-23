"""What moves a prefill between the ranks, kernels/prefill."""
from inputs import *
from ptx import At, Call, Slice, main, test


def share(offset, rows, rank): return sum((offset + i) % 4 == rank for i in range(rows))
def blocks(n, size=256): return -(-n // size)
def u32(rng, shape): return junk(rng, shape, np.uint32)
def quads(rng, shape): return raw(rng, (*np.atleast_1d(shape)[:-1], np.atleast_1d(shape)[-1] * 4), np.uint32)


# ---------------------------------------------------------------- cyclic.rs
DEALS = [dict(offset=o, rows=n, rank=r) for o, n, r in ((0, 1100, 0), (5, 1031, 2), (7, 9, 1), (2, 3, 1))]


@test('share_meta', cases=DEALS)
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank); grid = max(blocks(n), 1)
    b = dict(slots=u32(rng, rows), positions=u32(rng, rows), my_slots=u32(rng, max(n, 1)), my_positions=u32(rng, max(n, 1)))
    return b, Call('rt_cyclic4_extract_meta_kernel', grid, 256, ['slots', 'positions', 'my_slots', 'my_positions', offset, rank, n]), \
        Call('share_meta', grid, 256, [Slice('slots'), Slice('positions'), Slice('my_slots', n), Slice('my_positions', n), offset, rank])


@test('share_candidates', cases=[dict(offset=0, rows=14, rank=0), dict(offset=5, rows=9, rank=3), dict(offset=6, rows=9, rank=1)])
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank)
    b = dict(blocks=u32(rng, (rows, 2048)), counts=u32(rng, rows), my_blocks=u32(rng, (n, 2048)), my_counts=u32(rng, n))
    return b, Call('rt_cyclic4_gather_cand_kernel', (8, n), 256, ['blocks', 'counts', 'my_blocks', 'my_counts', offset, rank, n, 2048]), \
        Call('share_candidates', (8, n), 256, [Slice(k) for k in ('blocks', 'counts', 'my_blocks', 'my_counts')] + [offset, rank])


@test('deal_streams', cases=[dict(offset=5, rows=11), dict(offset=8, rows=2)], flips=12)
def _(rng, offset, rows):
    firsts = [(offset + 3 - r) // 4 for r in range(4)]; counts = [share(offset, rows, r) for r in range(4)]; cap = max(counts) + 1
    b = dict(streams=quads(rng, (rows, 2560)), mix=quads(rng, (rows, 1)), packed=quads(rng, (4 * cap, 2561)))
    return b, Call('rt_cyclic4_pack_block_to_c4_h4_kernel', (7, 4), 256, ['streams', 'mix', 'packed', i32(*firsts, *counts).tobytes(), offset, cap]), \
        Call('deal_streams', 4 * cap, 256, [Slice('streams'), Slice('mix'), Slice('packed'), i32(*firsts).tobytes(), i32(*counts).tobytes(), offset, cap])



@test('gather_streams', cases=[dict(first=7, counts=(2, 0, 3, 1)), dict(first=0, counts=(0, 1, 0, 0))], flips=12)
def _(rng, first, counts):
    n = sum(counts); cap = max(counts) + 1; order = [2, 0, 3, 1]; firsts = [first + sum(counts[q] for q in order[:order.index(r)]) for r in range(4)]
    b = dict(packed=quads(rng, (4 * cap, 2561)), streams=quads(rng, (n + 1, 2560)), mix=quads(rng, (n + 1, 1)))
    return b, Call('rt_cyclic4_unpack_block_to_c4_h4_kernel', (5, 4), 256, ['packed', 'streams', 'mix', i32(*firsts, *counts).tobytes(), first, cap]), \
        Call('gather_streams', n + 1, 256, [Slice('packed'), Slice('streams'), Slice('mix'), i32(*firsts).tobytes(), i32(*counts).tobytes(), first, cap])


@test('share_streams', cases=[dict(offset=0, rows=9, rank=0), dict(offset=5, rows=9, rank=3), dict(offset=6, rows=9, rank=1)], flips=12)
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank)
    b = dict(streams=quads(rng, (rows, 2560)), mix=quads(rng, (rows, 1)), my_streams=quads(rng, (n, 2560)), my_mix=quads(rng, (n, 1)))
    return b, Call('rt_cyclic4_gather_local_h4_pm_kernel', 11, 256, ['streams', 'mix', 'my_streams', 'my_mix', offset, rank, n]), \
        Call('share_streams', n, 256, [Slice('streams'), Slice('mix'), Slice('my_streams'), Slice('my_mix'), offset, rank])


@test('pack_streams', flips=12)
def _(rng, n=3):
    return dict(streams=quads(rng, (n, 2560)), mix=quads(rng, (n, 1)), packed=quads(rng, (n, 2561))), Call('rt_cyclic4_pack_h4_pm_kernel', 9, 256, ['streams', 'mix', 'packed', n]), Call('pack_streams', n, 256, [Slice('streams'), Slice('mix'), Slice('packed')])


@test('unpack_streams', cases=[dict(offset=0, rows=6), dict(offset=5, rows=9), dict(offset=6, rows=3)], flips=12)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1
    return dict(packed=quads(rng, (4 * stride, 2561)), streams=quads(rng, (rows, 2560)), mix=quads(rng, (rows, 1))), Call('rt_cyclic4_unpack_h4_pm_kernel', 9, 256, ['packed', 'streams', 'mix', offset, rows, stride]), \
        Call('unpack_streams', rows, 256, [Slice('packed'), Slice('streams'), Slice('mix'), offset, stride])


SPANS = [dict(offset=0, rows=26), dict(offset=5, rows=29), dict(offset=6, rows=3)]


@test('deal_middle', cases=SPANS)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(codes=quads(rng, (rows, 128)), scales=quads(rng, (rows, 4)), packed=quads(rng, (4 * stride, 132)))
    return b, Call('rt_cyclic4_wo_a2a_pack_kernel', 7, 256, ['codes', 'scales', 'packed', offset, rows, stride]), \
        Call('deal_middle', blocks(4 * stride * 132), 256, [Slice('codes'), Slice('scales'), Slice('packed'), offset, rows, stride])


@test('unpack_routed', cases=SPANS)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(packed=quads(rng, (4 * stride, 333)), codes=quads(rng, (rows, 320)), scales=quads(rng, (rows, 10)), experts=u32(rng, (rows, 6)), weights=u32(rng, (rows, 6)))
    return b, Call('rt_cyclic4_unpack_moe_ag_kernel', 7, 256, ['packed', 'codes', 'scales', 'experts', 'weights', offset, rows, stride]), \
        Call('unpack_routed', rows, 256, [Slice(k) for k in b] + [offset, rows, stride])


@test('deal_wide', cases=SPANS)
def _(rng, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(values=u32(rng, (rows, HIDDEN)), packed=u32(rng, (4 * stride, HIDDEN)))
    return b, Call('rt_cyclic4_pack_f32_rows_kernel', 7, 256, ['values', 'packed', offset, rows, stride, HIDDEN]), Call('deal_wide', 4 * stride, 256, [Slice('values'), Slice('packed'), offset, rows, stride])


@test('unpack_rows', cases=[dict(it, width=w) for it in SPANS for w in (640, 2560)], flips=12)
def _(rng, offset, rows, width):
    stride = blocks(rows, 4) + 1; b = dict(packed=quads(rng, (4 * stride, width)), values=quads(rng, (rows, width)))
    return b, Call('rt_cyclic4_unpack_bf16_rows_kernel', 7, 256, ['packed', 'values', offset, rows, stride, width * 8]), Call('unpack_rows', blocks(rows * width), 256, [Slice('packed'), Slice('values'), offset, stride, width])


@test('unpack_word_rows', cases=[dict(it, width=w) for it in SPANS for w in (1, 4, 512, 2048)], flips=12)
def _(rng, offset, rows, width):
    stride = blocks(rows, 4) + 1; b = dict(packed=u32(rng, (4 * stride, width)), values=u32(rng, (rows, width)))
    return b, Call('rt_cyclic4_unpack_i32_rows_kernel', 7, 256, ['packed', 'values', offset, rows, stride, width]), Call('unpack_word_rows', blocks(rows * width), 256, [Slice('packed'), Slice('values'), offset, stride, width])


@test('share_queries', cases=DEALS[1:])
def _(rng, offset, rows, rank):
    n = share(offset, rows, rank); b = dict(codes=quads(rng, (rows, 80)), scales=raw(rng, (rows, 5), np.uint64), my_codes=quads(rng, (n, 80)), my_scales=raw(rng, (n, 5), np.uint64))
    return b, Call('rt_cyclic4_gather_qr_kernel', 7, 256, ['codes', 'scales', 'my_codes', 'my_scales', offset, rank, n]), Call('share_queries', blocks(n, 2), 256, [Slice(k) for k in b] + [offset, rank, n])


@test('pack_best', cases=[dict(cpp='rt_cyclic4_pack_idx_topk_kernel'), dict(cpp='rt_p15q_idx_a2a_pack_topk_kernel')])
def _(rng, cpp, n=21):
    b = dict(best=quads(rng, (n, 128)), counts=u32(rng, n), packed=quads(rng, (n, 129))); return b, Call(cpp, 7, 256, ['best', 'counts', 'packed', n]), Call('pack_best', blocks(n * 129), 256, [Slice(k) for k in b])


@test('unpack_best', cases=[dict(it, cpp='rt_cyclic4_unpack_idx_topk_kernel') for it in SPANS] + [dict(offset=0, rows=27, cpp=k) for k in ('rt_p15q_idx_a2a_unpack_topk_kernel', 'rt_p15q_idx_ag_unperm_packed_topk_kernel')])
def _(rng, cpp, offset, rows):
    stride = blocks(rows, 4) + 1; b = dict(packed=quads(rng, (4 * stride, 129)), best=quads(rng, (rows, 128)), counts=u32(rng, rows))
    return b, Call(cpp, 7, 256, ['packed', 'best', 'counts'] + [offset] * ('cyclic4' in cpp) + [rows, stride]), Call('unpack_best', blocks(rows, 2), 256, [Slice(k) for k in b] + [offset, stride])


@test('deal_queries')
def _(rng, rows=22):
    stride = blocks(rows, 4) + 1; b = dict(queries=quads(rng, (rows, 136)), weights=quads(rng, (rows, 8)), packed=quads(rng, (4 * stride, 144)))
    return b, Call('rt_p15q_idx_a2a_pack_q_kernel', 7, 256, ['queries', 'weights', 'packed', rows, stride]), Call('deal_queries', blocks(4 * stride * 144), 256, [Slice(k) for k in b] + [rows, stride])


@test('unpack_queries')
def _(rng, rows=22):
    b = dict(packed=quads(rng, (rows + 1, 144)), queries=quads(rng, (rows, 136)), weights=quads(rng, (rows, 8)))
    return b, Call('rt_p15q_idx_a2a_unpack_q_kernel', 7, 256, ['packed', 'queries', 'weights', rows]), Call('unpack_queries', rows, 256, [Slice(k) for k in b] + [rows])


if __name__ == '__main__': main('prefill')
