"""The model's four streams, the embedding and the vision encoder, kernels/streams."""
import struct
from inputs import *
from ptx import TESTS, At, Call, Slice, Struct, main, test
from ring import CONTROL, OPS, SLAB, STATE, Ring, counters
TESTS.clear()  # those of ring.py are for its own kernels


def blocks(n, of=256): return -(-n // of)
def some(name, there): return name if there else None
def part(name, there): return Slice(name, None if there else 0)
def soon(early): """How a kernel is called that starts before the last one has ended."""; return '_early' if early else ''
def flat(grid): """The mover launches no grid of three dimensions, so that the last two are one."""; return grid[0], grid[1] * grid[2]
def weights(rng, shape): return rng.normal(0.25, 0.4, shape).astype(np.float32)


# ---------------------------------------------------------------- vision.rs
@test('cast', module='vision', cases=[dict(n=700), dict(n=256)])
def _(rng, n): return dict(a=floats(rng, n, -30, 20), to=junk(rng, n, np.uint16)), Call('cast_f32_to_bf16_kernel', blocks(n), 256, ['a', 'to', n]), Call('cast', blocks(n), 256, [Slice('a'), Slice('to')])


@test('add_bias', module='vision')
def _(rng, rows=3, columns=600):
    return dict(x=bf16(rng, (rows, columns)), bias=bf16(rng, columns)), Call('add_bias_bf16_kernel', (blocks(columns), rows), 256, ['x', 'bias', rows, columns]), Call('add_bias', blocks(rows * columns), 256, [Slice('x'), Slice('bias')])


@test('add_branch', module='vision', cases=[dict(bias=True), dict(bias=False)])
def _(rng, bias, rows=3, columns=600):
    return dict(to=bf16(rng, (rows, columns)), x=bf16(rng, (rows, columns)), bias=bf16(rng, columns)), Call('add_bias_residual_bf16_kernel', (blocks(columns), rows), 256, ['to', 'x', some('bias', bias), rows, columns]), \
        Call('add_branch', blocks(rows * columns), 256, [Slice('to'), Slice('x'), part('bias', bias), columns])


@test('cast_add_bias', module='vision', cases=[dict(bias=True), dict(bias=False)])
def _(rng, bias, rows=3, columns=600):
    return dict(x=floats(rng, (rows, columns)), bias=bf16(rng, columns), to=junk(rng, (rows, columns), np.uint16)), Call('cast_f32_add_bias_bf16_kernel', (blocks(columns), rows), 256, ['x', some('bias', bias), 'to', rows, columns]), \
        Call('cast_add_bias', blocks(rows * columns), 256, [Slice('x'), part('bias', bias), Slice('to'), columns])


@test('patch_angles', module='vision', pairs='the base is 10000 in ds41-fast (`kRopeTheta`), so there are only 16 powers of it, and all of them are the same')
def _(rng, high=5, wide=7):
    n = high * wide; return dict(cos=junk(rng, (n, 32), np.float32), sin=junk(rng, (n, 32), np.float32)), Call('rope_cos_sin_2d_1214_kernel', blocks(n, 8), 256, ['cos', 'sin', high, wide, 10000.0]), Call('patch_angles', blocks(n, 8), 256, [Slice('cos'), Slice('sin'), wide, 10000.0])


@test('swiglu', module='vision')
def _(rng, rows=3, columns=600):
    return dict(both=bf16(rng, (rows, 2 * columns)), out=junk(rng, (rows, columns), np.uint16)), Call('swiglu_bf16_kernel', (blocks(columns), rows), 256, ['both', 'out', rows, columns]), Call('swiglu', blocks(rows * columns), 256, [Slice('both'), Slice('out'), columns])


@test('swiglu_split', module='vision')
def _(rng, rows=3, columns=600):
    return dict(gate=bf16(rng, (rows, columns)), up=bf16(rng, (rows, columns)), out=junk(rng, (rows, columns), np.uint16)), Call('swiglu_split_bf16_kernel', (blocks(columns), rows), 256, ['gate', 'up', 'out', rows, columns]), \
        Call('swiglu_split', blocks(rows * columns), 256, [Slice('gate'), Slice('up'), Slice('out')])


@test('unfold', module='vision', cases=[dict(high=5, wide=7), dict(high=6, wide=3), dict(high=4, wide=4)])
def _(rng, high, wide):
    h, w = blocks(high, 3), blocks(wide, 3)
    return dict(x=junk(rng, (high * wide, 1024), np.uint16), out=junk(rng, (h * w, 9216), np.uint16)), Call('aligner_unfold_3x3_kernel', h * w, 256, ['x', 'out', high, wide, h, w]), Call('unfold', h * w, 256, [Slice('x'), Slice('out'), high, wide, h * w, w])


@test('gelu', module='vision', cases=[dict(bias=True), dict(bias=False)])
def _(rng, bias, rows=3, columns=600):
    return dict(x=bf16(rng, (rows, columns)), bias=bf16(rng, columns)), Call('gelu_erf_bias_inplace_kernel', (blocks(columns), rows), 256, ['x', some('bias', bias), rows, columns]), Call('gelu', blocks(rows * columns), 256, [Slice('x'), part('bias', bias), columns])


@test('assemble', module='vision')
def _(rng, high=2, wide=3):
    n = high * (wide + 1) + 2; b = dict(tiles=junk(rng, (high * wide, HIDDEN), np.uint16), start=junk(rng, HIDDEN, np.uint16), newline=junk(rng, HIDDEN, np.uint16), end=junk(rng, HIDDEN, np.uint16), out=junk(rng, (n, HIDDEN), np.uint16))
    return b, Call('assemble_image_span_kernel', (20, n), 256, ['tiles', 'start', 'newline', 'end', 'out', high, wide]), Call('assemble', (20, n), 256, [Slice(k) for k in b] + [n, high * wide, wide])


@test('patch_norm', module='vision')
def _(rng, rows=3, width=1024):
    return dict(x=bf16(rng, (rows, width)), norm=bf16(rng, width, -2, 2), out=junk(rng, (rows, width), np.uint16)), Call('rmsnorm_bf16_kernel', rows, 256, ['x', 'norm', 'out', rows, width, 1e-6]), Call('patch_norm', rows, 256, [Slice('x'), Slice('norm'), Slice('out'), 1e-6])


@test('add_and_norm', module='vision', cases=[dict(bias=True), dict(bias=False)])
def _(rng, bias, rows=3, width=1024):
    b = dict(x=bf16(rng, (rows, width)), branch=floats(rng, (rows, width)), bias=bf16(rng, width), norm=bf16(rng, width, -2, 2), out=junk(rng, (rows, width), np.uint16))
    return b, Call('add_f32_bias_residual_rmsnorm_bf16_kernel', rows, 256, ['x', 'branch', some('bias', bias), 'norm', 'out', rows, width, 1e-6]), Call('add_and_norm', rows, 256, [Slice('x'), Slice('branch'), part('bias', bias), Slice('norm'), Slice('out'), 1e-6])


@test('split_heads', module='vision', cases=[dict(kernel=k, heads=h, bias=b) for k, h, b in (('1214', 16, True), ('1214', 16, False), ('sharded', 4, True), ('sharded', 16, False), ('parts_sharded', 4, True), ('parts_sharded', 4, False), ('parts_sharded', 12, 'q'), ('parts_sharded', 12, 'qk'), ('parts_sharded', 12, 'qv'))],
      pairs='the C++ has a copy of the loop for an odd number of turns, and 16 heads take two')
def _(rng, kernel, heads, bias, n=3):
    width = heads * 64; angle = rng.uniform(-3, 3, (n, 32)); apart = kernel.startswith('parts')
    b = dict(q=bf16(rng, (n, width)), k=bf16(rng, (n, width)), v=bf16(rng, (n, width)), qkv=bf16(rng, (n, 3 * width)), qb=bf16(rng, width), kb=bf16(rng, width), vb=bf16(rng, width), bias=bf16(rng, 3 * width),
             cos=np.cos(angle).astype(np.float32), sin=np.sin(angle).astype(np.float32), qh=junk(rng, (heads, n, 64), np.uint16), kh=junk(rng, (heads, n, 64), np.uint16), vh=junk(rng, (heads, n, 64), np.uint16))
    tail = ['cos', 'sin', 'qh', 'kh', 'vh', n] + ([] if kernel == '1214' else [heads])
    cpp = ['q', 'k', 'v'] + [some(k, bias is True or k[0] in (bias or '')) for k in ('qb', 'kb', 'vb')] + tail if apart else ['qkv', some('bias', bias)] + tail
    mine = [Slice(k) for k in ('q', 'k', 'v')] + [part(k, bias is True or k[0] in (bias or '')) for k in ('qb', 'kb', 'vb')] if apart else [Slice('qkv'), part('bias', bias)]
    return b, Call(f'qkv_bias_split_rope_{kernel}_kernel', n, 256, cpp), Call('split_heads_parts' if apart else 'split_heads', n, 256, mine + [Slice(k) for k in ('cos', 'sin', 'qh', 'kh', 'vh')] + [n, heads])


@test('attend_patches', module='vision', cases=[dict(heads=4, n=200), dict(heads=16, n=70, begin=3, end=69), dict(heads=4, n=300, begin=128, end=300), dict(heads=4, n=64), dict(heads=4, n=33, bad=True), dict(heads=16, n=5, bad=True)], flips=12)
def _(rng, heads, n, begin=0, end=None, bad=False):
    end = end or n; grid = (blocks(end - begin, 128), heads)
    b = dict(q=bf16(rng, (heads, n, 64), -3, 2), k=bf16(rng, (heads, n, 64), -3, 2), v=bf16(rng, (heads, n, 64)), out=junk(rng, (n, heads * 64), np.uint16))
    if bad: b['q'][1, 2, 7] = 0x7FC0
    return b, Call('vit_attn_mma_d64_kernel', grid, 128, ['q', 'k', 'v', 'out', n, heads, begin, end]), Call('attend_patches', grid, 128, [*(Slice(k, heads * n * 8) for k in 'qkv'), Slice('out', heads * n * 32), n, heads, begin, end])


# ---------------------------------------------------------------- rows.rs
@test('pack_output')
def _(rng, m=5, stride=2):
    n = 4 * stride; return dict(codes=junk(rng, (m, 2048), np.uint8), scales=junk(rng, (m, 64), np.uint8), out=junk(rng, (n, 2112), np.uint8)), Call('rt_sp_wo_a2a_pack_kernel', blocks(n * 132), 256, ['codes', 'scales', 'out', m, stride]), \
        Call('pack_output', blocks(n * 132), 256, [Slice('codes'), Slice('scales'), Slice('out'), m])


@test('unpack_output', cases=[dict(m=2, stride=3), dict(m=3, stride=3)])
def _(rng, m, stride):
    n = blocks(4 * m * 132); return dict(packed=junk(rng, (4 * stride, 2112), np.uint8), codes=junk(rng, (4 * m, 2048), np.uint8), scales=junk(rng, (4 * m, 64), np.uint8)), Call('rt_sp_wo_a2a_unpack_kernel', n, 256, ['packed', 'codes', 'scales', m, stride]), \
        Call('unpack_output', n, 256, [Slice('packed'), Slice('codes'), Slice('scales'), m, stride])


@test('add_ranks')
def _(rng, m=2, width=5120):
    return dict(parts=floats(rng, (4, m, width)), out=junk(rng, (m, width), np.uint16)), Call('rt_sp_wo_a2a_reduce4_to_bf16_kernel<4>', blocks(m * width, 1024), 256, ['parts', 'out', m * width]), Call('add_ranks', blocks(m * width, 1024), 256, [Slice('parts'), Slice('out')])


def activations(rng, m): return dict(codes=junk(rng, (m, HIDDEN), np.uint8), scales=junk(rng, (m, 160), np.uint8), experts=junk(rng, (m, 6), np.int32), weights=junk(rng, (m, 6), np.float32))


@test('pack_activations', cases=[dict(wide=333), dict(wide=336)])
def _(rng, wide, m=3):
    n = blocks(m * wide); return dict(**activations(rng, m), packed=junk(rng, (m, wide * 16), np.uint8)), Call('rt_sp_pack_moe_ag_kernel', n, 256, ['codes', 'scales', 'experts', 'weights', 'packed', m, wide]), \
        Call('pack_activations', n, 256, [Slice(k) for k in ('codes', 'scales', 'experts', 'weights', 'packed')] + [m, wide])


def says(row):
    """The number of the broken row plus one, in `bad`. No kernel of ds41-fast's says that, so one that copies words does it here."""
    return [] if row is None else [Call('rt_cyclic4_unpack_i32_rows_kernel<4>', 1, 256, ['said', 'bad', 0, 1, 1, 1])]


@test('unpack_activations', cases=[dict(wide=333, own=1), dict(wide=336, own=-1)] + [dict(wide=333, own=1, how=how) for how in BROKEN] + [dict(wide=336, own=-1, row=6, how='none')])
def _(rng, wide, own, m=7, stride=2, row=4, how=None):
    n = blocks(m * wide); row = row if how else None; packed = junk(rng, (4 * stride, wide * 4), np.uint32); packed[:, 1320:1326] = six(rng, 4 * stride); old = packed.copy()
    if how: old[:, 1320:1326], packed[:, 1320:1326], packed[:, 1326:1332] = broken(packed[:, 1320:1326], packed[:, 1326:1332], row, how)
    b = dict(packed=packed, old=old, **activations(rng, m), **saying(row))
    return b, [Call('rt_sp_unpack_moe_ag_kernel', n, 256, ['packed', 'codes', 'scales', 'experts', 'weights', m, stride, own, wide]), *says(row)], \
        Call('unpack_activations', n, 256, [Slice(k) for k in ('old', 'codes', 'scales', 'experts', 'weights', 'bad')] + [m, wide, stride, own])


def ranges(rng, room, start=0):
    counts = i32(room, 0, 1, room - 1); return start + np.cumsum(np.concatenate([[0], counts[:-1]])).astype(np.int32), counts


@test('pack_stream_rows')
def _(rng, room=3):
    firsts, counts = ranges(rng, room); m = int(counts.sum()); n = blocks(room * 2561)
    b = dict(streams=junk(rng, (m, 4 * HIDDEN), np.uint16), mixes=junk(rng, (m, 4), np.float32), packed=junk(rng, (4 * room, 40976), np.uint8), firsts=firsts, counts=counts)
    return b, Call('rt_sp_ced_pack_h4_ranges_kernel', (n, 4), 256, ['streams', 'mixes', 'packed', firsts.tobytes() + counts.tobytes(), room]), Call('pack_stream_rows', (n, 4), 256, [Slice(k) for k in b] + [room])


@test('unpack_stream_rows', cases=[dict(own=0, base=0), dict(own=-1, base=5)])
def _(rng, own, base, room=3):
    firsts, counts = ranges(rng, room, base); m = int(counts.sum()); n = blocks(room * 2561)
    b = dict(packed=junk(rng, (4 * room, 40976), np.uint8), streams=junk(rng, (m, 4 * HIDDEN), np.uint16), mixes=junk(rng, (m, 4), np.float32), firsts=firsts, counts=counts)
    return b, Call('rt_sp_ced_unpack_h4_ranges_kernel', (n, 4), 256, ['packed', 'streams', 'mixes', firsts.tobytes() + counts.tobytes(), room, base, own]), Call('unpack_stream_rows', (n, 4), 256, [Slice(k) for k in b] + [room, base, own])


@test('prefetch_slowly', cases=[dict(n=20000), dict(n=8192), dict(n=300)], hints=True)
def _(rng, n): return dict(x=junk(rng, n, np.uint8)), Call('rt_l2_prefetch_paced_kernel', 1, 32, ['x', n, np.uint32(16)]), Call('prefetch_slowly', 1, 32, [Slice('x'), 16])


# ---------------------------------------------------------------- glp.rs
def direction(rng): it = rng.normal(size=HIDDEN); return (it / np.sqrt((it * it).sum())).astype(np.float32)


def steer(name, cpp, streams, wide, many):
    """A test of a kernel that takes a direction out of rows. A row of zeros has nothing along it."""
    @test(name, cases=[dict(alpha=0.85), dict(alpha=0.0)])
    def _(rng, alpha, n=3):
        it = (floats if wide else bf16)(rng, (n, streams * HIDDEN)); it[1] = 0
        return dict(x=it, along=direction(rng)), Call(cpp, n, 256, ['x', 'along'] + ([n, HIDDEN] if many else []) + [alpha]), Call(name, n, 256, [Slice('x'), Slice('along'), alpha])


steer('fold', 'ds41_glp_fold_cached<5120>', 4, False, False)
steer('fold_many', 'ds41_glp_project_mhc4_mean_bf16_kernel', 4, False, True)
steer('project_rows', 'ds41_glp_project_rows_bf16_kernel', 1, False, True)
steer('project_wide_rows', 'ds41_glp_oproj_cached<5120>', 1, True, False)
steer('project_many_wide_rows', 'ds41_glp_project_rows_f32_bf16canon_kernel', 1, True, True)


@test('squares')
def _(rng, n=3): return dict(x=bf16(rng, (n, 4 * HIDDEN), -60, 2), parts=junk(rng, (n, 8), np.float64)), Call('rt_glp_rsqrt_part_kernel', (8, n), 32, ['x', 'parts', n]), Call('squares', (8, n), 32, [Slice('x'), Slice('parts')])


@test('update_fold_and_norm', cases=[dict(alpha=0.85), dict(alpha=0.0)])
def _(rng, alpha, n=3):
    x, sub = bf16(rng, (n, 4 * HIDDEN), -4, 3), floats(rng, (n, HIDDEN), -6, 3); x[1] = 0; sub[1] = 0
    return dict(x=x, sub=sub, post=weights(rng, (n, 4)), mix=weights(rng, (n, 16)), new=junk(rng, (n, 4 * HIDDEN), np.uint16), along=direction(rng), pre=weights(rng, (n, 4)), norm=bf16(rng, HIDDEN, -2, 1),
                out=junk(rng, (n, HIDDEN), np.uint16), codes=junk(rng, (n, HIDDEN), np.uint8), scales=junk(rng, (n, HIDDEN // 32), np.uint8)), \
        Call('rt_glp_ffn_post_fold_premix_kernel', n, 256, ['x', 'sub', 'post', 'mix', 'new', 'along', alpha, 'pre', 'norm', 'out', 'codes', 'scales', n, 1e-6]), \
        Call('update_fold_and_norm', n, 256, [Slice('x'), Slice('sub'), Slice('post'), Slice('mix'), Slice('new'), Slice('along'), alpha, Slice('pre'), Slice('norm'), Slice('out'), Slice('codes'), Slice('scales'), 1e-6])


@test('update_twice_and_fold', cases=[dict(alpha=0.85), dict(alpha=0.0), dict(alpha=0.85, band=1280, stride=5), dict(alpha=0.85, band=2560, stride=0)])
def _(rng, alpha, band=0, stride=0, n=3):
    x, attention = bf16(rng, (n, 4 * HIDDEN), -4, 3), bf16(rng, (n, HIDDEN), -6, 3); experts = bf16(rng, max(n, stride) * HIDDEN, -6, 3)
    if not band: x[1] = 0; attention[1] = 0; experts.reshape(n, HIDDEN)[1] = 0
    return dict(x=x, attention=attention, post1=weights(rng, (n, 4)), mix1=weights(rng, (n, 16)), experts=experts, post2=weights(rng, (n, 4)), mix2=weights(rng, (n, 16)), along=direction(rng)), \
        Call('rt_glp_pp_post_update_fold_kernel', n, 256, ['x', 'attention', 'post1', 'mix1', 'experts', 'post2', 'mix2', 'along', alpha, n, band, stride]), \
        Call('update_twice_and_fold', n, 256, [Slice('x'), Slice('attention'), Slice('post1'), Slice('mix1'), Slice('experts'), Slice('post2'), Slice('mix2'), Slice('along'), alpha, (band or HIDDEN) // 256, stride or n])


# ---------------------------------------------------------------- project.rs
F32 = 0


def projection(rng, m):
    """The streams of some rows with the 24 columns of weights in f32, and what the balance of the mixing matrix takes."""
    return dict(x=bf16(rng, (m, 4 * HIDDEN), -4, 2), by=rng.normal(0, 0.01, (24, 4 * HIDDEN)).astype(np.float32), rsqrt=rng.uniform(0.2, 2, m).astype(np.float32), arrived=i32(0), factor=rng.uniform(0.5, 2, 3).astype(np.float32),
                offset=rng.normal(0, 1, 24).astype(np.float32), before=junk(rng, (m, 4), np.float32), after=junk(rng, (m, 4), np.float32), matrix=junk(rng, (m, 16), np.float32))


def balance_cpp(last): return ['arrived', 'factor', F32, 'offset', F32, 'before', 'after', 'matrix'] if last else [None, None, 0, None, 0, None, None, None]
LAST = 'the last block reads the parts after it has counted the others, and each counts once its parts are written'


@test('project_few_rows', cases=[dict(m=3), dict(m=11)])
def _(rng, m):
    it = projection(rng, m); it = dict(x=it['x'], rsqrt=it['rsqrt'], by=bf16(rng, (24, 4 * HIDDEN), -9, -5), mixes=junk(rng, (m, 24), np.float32))
    return it, Call('rt_mhc_project_smallm_bf16_kernel', (24, blocks(m, 8)), 256, ['x', 'by', 'rsqrt', 'mixes', m, 4 * HIDDEN]), Call('project_few_rows', (24, blocks(m, 8)), 256, [Slice('x'), Slice('by'), Slice('rsqrt'), Slice('mixes')])


@test('project_few_wide_rows', cases=[dict(m=3), dict(m=11)])
def _(rng, m):
    it = projection(rng, m); it = {k: it[k] for k in ('x', 'by', 'rsqrt')} | dict(mixes=junk(rng, (m, 24), np.float32))
    return it, Call('rt_mhc_project_smallm_f32_kernel<8, 1, 1, false>', (24, blocks(m, 8)), 256, ['x', 'by', 'rsqrt', 'mixes', m, 4 * HIDDEN] + balance_cpp(False)), Call('project_few_wide_rows', (24, blocks(m, 8)), 256, [Slice('x'), Slice('by'), Slice('rsqrt'), Slice('mixes')])


@test('split_mix_weights')
def _(rng):
    return dict(by=rng.normal(0, 0.01, (24, 4 * HIDDEN)).astype(np.float32), out=junk(rng, (80, 4, 3, 24, 64), np.uint16)), Call('rt_split_pack_hc_fn_f32_kernel', (80, 4), 192, ['by', 'out', HIDDEN]), Call('split_mix_weights', (80, 4), 192, [Slice('by'), Slice('out')])


def in_8(name, rows, columns, exact, sizes):
    @test(name, seeds=1, flips=16, handover=LAST, cases=[dict(m=m, last=last) for m, last in sizes])
    def _(rng, m, last):
        it = projection(rng, m) | dict(parts=junk(rng, (m, 24, 8), np.float32)); grid = (24 // columns, blocks(m, rows), 8)
        return it, Call(f'rt_mhc_project_smallm_f32_kernel<{rows}, 8, {columns}, {str(exact).lower()}>', grid, 128, ['x', 'by', 'rsqrt', 'parts', m, 4 * HIDDEN] + balance_cpp(last)), \
            Call(name, flat(grid), 128, [Slice('x'), Slice('by'), Slice('rsqrt'), Slice('parts'), m, part('arrived', last), Slice('factor'), Slice('offset'), Slice('before'), Slice('after'), Slice('matrix')])


in_8('project_row_in_8', 1, 1, True, [(1, True), (1, False)])
in_8('project_4_in_8', 4, 1, False, [(3, True), (4, False)])
in_8('project_6_in_8', 6, 1, True, [(6, True)])
in_8('project_8_in_8', 8, 1, False, [(5, True), (8, False)])
in_8('project_16_in_8', 16, 1, False, [(13, True)])
in_8('project_many_in_8', 8, 4, False, [(11, True), (17, False)])


def in_three(by):
    """The f32 weights as three bf16 terms, as `split_mix_weights` orders them."""
    def near(x):
        bits = x.view(np.uint32).astype(np.uint64); return ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16)
    out = []; rest = by.copy()
    for _ in range(3): out.append(near(rest)); rest = rest - (out[-1].astype(np.uint32) << 16).view(np.float32)
    it = np.stack(out).reshape(3, 24, 4, 80, 64); it = it.transpose(3, 2, 0, 1, 4).reshape(80, 4, 3, 24, 8, 8); turned = np.arange(8) ^ np.arange(24)[:, None] % 8
    return np.ascontiguousarray(it[:, :, :, np.arange(24)[:, None], turned].reshape(80, 4, 3, 24, 64))


def in_40(tiles, split, paired, sizes):
    name = f'project_{16 * tiles}_in_40' + ('_split' if split else '_paired' if paired else ''); block = 32 * max(tiles, 4)
    @test(name, seeds=1, flips=16, handover=LAST, cases=[dict(m=m, last=last) for m, last in sizes])
    def _(rng, m, last):
        it = projection(rng, m) | dict(parts=junk(rng, (m, 24, 40), np.float32)); grid = (3, 1, 40)
        if split: it['by'] = in_three(it['by'])
        return it, Call(f'rt_mhc_project_hilo_tc_split40_kernel<{tiles}, {str(not split).lower()}, {str(paired).lower()}>', grid, block, ['x', 'by', 'parts', m, HIDDEN, 'arrived' if last else None, 'rsqrt'] + balance_cpp(True)[1:]), \
            Call(name, flat(grid), block, [Slice('x'), Slice('by'), m, Slice('parts'), part('arrived', last), Slice('rsqrt'), Slice('factor'), Slice('offset'), Slice('before'), Slice('after'), Slice('matrix')])


for it in (1, 2, 4, 6, 8):
    for split in (False, True): in_40(it, split, False, [(16 * it - 3, True), (16 * it, False)] if it < 4 else [(16 * it - 5, True)])
in_40(1, False, True, [(5, True), (16, True)])


@test('project_8_in_40_by_terms', seeds=1, flips=16, handover=LAST, cases=[dict(m=5), dict(m=8)])
def _(rng, m):
    it = projection(rng, m) | dict(parts=junk(rng, (m, 24, 40), np.float32)); grid = (3, 1, 40)
    return it, Call('rt_mhc_split40_terms_kernel', grid, 128, ['x', 'by', 'parts', m, 'arrived', 'rsqrt'] + balance_cpp(True)[1:]), \
        Call('project_8_in_40_by_terms', flat(grid), 128, [Slice('x'), Slice('by'), Slice('parts'), m] + [Slice(n) for n in ('arrived', 'rsqrt', 'factor', 'offset', 'before', 'after', 'matrix')])


SHARES = [dict(m=1, rank=k) for k in range(4)] + [dict(m=8, rank=1), dict(m=5, rank=2), dict(m=3, credit=False, direct=0), dict(m=2, failed=1), dict(m=2, others=7)]
@test('project_share', seeds=1, handover=LAST, cases=SHARES)
def _(rng, m, others=0, **how):
    # `others` blocks of the projections before have not come yet.
    r = Ring(rng, send=1184 * m, receive=64, aux=64, **how); grid = (3, 1, 10); it = projection(rng, m)
    b = r.buffers(x=it['x'], by=it['by'], parts=junk(rng, (m, 24, 10), np.float32), groups=np.zeros(9, np.uint32), waves=counters(21), told=junk(rng, 1, np.uint64)); b['waves'][21] = 56 - others
    return r.sides(b, Call('rt_mhc_shard_split30_dmr_kernel', grid, 128, ['x', 'by', 'parts', 'groups', m, HIDDEN, r.rank, 'control', 'state', 'waves', 896 * m, 86, 592 * m, 5, 'told']),
                   Call('project_share', flat(grid), 128, [Slice('x'), Slice('by'), m, Slice('parts'), Slice('groups'), r.rank, CONTROL, STATE, Slice('waves', 1), SLAB, 224 * m, 86, 592 * m, 5, Slice('told')]))


# Each of two ranks makes five whole sums of four parts, and sends them after the 896 columns of its projections.
@test('project_share_tp2', seeds=1, handover=LAST, cases=[dict(m=1, rank=k) for k in range(2)] + [dict(m=8, rank=1), dict(m=5, rank=0), dict(m=3, rank=0, credit=False, direct=0), dict(m=2, failed=1), dict(m=2, others=7)])
def _(rng, m, others=0, rank=1, **how):
    r = Ring(rng, send=2272 * m, receive=64, aux=64, world=2, rank=rank, **how); grid = (3, 1, 20); it = projection(rng, m)
    b = r.buffers(x=it['x'], by=it['by'], parts=junk(rng, (m, 24, 20), np.float32), groups=np.zeros(15, np.uint32), waves=counters(21), told=junk(rng, 1, np.uint64)); b['waves'][21] = 40 - others
    return r.sides(b, Call('rt_mhc_shard3_tx_dmr_kernel<5>', grid, 128, ['x', 'by', 'parts', 'groups', m, HIDDEN, rank, 'control', 'state', 'waves', 1792 * m, 100, 1136 * m, 5, 'told']),
                   Call('project_share_tp2', flat(grid), 128, [Slice('x'), Slice('by'), m, Slice('parts'), Slice('groups'), rank, CONTROL, STATE, Slice('waves', 1), SLAB, 448 * m, 100, 1136 * m, 5, Slice('told')]))


@test('balance_shares_tp2', cases=[dict(m=8, rank=k) for k in range(2)] + [dict(m=1), dict(m=5, behind=1), dict(m=3, rank=0, failed=1)])
def _(rng, m, behind=0, rank=1, **how):
    r = Ring(rng, send=2272 * m, receive=2272 * m, aux=64, data=floats, world=2, rank=rank, **how); it = projection(rng, m)
    b = r.buffers(told=np.array([r.seq - behind], np.uint64), **{n: it[n] for n in ('rsqrt', 'factor', 'offset', 'before', 'after', 'matrix')})
    return r.sides(b, Call('rt_mhc_shard2_dmr_rx_sinkhorn_kernel', 1, 128, ['state', 'told', m, 'rsqrt'] + balance_cpp(True)[1:]),
                   Call('balance_shares_tp2', 1, 128, [STATE, SLAB, Slice('told'), 448 * m, m] + [Slice(n) for n in ('rsqrt', 'factor', 'offset', 'before', 'after', 'matrix')]))


@test('balance_shares', cases=[dict(m=8, rank=k) for k in range(4)] + [dict(m=1), dict(m=5, behind=1), dict(m=3, failed=1)])
def _(rng, m, behind=0, **how):
    r = Ring(rng, send=1184 * m, receive=1184 * m, aux=64, data=floats, **how); it = projection(rng, m)
    b = r.buffers(told=np.array([r.seq - behind], np.uint64), **{n: it[n] for n in ('rsqrt', 'factor', 'offset', 'before', 'after', 'matrix')})
    return r.sides(b, Call('rt_mhc_shard_dmr_rx_sinkhorn_kernel', 1, 128, ['state', 'told', 896 * m, m, 'rsqrt'] + balance_cpp(True)[1:]),
                   Call('balance_shares', 1, 128, [STATE, SLAB, Slice('told'), 224 * m, m] + [Slice(n) for n in ('rsqrt', 'factor', 'offset', 'before', 'after', 'matrix')]))


# ---------------------------------------------------------------- next.rs
def tile_inputs(rng, m, narrow=True, floats=True, spread=False):
    """What the kernels between two halves of a layer read and write. With `spread` some values are too small or large for exact squares in f32."""
    def values(*shape):
        it = bf16(rng, shape, -5, 2)
        if spread: far = rng.random(shape) < 0.02; it[far] = bf16(rng, int(far.sum()), -100, 50, 0)
        return it
    by = rng.normal(0, 0.01, (24, 4 * HIDDEN)).astype(np.float32)
    return dict(x=values(m, 4 * HIDDEN), sub=values(m, HIDDEN) if narrow else floats_like(rng, values(m, HIDDEN)), post=weights(rng, (m, 4)), mix=weights(rng, (m, 16)), pre=weights(rng, (m, 4)), by=by if floats else in_three(by),
                norm=bf16(rng, HIDDEN, -2, 1), after=junk(rng, (m, 4 * HIDDEN), np.uint16), mixes=junk(rng, (m, 24), np.float32), out=junk(rng, (m, HIDDEN), np.uint16), codes=junk(rng, (m, HIDDEN), np.uint8), scales=junk(rng, (m, HIDDEN // 32), np.uint8))


def floats_like(rng, bits):
    """f32 values that don't lie on bf16 ones."""
    return ((bits.astype(np.uint32) << 16) | rng.integers(0, 65536, bits.shape, np.uint32)).view(np.float32)


def low(it): return str(it).lower()
def picked(it, names): return {n: it[n] for n in names.split()}


for floats_ in (False, True):
    @test('project_and_norm' + ('' if floats_ else '_split'), seeds=1, flips=16, cases=[dict(m=30, keep=1), dict(m=16, keep=0, spread=True)])
    def _(rng, m, keep, spread=False, floats_=floats_):
        it = picked(tile_inputs(rng, m, floats=floats_, spread=spread), 'x pre by norm mixes out codes scales')
        return it, Call(f'rt_mhc_project_and_pre_mix_fused_hilo_kernel<{low(floats_)}>', blocks(m, 16), 128, ['x', 'pre', 'by', 'norm', 'mixes', 'out', 'codes', 'scales', m, HIDDEN, 1e-6, keep]), \
            Call('project_and_norm' + ('' if floats_ else '_split'), blocks(m, 16), 128, [Slice(n) for n in ('x', 'pre', 'by', 'norm', 'mixes', 'out', 'codes', 'scales')] + [m, 1e-6, keep])


def update_and_norm(narrow, floats_, exact):
    name = ('update_and_norm' if narrow else 'update_wide_and_norm') + ('' if floats_ else '_split') + ('_exact' if exact else '')
    cases = [dict(m=30, keep=1), dict(m=27, keep=0, spread=True)] + ([dict(m=37, keep=0, grid=2), dict(m=35, keep=1, grid=2, packed=True)] if exact else [])
    @test(name, seeds=1, flips=16, cases=cases, by_grid=('out',))
    def _(rng, m, keep, spread=False, grid=None, packed=False):
        it = tile_inputs(rng, m, narrow, floats_, spread) | dict(packed=junk(rng, (m, 5328), np.uint8)); grid = grid or blocks(m, 16)
        cpp = ['x', 'sub', 'post', 'mix', 'pre', 'by', 'norm', some('after', not packed), 'mixes', 'out', some('codes', not packed), some('scales', not packed), m, HIDDEN, 1e-6, keep]
        return it, Call(f"rt_mhc_post_update_next_fused_{'p13e' if exact else 'hilo'}_kernel<{low(narrow)}, {low(floats_)}>", grid, 128, cpp + ([0, some('packed', packed), 5328] if exact else [])), \
            Call(name, grid, 128, [Slice(n) for n in ('x', 'sub', 'post', 'mix', 'pre', 'by', 'norm')] + [part('after', not packed), Slice('mixes'), Slice('out'), part('codes', not packed), part('scales', not packed), part('packed', packed), m, 1e-6, keep])


for it in range(8): update_and_norm(bool(it & 1), bool(it & 2), bool(it & 4))


def update_and_norm_32(narrow, floats_):
    name = ('update_and_norm' if narrow else 'update_wide_and_norm') + ('' if floats_ else '_split') + '_32'
    @test(name, seeds=1, flips=16, cases=[dict(m=61, keep=1), dict(m=69, keep=0, grid=2, spread=True), dict(m=54, keep=0, grid=2)], by_grid=('out',))
    def _(rng, m, keep, spread=False, grid=None):
        it = tile_inputs(rng, m, narrow, floats_, spread); grid = grid or blocks(m, 32)
        return it, Call(f"rt_mhc_post_update_next_fused_mhc64_kernel<{low(narrow)}, {low(floats_)}>", grid, 256, ['x', 'sub', 'post', 'mix', 'pre', 'by', 'norm', 'after', 'mixes', 'out', 'codes', 'scales', m, HIDDEN, 1e-6, keep], shared=53248), \
            Call(name, grid, 256, [Slice(n) for n in ('x', 'sub', 'post', 'mix', 'pre', 'by', 'norm', 'after', 'mixes', 'out', 'codes', 'scales')] + [Slice('x', 0), m, 1e-6, keep])


for it in range(4): update_and_norm_32(bool(it & 1), bool(it & 2))


def twice_inputs(rng, m, band, stride, **more):
    it = tile_inputs(rng, m, **more); return it | dict(post1=weights(rng, (m, 4)), mix1=weights(rng, (m, 16)), experts=bf16(rng, max(m, stride) * HIDDEN, -5, 2))


for floats_ in (False, True):
    @test('update_twice_and_norm' + ('' if floats_ else '_split'), seeds=1, flips=16, cases=[dict(m=30, keep=1), dict(m=27, keep=0, spread=True, band=2560), dict(m=37, keep=0, grid=2, band=1280, stride=40)], by_grid=('out',))
    def _(rng, m, keep, spread=False, grid=None, band=0, stride=0, floats_=floats_):
        it = twice_inputs(rng, m, band, stride, floats=floats_, spread=spread); it = {n: b for n, b in it.items() if n != 'after'}; grid = grid or blocks(m, 16)
        names = ['x', 'sub', 'post1', 'mix1', 'experts', 'post', 'mix', 'pre', 'by', 'norm', 'mixes', 'out', 'codes', 'scales']
        return it, Call(f'rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<{low(floats_)}>', grid, 128, names + [m, HIDDEN, 1e-6, keep, band, stride]), \
            Call('update_twice_and_norm' + ('' if floats_ else '_split'), grid, 128, [Slice(n) for n in names] + [m, 1e-6, keep, (band or HIDDEN) // 8, stride or m])


@test('update_twice', cases=[dict(), dict(band=2560), dict(band=1280, stride=5)])
def _(rng, band=0, stride=0, m=3):
    names = ['x', 'sub', 'post1', 'mix1', 'experts', 'post', 'mix']; it = twice_inputs(rng, m, band, stride)
    return {n: it[n] for n in names}, Call('rt_mhc_post_update_skip_h4b_kernel', (3, m), 256, names + [m, HIDDEN, band, stride]), Call('update_twice', (3, m), 256, [Slice(n) for n in names] + [(band or HIDDEN) // 8, stride or m])


# ---------------------------------------------------------------- tall.rs
for wide_ in (False, True):
    @test('project_many_wide' if wide_ else 'project_many_rows', seeds=1, flips=16, cases=[dict(m=35), dict(m=32)])
    def _(rng, m, wide_=wide_):
        it = picked(tile_inputs(rng, m), 'x by mixes')
        if not wide_: it['by'] = bf16(rng, it['by'].shape, -8, 1)
        return it, Call(f"rt_mhc_project_fused_large{'_f32' if wide_ else ''}_kernel", blocks(m, 32), 256, ['x', 'by', 'mixes', m, 4 * HIDDEN, 1e-6]), \
            Call('project_many_wide' if wide_ else 'project_many_rows', blocks(m, 32), 256, [Slice(n) for n in ('x', 'by', 'mixes')] + [m, 1e-6])


# ---------------------------------------------------------------- single.rs
def row_inputs(rng, m, names, spread=False):
    it = tile_inputs(rng, m, False, spread=spread); return picked(it | dict(rms=junk(rng, m, np.float32), all=junk(rng, (m, 8), np.float64), some=junk(rng, (m, 8), np.float64)), names)


def own(name, m): return Slice(name, m if name == 'rms' else None)


ROWS = [dict(m=2), dict(m=1, spread=True)]
for early_ in (False, True):
    @test('update_row_and_norm_short' + (' early' if early_ else ''), cases=ROWS)
    def _(rng, m, spread=False, early=early_):
        names = 'x sub post mix pre norm after rms out codes scales'; it = row_inputs(rng, m, names, spread); names = names.split()
        return it, Call(f'rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<false, {low(early)}>', m + 1, 256, names + [m, HIDDEN, 1e-6]), Call('update_row_and_norm_short' + soon(early), m + 1, 256, [own(n, m) for n in names] + [1e-6])

    @test('update_part' + (' early' if early_ else ''), cases=ROWS)
    def _(rng, m, spread=False, early=early_):
        names = 'x sub post mix pre after out all some'; it = row_inputs(rng, m, names, spread); names = names.split()
        return it, Call(f'rt_mhc_post_update_phase1_96t_p15i_kernel<false, {low(early)}>', (9, m + 1), 96, names + [m, HIDDEN]), Call('update_part' + soon(early), (9, m + 1), 96, [own(n, m) for n in names])

    @test('norm_part' + (' early' if early_ else ''), cases=[dict(m=2), dict(m=1)])
    def _(rng, m, early=early_):
        names = ['mixed', 'norm', 'all', 'some', 'rms', 'out', 'codes', 'scales']; it = row_inputs(rng, m, 'norm rms out codes scales') | dict(mixed=bf16(rng, (m, HIDDEN), -5, 2))
        it |= dict(all=rng.uniform(1, 9, (m, 8)), some=rng.uniform(1, 9, (m, 8)))
        return it, Call(f'rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel<{low(early)}>', (9, m + 1), 160, names + [m, HIDDEN, 1e-6]), Call('norm_part' + soon(early), (9, m + 1), 160, [own(n, m) for n in names] + [1e-6])


@test('update_row_and_norm', cases=ROWS)
def _(rng, m, spread=False):
    names = 'x sub post mix pre norm after rms out codes scales'; it = row_inputs(rng, m, names, spread); names = names.split()
    return it, Call('rt_mhc_post_update_rsqrt_premix_kernel<false>', m + 1, 256, names + [m, HIDDEN, 1e-6]), Call('update_row_and_norm', m + 1, 256, [own(n, m) for n in names] + [1e-6])


@test('mix_and_quantize', cases=[dict(m=2, keep=1), dict(m=1, keep=0, spread=True)])
def _(rng, m, keep, spread=False):
    it = row_inputs(rng, m, 'x pre norm rms out codes scales', spread)
    return it, Call('rt_mhc_prefill_premix_kernel<false>', m + 1, 256, ['x', 0, 0, 0, 'pre', 'norm', 0, 'rms', 'out', 'codes', 'scales', m, 1e-6, keep]), \
        Call('mix_and_quantize', m + 1, 256, [own(n, m) for n in it] + [1e-6, keep])


@test('update_mix_and_quantize', cases=[dict(m=2, keep=1), dict(m=1, keep=0, spread=True)])
def _(rng, m, keep, spread=False):
    names = 'x sub post mix pre norm after rms out codes scales'; it = row_inputs(rng, m, names, spread)
    return it, Call('rt_mhc_prefill_premix_kernel<true>', m + 1, 256, names.split() + [m, 1e-6, keep]), Call('update_mix_and_quantize', m + 1, 256, [own(n, m) for n in names.split()] + [1e-6, keep])


# ---------------------------------------------------------------- dense.rs
def turns(rng, m):
    """Positions of `m` rows, of which one is so large that its angles need all digits of pi, and the 32 speeds."""
    at = rng.integers(0, 100_000, m).astype(np.int32); at[-1] = 900_001; return dict(at=at, speeds=(1e4 ** (np.arange(32) / -32)).astype(np.float32))


def dense(name, rows, across, step, stages, load='', head=512, early=(False, True), smaller=0):
    """A kernel for tiles of `rows` rows and `across` times eight columns. `load` is how the weights come. `smaller` are the groups of a last step that has fewer.
    The `deep` and `wide` ones have one row of blocks: ds41-fast's take the input of the first tile in every row of blocks."""
    end = name.split('_')[0]; tall = blocks(rows, 16); threads = tall * across * 32
    @test(name, seeds=2, flips=16, cases=[dict(early=early[0], m=rows - 3), dict(early=early[-1], m=rows if load else rows + 5)])
    def _(rng, early, m):
        groups = 2 if end == 'coded' else 1; k = 32 * (step * (stages + 1) + smaller); n = max(64, head) if end in ('turned', 'coarse') else 64; wide = 2 * k
        it = dict(x=fp8(rng, (m, groups * k)), xs=scales(rng, (m, groups * k // 32)), w=fp8(rng, (32 + groups * n, wide)), ws=scales(rng, (1 + groups * n // 32, wide // 32)))
        it['x'][0, :32] = 0; it['w'][32:64, :] = np.where(rng.random((32, wide)) < 0.1, 0, it['w'][32:64, :])
        if end == 'floats': it |= dict(y=junk(rng, (m, n), np.float32))
        elif end == 'coded': it |= dict(y=junk(rng, (m, groups * n), np.uint8), ys=junk(rng, (m, groups * n // 32), np.uint8))
        else: it |= dict(y=junk(rng, (m, n), np.uint16)) | turns(rng, m)
        grid = (n // (8 * across) + 1, blocks(m, rows) + (rows == 64 and not load), groups); way = ['floats', 'turned', 'coarse', 'coded'].index(end); out = [Slice('y')] + ([Slice('ys')] if end == 'coded' else [Slice('at'), Slice('speeds'), head] if way else [])
        cpp = f"rt_linear_mxfp8_tc_decode_p12_kernel<{low(way > 0)}, {tall}, {across}, {step}, {stages}, {way}, {head}, {low(early)}, {rows}, (ds41::decode_fused::DenseLoad){dict(deep=1, wide=2).get(load, 0)}, false>"
        return it, Call(cpp, grid, threads, ['x', 'xs', 'w', 'ws', 'y' if end != 'coded' else 0, m, n, k, 32, k, wide, groups * k, k, groups * n, n, n, some('at', 0 < way < 3), some('speeds', 0 < way < 3), some('y', way == 3), some('ys', way == 3), 0, 0, bytes(40)]), \
            Call(name + soon(early), flat(grid), threads, [Slice(it) for it in ('x', 'xs', 'w', 'ws')] + out + [m, n, k // 32, 32, k // 32, wide // 32, groups * k // 32, k // 32, groups * n, n, n, groups])


for rows_, tall_, early_ in ((8, 1, (False, True)), (16, 1, (False, True)), (32, 2, (False,)), (64, 4, (False,))):
    dense(f'floats_{rows_}_by_6', rows_, 2, 6, 2, early=early_, smaller=1)
    dense(f'floats_{rows_}_by_' + ('8' if rows_ == 64 else '16'), rows_, 2, 8 if rows_ == 64 else 16, 2, early=early_, smaller=5)
dense('turned_16', 16, 4, 8, 2, head=128, early=(False,), smaller=3); dense('turned_32', 32, 4, 8, 2, smaller=3); dense('turned_64', 64, 2, 8, 2, early=(False,), smaller=3)
dense('turned_8_in_three', 8, 4, 8, 3, smaller=3); dense('turned_16_in_three', 16, 4, 8, 3, smaller=3); dense('turned_8_deep', 8, 4, 8, 3, 'deep')
for rows_ in (8, 16, 32, 48, 64): dense(f'turned_{rows_}_wide', rows_, 2 if rows_ > 32 else 4, 8, 2, 'wide'); dense(f'coded_{rows_}_wide', rows_, 4, 16 if rows_ < 32 else 8, 2, 'wide')
for rows_, early_ in ((8, (False, True)), (16, (False, True)), (32, (False,))): dense(f'coarse_{rows_}', rows_, 4, 8, 2, head=128, early=early_, smaller=3)
for rows_, early_ in ((8, (False, True)), (16, (False, True)), (32, (False, True)), (48, (False,))): dense(f'coded_{rows_}', rows_, 4, 16 if rows_ < 32 else 8, 2, early=early_, smaller=5)
dense('coded_8_deep', 8, 4, 8, 3, 'deep')


def wired(rng, bytes, op, waves=False, **how):
    """A ring whose send buffers have at least `bytes`, and the counters of a step. With `waves`, a collective in waves has begun."""
    r = Ring(rng, send=bytes, receive=64, aux=64, **how)
    if waves: r.write(r.state, 192, r.seq); r.write(r.state, 200, r.slot(r.seq), op, dtype=np.uint32)
    return r, Struct('QQQIII?3x', 'control', 'state', 'waves', waves, op, 5, not waves), [CONTROL, STATE, Slice('waves', 1), SLAB, op, 5, int(not waves), int(waves == 2)]


# The ring has a free buffer, none, or has failed. In waves, each has its columns after those of another, or one rank's after those of another.
WHOLE = [dict(), dict(m=1, last=2, rank=3), dict(fault=2), dict(failed=1), dict(credit=False, direct=0), dict(over=1)]
WAVES = [dict(waves=1), dict(waves=2, over=1), dict(waves=1, failed=1)]
for rows_, tall_, step_, early_ in ((8, 1, 16, (False, True)), (16, 1, 16, (False, True)), (32, 2, 16, (False,)), (64, 4, 8, (False,))):
    @test(f'sent_{rows_}', seeds=1, flips=12, handover=LAST, cases=[dict(m=rows_ - 3, early=early_[k % len(early_)]) | how for k, how in enumerate(WHOLE)] + [dict(m=rows_ - 3 + (rows_ == 64) * 7, early=early_[k % len(early_)], down=rows_ == 64 and k % 2 == 0) | how for k, how in enumerate(WAVES)])
    def _(rng, m, early, waves=0, down=False, over=0, rows=rows_, tall=tall_, step=step_, **how):
        n = HIDDEN if waves else 64; k = 32 * (step + 3); wide = 2 * k; across, high = n // 16, blocks(m, rows) + over; r, cpp, port = wired(rng, 4 * m * n + 64, OPS['sum'], waves, **how)
        b = r.buffers(x=fp8(rng, (m, k)), xs=scales(rng, (m, k // 32)), w=fp8(rng, (n, wide)), ws=scales(rng, (n // 32, wide // 32)), waves=counters(*range(16, 20)) if waves else counters(20))
        return r.sides(b, Call(f'rt_linear_mxfp8_tc_decode_p12_kernel<false, {tall}, 2, {step}, 2, 0, 512, {low(early)}, {rows}, (ds41::decode_fused::DenseLoad)0, {low(down)}>', (high, across) if down else (across, high), tall * 64, ['x', 'xs', 'w', 'ws', None, m, n, k, 0, k, wide, k, 0, n, 0, 0, None, None, None, None, None, None, cpp]),
                       Call(f'sent_{rows}' + soon(early), (high, across) if down else (across, high), tall * 64, [Slice(it) for it in ('x', 'xs', 'w', 'ws')] + port + [int(down), m, n, k // 32, 0, k // 32, wide // 32, k // 32, 0, n, 0, 0, 1]))


# The original has no kernel that sends 32 columns a block. The one with 16 makes the same sums, in twice as many blocks. Ours loads eight scales at once, so that the columns have to be a multiple of 256.
@test('sent_8_wide', seeds=1, flips=12, handover=LAST, cases=[dict(m=5, early=k % 2 == 1) | how for k, how in enumerate(WHOLE) if 'over' not in how])
def _(rng, m, early, **how):
    n = 128; k = 32 * 40; wide = 2 * k; r, cpp, port = wired(rng, 4 * m * n + 64, OPS['sum'], **how); b = r.buffers(x=fp8(rng, (m, k)), xs=scales(rng, (m, k // 32)), w=fp8(rng, (n, wide)), ws=scales(rng, (n // 32, wide // 32)), waves=counters(20))
    return r.sides(b, Call(f'rt_linear_mxfp8_tc_decode_p12_kernel<false, 1, 2, 16, 2, 0, 512, {low(early)}, 8, (ds41::decode_fused::DenseLoad)0, false>', (n // 16, 1), 64, ['x', 'xs', 'w', 'ws', None, m, n, k, 0, k, wide, k, 0, n, 0, 0, None, None, None, None, None, None, cpp]),
                   Call('sent_8_wide' + soon(early), (n // 32, 1), 128, [Slice(it) for it in ('x', 'xs', 'w', 'ws')] + port + [0, m, n, k // 32, 0, k // 32, wide // 32, k // 32, 0, n, 0, 0, 1]))


# To memory, or right to the ring: alone, or with blocks of another kernel, of which it comes last or not.
PROJECT = [dict(), dict(early=True), dict(sent=True, early=True), dict(sent=True, extra=3, counted=3, m=1), dict(sent=True, extra=3, counted=1, last=2, rank=3), dict(sent=True, fault=2), dict(sent=True, failed=1, over=1), dict(over=1, m=2)]
for rows_, tall_, load_, wide_, step_, stages_ in ((8, 1, 8, '', 16, 2), (16, 1, 8, '', 16, 2), (32, 2, 4, '', 8, 2), (8, 1, 4, 'deep', 16, 3), (8, 1, 4, 'wide', 16, 2), (16, 1, 4, 'wide', 16, 2), (32, 2, 4, 'wide', 16, 2), (48, 3, 4, 'wide', 16, 2), (64, 4, 4, 'wide', 16, 2)):
    @test(f'project_queries_{rows_}' + f'_{wide_}' * (wide_ != ''), seeds=1, flips=16, handover=LAST, cases=PROJECT, by_grid=('waves',))  # each block counts itself there
    def _(rng, m=None, early=False, sent=False, extra=0, counted=0, over=0, rows=rows_, tall=tall_, load=load_, wide=wide_, step=step_, stages=stages_, **how):
        m = m or rows - 3; q, v = 40, 24; k = 32 * (step * (stages + 1) + (0 if wide else 3)); r, _, _ = wired(rng, 2 * m * (q + v) + 64, 0, **how); waves = counters(21); waves[21] = counted
        b = r.buffers(x=fp8(rng, (m, k)), xs=scales(rng, (m, k // 32)), q=fp8(rng, (32 + 64, k)), qs=scales(rng, (3, k // 32)), v=fp8(rng, (64 + 32, k)), vs=scales(rng, (3, k // 32)), out=junk(rng, m * (q + v), np.uint16), sent=junk(rng, 1, np.uint64), waves=waves)
        count = 9999 if extra else 0; on = lambda name: name if sent else None; grid = ((q + v) // 8 + 1, 1 + over); names = ('x', 'xs', 'q', 'qs', 'v', 'vs')
        return r.sides(b, Call(f'rt_fused_qkv_shard_mxfp8_p12_kernel<{tall}, {load}, {step}, {stages}, {low(early)}, {rows}, (ds41::decode_fused::DenseLoad){dict(deep=1, wide=2).get(wide, 0)}>', grid, load * 32, [*names, 'out', m, q, v, k, 32, 64, Struct('QQQIIQQ', on('control'), on('state'), on('waves'), 5, extra, count, 'sent' if extra else None)]),
                       Call(f'project_queries_{rows}' + f'_{wide}' * (wide != '') + soon(early), grid, load * 32, [Slice(it) for it in (*names, 'out')] + [Slice('control', int(sent)), Slice('state', int(sent)), Slice('waves', int(sent)), SLAB, 5, extra, count, part('sent', extra > 0), m, q, v, k // 32, 32, 64]))


# ---------------------------------------------------------------- routes.rs
FAULTS, ROUTER_ROW = dict(g_fault_sink='sink'), 3 * 64 + 2  # where a report of a row goes: FaultSink::router_row


def gate(rng, m, kind, bad=()):
    """The scores of rows and a bias. Some experts tie, and the rows `bad` have too few scores that are numbers."""
    scores = np.abs(floats(rng, (m, 384), -4, 1)); scores[:, 100:110] = scores[:, 200:210]; bias = floats(rng, 384, -6, -1); bias[200:210] = bias[100:110]
    for row in bad: scores[row, 3:] = np.nan
    return dict(scores=scores, bias=bias if kind == 'F32' else (bias.view(np.uint32) >> 16).astype(np.uint16), sink=junk(rng, 3 * 64 + 3, np.uint32))


def lists(rng, m):
    """Places for the picks of `m` rows and the lists of the pairs."""
    n = 6 * m; it = dict(ids=n, weights=n, active=384, starts=385, rows=n, listed=n, places=n)
    return {k: junk(rng, v, np.float32 if k in ('weights', 'listed') else np.int32) for k, v in it.items()} | dict(slots=junk(rng, n, np.uint8), actives=junk(rng, 1, np.int32), work=junk(rng, 2, np.uint32), tap=junk(rng, n, np.uint16))


def either(name, kind): """A table for a Rust kernel, which has one parameter for f32 and one for bf16."""; return [part(name, kind == 'F32'), part(name, kind != 'F32')]
def counted(name, m): return Slice(name, dict(active=384, starts=385, actives=1, work=2).get(name, 6 * m))


for most_, threads_, early_ in ((16, 256, (False, True)), (64, 512, (False, True)), (128, 512, (False,)), (192, 512, (False,))):
    for sorts_ in (False, True):
        @test(f'pick_and_list_{most_}' + ('' if sorts_ else ' by scans'), cases=[dict(m=max(1, most_ - 3 - 9 * k), kind=('F32', 'BF16')[k % 2], early=early_[k % len(early_)], bad=(0, 2) if k == 1 else (), more=k != 2) for k in range(3)])
        def _(rng, m, kind, early, bad, more, most=most_, threads=threads_, sorts=sorts_):
            it = gate(rng, m, kind, bad) | lists(rng, m); if_ = lambda name: some(name, more)
            lists_ = ['ids', 'weights', 'active', 'starts', 'rows', 'listed', 'places']
            return it, Call(f'rt_router_topk6_csr_pdl_p15i_kernel<{low(early)}, {threads}, {most}, true, (ds41::decode_fused::RouterSelect){int(sorts)}>', 1, threads,
                            ['scores', 'bias', int(kind != 'F32')] + lists_ + [if_('slots'), 'actives', if_('work'), m, if_('tap')], sets=FAULTS if more else {}), \
                Call(f'pick_and_list_{most}' + soon(early), 1, threads, [Slice('scores')] + either('bias', kind) + [counted(n, m) for n in lists_] + [part('slots', more), counted('actives', m), counted('work', m) if more else part('work', False), m, part('tap', more),
                     Slice('sink', int(more), 4 * ROUTER_ROW)])



@test('route_row_in_96', cases=[dict(kind='F32'), dict(kind='BF16', early=True, more=False), dict(kind='F32', early=True, bad=True), dict(kind='BF16', bad=True, more=False)], handover=LAST)
def _(rng, kind, early=False, more=True, bad=False):
    k = 1536; it = picked(gate(rng, 1, kind), 'bias sink') | lists(rng, 1) | dict(x=bf16(rng, k, -6, 1), w=bf16(rng, (384, k), -6, 1), scores=junk(rng, 384, np.float32)); it['work'] = junk(rng, 27, np.uint32); it['work'][26] = 0
    if bad: it['w'][3:, 9] = 0x7FC0; it['w'][0, :] = it['w'][1, :]
    names = ['ids', 'weights', 'active', 'starts', 'rows', 'listed', 'places']
    return it, Call(f'rt_router_rides_96cta_fused_kernel<1, true, {low(early)}>', 96, (32, 4), ['x', 'w', 'bias', int(kind != 'F32'), 'scores'] + names + [some('slots', more), 'actives', 'work', 1, k], sets=FAULTS if more else {}), \
        Call('route_row_in_96' + soon(early), 96, (32, 4), [Slice('x'), Slice('w')] + either('bias', kind) + [Slice('scores')] + [Slice(n) for n in names] + [part('slots', more), Slice('actives'), Slice('work'), k, Slice('sink', int(more), 4 * ROUTER_ROW)])


# ---------------------------------------------------------------- normed.rs
def projections(rng, m, width):
    """Rows of bf16, of which one is zero, one has a number that is none, and one an infinite one."""
    x = bf16(rng, (m, width))
    if m > 1: x[1] = 0
    if m > 3: x[2, 9] = 0x7FC1; x[3, width - 5] = 0xFF80
    return x


def by_rank(m, q, v, world=4):
    """What each rank sends: its part of the numbers for the queries, and then that of the keys and values."""
    q, v = (np.split(it, world, 1) for it in (q, v)); return [np.concatenate([q[k].ravel(), v[k].ravel()]) for k in range(world)]


PROJECTED = [dict(m=5, way='gathered'), dict(m=4, way='own', kind='F32'), dict(m=6, way='ring', rank=0), dict(m=1, way='ring', rank=2, last=3, early=True), dict(m=4, way='ring', rank=3, last=2), dict(m=2, way='ring', failed=1), dict(m=4, way='gathered', early=True, kind='F32'), dict(m=4, way='gathered', close=True)]
for name_, registers_, world_ in ('norm_projections', True, 4), ('norm_projections_shared', False, 4), ('norm_projections_tp2', True, 2):
    @test(name_, cases=[it for it in PROJECTED if it.get('rank', 1) < world_] + [dict(m=8, way='ring', rank=1, last=2)] * (world_ == 2))
    def _(rng, m, way, kind='BF16', early=False, close=False, name=name_, registers=registers_, world=world_, **how):
        q, v, its, speeds = projections(rng, m, 1280), projections(rng, m, 512), turns(rng, m)['at'], turns(rng, 1)['speeds']
        if close: its[-1] = 641; close_turns_of_one(rng, v, its, speeds)
        parts = by_rank(m, q, v, world); bytes = 3584 // world * m; r = Ring(rng, send=bytes + 128, receive=bytes + 128, world=world, **how)
        if way == 'ring':
            slot = r.slot(r.seq)
            for k in range(world): at = r.place(slot, 'send') if k == r.rank else r.place(slot, 'receive', (k ^ r.rank) - 1); r.slab[at:at + bytes] = parts[k].view(np.uint8)
        own = way == 'own'; norm = lambda n: bf16(rng, n) if kind == 'BF16' or n == 1280 else floats(rng, n)
        b = r.buffers(gathered=np.concatenate(parts), queries=q if own else junk(rng, (m, 1280), np.uint16), values=v if own else junk(rng, (m, 512), np.uint16), qn=norm(1280), vn=np.full(512, 0x3F80, np.uint16) if close else norm(512), positions=its, speeds=speeds, codes=junk(rng, (m, 1280), np.uint8), shifts=junk(rng, (m, 40), np.uint8))
        given = 'gathered' if way == 'gathered' else None; ring = way == 'ring'
        return r.sides(b, Call(f'rt_fused_qkv_post_norms_pdl_p15i_kernel<{low(early)}, {low(registers)}, {world}>', (2, m + 1), 256, [given, 'queries', 'values', 'qn', 1, 'vn', int(kind != 'F32'), 'positions', 'speeds', 'codes', 'shifts', m, 1e-6, 'control' if ring else None, 'state' if ring else None]),
                       Call(name + soon(early), (2, m + 1), 256, [part('gathered', way == 'gathered'), Slice('state', int(ring)), SLAB, Slice('queries'), Slice('values'), Slice('qn')] + either('vn', kind) + [Slice('positions'), Slice('speeds'), Slice('codes'), Slice('shifts'), m, 1e-6]))


@test('unpack_qkv_tp2', cases=[dict(m=1, rank=0), dict(m=5, rank=1), dict(m=16, rank=0, last=2), dict(m=3, failed=1), dict(m=2, blocks=5)])
def _(rng, m, rank=1, blocks=None, **how):
    q, v = raw(rng, (m, 1280), np.uint16), raw(rng, (m, 512), np.uint16); parts = by_rank(m, q, v, 2); bytes = 1792 * m; r = Ring(rng, send=bytes + 128, receive=bytes + 128, world=2, rank=rank, **how); slot = r.slot(r.seq); blocks = blocks or min(48, -(-224 * m // 256))
    for k in range(2): at = r.place(slot, 'send') if k == rank else r.place(slot, 'receive', 0); r.slab[at:at + bytes] = parts[k].view(np.uint8)
    b = r.buffers(gathered=np.concatenate(parts), q=junk(rng, (m, 1280), np.uint16), kv=junk(rng, (m, 512), np.uint16)); failed = how.get('failed')
    # The original unpacks what a wait before it has put in one place, and which leaves it as it was if the ring has failed. Ours reads it where it came.
    return r.sides(b, Call('rt_unpack_qkv_ag_bf16<2>', blocks, 256, ['gathered', 'q', 'kv', 0 if failed else m, 1280, 512]), Call('unpack_qkv_tp2', blocks, 256, [STATE, SLAB, Slice('q', 160 * m), Slice('kv', 64 * m), m]))


# ---------------------------------------------------------------- ends.rs
def ended(rng, m, keep=True, spread=False, op='four_scatter', split=0, **how):
    """What the ranks sent for some rows, and all that a row's end reads and writes. A pair of bf16 also makes a good float."""
    names = 'x post mix pre norm after rms out codes scales'; r = Ring(rng, send=m * 20480, receive=2 * m * 10240 + 256, aux=m * 5120, data=bf16, **how); r.begin(OPS[op], rows=m, split=split)
    meeting = junk(rng, 31872, np.uint8); meeting[31104:31488] = 0; meeting[31488:] = raw(rng, 384); given = [n if n != 'out' or keep else None for n in names.split()]
    return r, r.buffers(meeting=meeting) | row_inputs(rng, m, names, spread), given, [Slice('out', None if keep else 0) if n == 'out' else own(n, m) for n in names.split()]


# The ways in which the parts come: the name here, the C++ kernel, its template arguments, and what the last collective was.
WAYS = {'floats': ('floats', 0, 'reduce4_f32', 'false', dict(op='sum')), 'floats in waves': ('floats', 1, 'reduce4_f32', 'true', dict(op='four_sum')),
        'quarters': ('quarters', 0, 'unpack_bf16ag', 'false, false, false', dict(op='scatter')), 'quarters in four waves': ('quarters', 1, 'unpack_bf16ag', 'true, false, false', dict()),
        'quarters in two waves': ('quarters', 2, 'unpack_bf16ag', 'false, true, false', dict(op='two', split=2560)), 'striped': ('striped', 0, 'unpack_bf16ag', 'false, true, true', dict(op='two', split=3840))}
ENDS = [dict(m=2, rank=0), dict(m=1, rank=1, last=2, keep=False), dict(m=3, rank=2, last=3), dict(m=1, rank=3, spread=True), dict(m=1, failed=1)]
for way_ in WAYS:
    for parts_ in 1, 10, 5:
        for early_ in (False, True) if parts_ > 1 else (False,):  # A block has a row only if there are more than 28, which never start early or come striped.
            if parts_ == 1 and way_ == 'striped': continue
            @test(f"end_{way_}{f' in {parts_}' if parts_ > 1 else ''}{' early' if early_ else ''}", seeds=1, handover=LAST if parts_ > 1 else None, cases=ENDS + [dict(m=2, split=k) for k in (4096, 3840, 2560) if 'two' in way_ or way_ == 'striped'])
            def _(rng, m, way=way_, parts=parts_, early=early_, **how):
                name, number, theirs, template, last = WAYS[way]; r, b, given, mine = ended(rng, m, **last | how); floats_ = [None] if name == 'floats' else []
                grid, block, suffix, some = (m + 1, 256, '', []) if parts == 1 else ((parts + 1, m + 1), 640 // parts, '_mcta', ['meeting'])
                return r.sides(b, Call(f"ds41_ring_{theirs}_fused_mhc_epilogue{suffix}_kernel<{low(early)}, {f'{parts}, ' if some else ''}{template}, 4>", grid, block, ['control', 'state', 0] + floats_ + given + some + [m, HIDDEN, 1e-6]),
                               Call(f"end_{name}{f'_in_{parts}' if some else ''}" + soon(early), grid, block, [STATE, SLAB] + mine + [Slice('meeting', 1)] * len(some) + [number, 1e-6]))


for waves_ in False, True:
    @test('end_after_wait' + ' for waves' * waves_, module='engine', seeds=1, hints=True, cases=[dict(rank=k, last=k + 1) for k in range(4)] + [dict(flags=2, keep=False), dict(settled=False), dict(failed=1), dict(fault=2), dict(land=dict(but=(1, 0))), dict(land=dict(but=(2, 1)), flags=2), dict(direct=0, land=dict(done=0)), dict(direct=0, land=dict(done=7)), dict(op='gather_bytes'), dict(op=5, land=dict(done=0))])
    def _(rng, waves=waves_, flags=1, op=None, land={}, **how):
        # The program launches one block. A second one does nothing, but in C++ the first then asks only for half of the lines, which shows if it waits.
        blocks = 1 if land else 2; r, b, given, mine = ended(rng, 1, **how); op = op or ('four_sum' if waves else 'sum'); r.begin(OPS.get(op, op), rows=1, flags=flags); r.land(**land)
        return r.sides(b, Call(f'ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<true, {low(waves)}, 4>', blocks, 256, ['control', 'state', 0, None] + given + [HIDDEN, 1e-6, 40]), Call('end_after_wait', blocks, 256, [CONTROL, STATE, SLAB] + mine + [1e-6, int(waves), 40]))


# ---------------------------------------------------------------- ahead.rs
def drafted(rng, base=130, primary=6, forks=((2, 3), (4, 1)), right=2, hit=None, follow=0, remaining=9, window=127, end=None, slot=1):
    """A plan, and the model's tokens. `forks` has the depth and the length of each. The first `right` drafted tokens are right, and then the fork `hit` has the next one and `follow` more. The model's token `end` ends the text."""
    rows = primary + sum(n for _, n in forks); tokens = rng.integers(2, 129280, 14); depth, places, lengths, at = [9] * 4, [0] * 4, [0] * 4, primary; model = rng.integers(2, 129280, 14)
    for k, (d, n) in enumerate(forks): depth[k], places[k], lengths[k] = d, at, n; at += n
    model[:right] = tokens[1:right + 1]
    if hit is not None: first = places[hit]; model[right] = tokens[first]; model[first:first + follow] = tokens[first + 1:first + 1 + follow]
    if end is not None: model[end] = 1
    span = max([primary] + [d + n + 1 for d, n in forks]); of_forks = [k for k in range(6) if k != slot][:4]
    plan = struct.pack('<40iQff', slot, base, remaining, 5, window, primary, rows, *tokens, 40, len(forks), span, *depth, *of_forks, *places, *lengths, int(rng.integers(1, 2 ** 63)), 0.7, 0.95)
    it = np.zeros(14, [('score', 'f8'), ('token', 'i4'), ('unused', 'i4')]); it['token'] = model; it['score'] = rng.normal(size=14)
    return plan, dict(winners=it.view(np.uint8), step=junk(rng, 6784, np.uint8)), span, of_forks


CHECKED = [dict(), dict(right=5), dict(right=2, hit=0, follow=2), dict(right=2, hit=0), dict(right=4, hit=1), dict(right=4, hit=1, remaining=3), dict(right=3, end=1), dict(right=0, forks=(), window=20, base=20, primary=2), dict(right=1, window=100, primary=8, forks=((1, 1), (0, 1), (6, 1), (1, 1)), hit=0), dict(right=2, hit=0, follow=2, end=7)]
@test('check_draft', cases=CHECKED + [dict(blk=7, protect=True), dict(blk=5, protect=True, right=5)])
def _(rng, blk=5, protect=False, **how):
    plan, b, *_ = drafted(rng, **how)
    return b, Call('verify_and_seed<ds41::runtime::DistributedArgmaxCandidate>', 2, 1, [plan, 'winners', blk, 128815, protect, 'step']), Call('check_draft', 2, 1, [plan, Slice('winners'), blk, 128815, int(protect), Slice('step', 1)])


TAKEN = [it | dict(base=base) for base in (130, 189) for it in (dict(), dict(right=5), dict(right=2, hit=0, follow=2), dict(right=2, hit=0, follow=1), dict(right=2, hit=0), dict(right=4, hit=1), dict(right=2, hit=0, follow=2, remaining=5), dict(right=4, remaining=3))]
@test('take_back', seeds=1, cases=TAKEN + [dict(right=2, hit=0, follow=2, less=True), dict(right=4, forks=()), dict(right=2, hit=0, follow=2, wrong='pages'), dict(right=2, hit=0, follow=2, wrong='carry'), dict(right=2, hit=0, follow=1, base=131, wrong='even'), dict(right=2, hit=0, follow=2, base=191, wrong='stride')])
def _(rng, less=False, wrong=None, layers=2, **how):
    plan, b, span, of_forks = drafted(rng, **how); slots, stride = 6, 4; base = how.get('base', 130); right, primary = how.get('right', 2), 6; n = slots * 3
    start = lambda slot: base if slot == 1 else base + right + 1
    even_at = np.array([(start(k // 3) + 1) // 2 * 2 + 2 * j for k in range(n) for j in range(8)], np.int32); length = base + min(right + 1 + (how.get('follow', 0) + 1 if how.get('hit') is not None else 0), how.get('remaining', 9)); carry_at = np.full(n, length - 1, np.int32)
    pages = rng.permutation(slots * 4 * stride).astype(np.int32); given = 2 if wrong == 'stride' else stride
    if wrong == 'pages': pages[(of_forks[0] * 4 + 3) * stride + base // 64] = -1
    if wrong == 'carry': carry_at[of_forks[0] * 3 + 1] = 5
    if wrong == 'even': even_at[(of_forks[0] * 3 + 2) * 8:][:8] = 5
    m = len(pages)
    b |= dict(ring=raw(rng, slots * layers * 65536, np.uint16), before=raw(rng, slots * layers * 16 * 512, np.uint16), carry=raw(rng, n * 512, np.uint32), score=raw(rng, n * 512, np.uint32), even=raw(rng, n * 4096, np.uint32), even_score=raw(rng, n * 4096, np.uint32),
              carry_at=carry_at, even_at=even_at, pages=pages, whole=raw(rng, 1 if less else m * 32768, np.uint16), index=raw(rng, 1 if less else m * 8192, np.uint16), packed=raw(rng, m * 64 * 288), packed_index=raw(rng, m * 4352))
    maybe = lambda it: None if less else it; some = lambda it: Slice(it, 0 if less else None); grid = span * layers + 7
    view = Struct('QQi4xQQQQQQQi4xQQQQ', 'ring', 'before', layers, 'carry', 'score', 'even', 'even_score', 'carry_at', 'even_at', 'pages', given, maybe('whole'), maybe('index'), 'packed', 'packed_index')
    return b, [Call('verify_and_seed<ds41::runtime::DistributedArgmaxCandidate>', 1, 1, [plan, 'winners', 5, 7, False, 'step']), Call('rollback<__nv_bfloat16>', grid, 256, [plan, 'step', view])], \
        [Call('check_draft', 1, 1, [plan, Slice('winners'), 5, 7, 0, Slice('step', 1)]), Call('take_back', grid, 256, [plan, Slice('step', 1), Slice('ring'), Slice('before'), layers, Slice('carry'), Slice('score'), Slice('even'), Slice('even_score'), Slice('carry_at'), Slice('even_at'), Slice('pages'), given, some('whole'), some('index'), Slice('packed'), Slice('packed_index')])]


@test('tell_verified')
def _(rng):
    b = dict(step=junk(rng, 6784, np.uint8), told=junk(rng, 1024, np.uint8))
    return b, Call('publish_verified<0>', 2, 1, ['step', 'told', 2 ** 40 + 7]), Call('tell_verified', 2, 1, [Slice('step', 1), Slice('told', 1), 2 ** 40 + 7]), (), dict(step={})


@test('tell_drafted', cases=[dict(first=5, all=7), dict(first=0, all=10), dict(first=5, all=5)])
def _(rng, first, all):
    b = dict(proposals=raw(rng, 480), told=junk(rng, 1024, np.uint8))
    return b, Call('publish_draft<0>', 2, 1, ['proposals', first, all, 'told', 2 ** 40 + 7]), Call('tell_drafted', 2, 1, [Slice('proposals', all), first, Slice('told', 1), 2 ** 40 + 7])


# ---------------------------------------------------------------- bringup.rs
@test('balance_logits', module='engine', pairs='one factor is a power of two, so the products are exact. One too small for that goes into a sum with the largest, which is 1')
def _(rng, m=3):
    return dict(logits=rng.normal(0, 3, (m, 16)).astype(np.float32), out=junk(rng, (m, 16), np.float32)), Call('ds41_mhc_sinkhorn20_kernel', m, 16, ['logits', 'out', m]), Call('balance_logits', m, 16, [Slice('logits'), Slice('out')])


@test('choose_six', module='engine', cases=[dict(), dict(ties=True), dict(none=True)])
def _(rng, ties=False, none=False, m=4):
    scores = rng.uniform(0, 2, (m, 384)).astype(np.float32); bias = rng.normal(0, 0.2, 384).astype(np.float32)
    if ties: scores, bias = np.round(scores * 4) / 4, np.round(bias * 4) / 4
    if none: scores[0] = 0; scores[1] = np.nan; scores[2, 5:] = -np.inf
    b = dict(scores=scores, bias=bias, ids=junk(rng, (m, 6), np.int32), weights=junk(rng, (m, 6), np.float32))
    return b, Call('ds41_canonical_router_topk6_kernel', m, 32, ['scores', 'bias', 'ids', 'weights', m]), Call('choose_six', m, 32, [Slice(n) for n in ('scores', 'bias', 'ids', 'weights')])


@test('list_pairs_of_six', module='engine', cases=[dict(used=5), dict(used=8), dict(used=20, loaded=0), dict(used=-3), dict(used=7, strange=True)])
def _(rng, used, loaded=8, strange=False, m=8):
    ids = np.sort(np.stack([rng.choice(24, 6, replace=False) * 16 for _ in range(m)]), 1).astype(np.int32)
    if strange: ids[2, 1], ids[3, 4] = -1, 384
    b = dict(ids=ids, weights=rng.uniform(0, 1, (m, 6)).astype(np.float32), used=i32(used), active=junk(rng, 6 * m, np.int32), starts=junk(rng, 6 * m + 1, np.int32), rows=junk(rng, 6 * m, np.int32), listed=junk(rng, 6 * m, np.float32), places=junk(rng, 6 * m, np.int32))
    return b, Call('ds41_device_pack_routed_pairs_devm_kernel', 1, 1, ['ids', 'weights', m, 'used', 6, 6 * m, loaded, 'active', 'starts', 'rows', 'listed', 'places']), \
        Call('list_pairs_of_six', 1, 1, [Slice('ids'), Slice('weights'), Slice('used'), loaded] + [Slice(n, 6 * m + (n == 'starts')) for n in ('active', 'starts', 'rows', 'listed', 'places')])


# ---------------------------------------------------------------- shared.rs
def shared_inputs(rng, m, inner, k, none=False):
    """Rows in e4m3 and bf16, the weights of the shared expert's two layers and of the router, and what they give."""
    it = dict(x=fp8(rng, (m, k)), xs=scales(rng, (m, k // 32), 118, 124))
    for name in ('gate', 'up'): it |= {name: fp8(rng, (inner, k)), name + 's': scales(rng, (inner // 32, k // 32), 118, 126)}
    if none: it['x'][-1, 40] = 0x7F  # no number
    it |= dict(sums=junk(rng, (2, m, inner), np.float32), arrived=np.zeros(inner // 32, np.uint32), codes=junk(rng, (m, inner), np.uint8), shifts=junk(rng, (m, inner // 32), np.uint8))
    floats_, router = bf16(rng, (m, k), -6, 0), bf16(rng, (384, k), -6, 1); router[5], router[6] = floats_[0], floats_[0] ^ 0x8000  # large sums
    return it | dict(floats=floats_, router=router, scores=junk(rng, (m, 384), np.float32))


SHARED = ['x', 'xs', 'gate', 'gates', 'up', 'ups', 'sums', 'arrived', 'codes', 'shifts']
for rows_, step_, stages_, early_ in ((8, 16, 2, (False, True)), (16, 16, 2, (False, True)), (32, 8, 2, (False,)), (48, 8, 2, (False,))):
    @test(f'shared_{rows_}', seeds=1, flips=16, handover=LAST, cases=[dict(m=rows_ - 3 * k, early=early_[k % len(early_)], none=k > 0) for k in range(2)])
    def _(rng, m, early, none, rows=rows_, step=step_, stages=stages_):
        inner, k = 64, 1536; it = picked(shared_inputs(rng, m, inner, k, none), ' '.join(SHARED))
        return it, Call(f'rt_shared_w1w3_swiglu_quant_144cta_p12_kernel<4, {step}, {stages}, {low(early)}, {rows}>', inner // 4 + 1, 128, SHARED + [m, inner, k]), Call(f'shared_{rows}' + soon(early), inner // 4 + 1, 128, [Slice(n) for n in SHARED] + [m, inner, k // 32])
for rows_, step_, stages_, early_ in ((8, 16, 2, (False, True)), (16, 8, 3, (False, True)), (32, 8, 2, (False,)), (48, 8, 2, (False,))):
    @test(f'shared_and_router_{rows_}', seeds=1, flips=16, handover=LAST, cases=[dict(m=rows_ - 3 * k, early=early_[k % len(early_)], none=k > 0) for k in range(2)])
    def _(rng, m, early, none, rows=rows_, step=step_, stages=stages_):
        inner, k = 32, 1536; it = shared_inputs(rng, m, inner, k, none); grid = 48 + inner // 4 + 1
        return it, Call(f'rt_binv_cosched_shared_w1w3_plus_router_p17e_kernel<{rows}, {step}, {stages}, {low(early)}, false, {4 if rows <= 32 else 3}, 8>', grid, 128, SHARED + [inner, 'floats', 'router', 0, 0, 'scores'] + [0] * 10 + [m, k]), \
            Call(f'shared_and_router_{rows}' + soon(early), grid, 128, [Slice(n) for n in SHARED] + [inner, Slice('floats'), Slice('router'), Slice('scores'), m, k // 32])
for name_, most_, exact_ in (('1', 1, True), ('6', 6, True), ('to_6', 6, False)):
    @test(f'shared_then_router_{name_}', seeds=1, flips=16, handover=LAST, cases=[dict(m=most_ - 2 * k * (not exact_), early=k > 0) for k in range(2)])
    def _(rng, m, early, name=name_, most=most_, exact=exact_):
        inner, k = 32, 1536; it = shared_inputs(rng, m, inner, k); grid = 96 + inner // 4 + 1
        return it, Call(f'rt_rides_shared_w1w3_plus_router_kernel<{most}, {low(exact)}, 8, {low(early)}>', grid, 128, SHARED + [inner, 'floats', 'router', 'scores', m, k]), \
            Call(f'shared_then_router_{name}' + soon(early), grid, 128, [Slice(n) for n in SHARED] + [inner, Slice('floats'), Slice('router'), Slice('scores'), m, k // 32])
for most_, exact_ in ((6, True), (8, False), (16, False)):
    @test(f'router_{most_}', seeds=1, cases=[dict(m=most_ - 2 * k * (not exact_), early=k > 0) for k in range(2)])
    def _(rng, m, early, most=most_, exact=exact_):
        n, k = 10, 640; it = dict(x=bf16(rng, (m, k), -6, 1), w=bf16(rng, (4 + n, k), -6, 1), scores=junk(rng, (m, n), np.float32))
        return it, Call(f'rt_router_gemv_p12_kernel<{most}, {low(exact)}, 4, {low(early)}>', 3, (32, 4), ['x', 'w', 'scores', m, n, k, 4]), Call(f'router_{most}' + soon(early), 3, (32, 4), [Slice(n) for n in it] + [m, n, k, 4])

    @test(f'project_floats_{most_}', seeds=1, cases=[dict(m=most_ - 2 * k * (not exact_), early=k > 0) for k in range(2)])
    def _(rng, m, early, most=most_, exact=exact_):
        n, k = 5, 3072; it = dict(x=bf16(rng, (m, k), -6, 1), w=bf16(rng, (n, k), -6, 1), y=junk(rng, (m, n), np.float32))
        return it, Call(f'rt_idx_weights_proj_cpasync_p12_kernel<{most}, {low(exact)}, {low(early)}>', n + 1, 128, ['x', 'w', 'y', m, n, k, 0.37]), Call(f'project_floats_{most}' + soon(early), n + 1, 128, [Slice(n) for n in it] + [m, n, k, 0.37])


# ---------------------------------------------------------------- engram.rs
def weighing(rng, name, kind, four): return {name: floats(rng, (4 if four else 1, HIDDEN), -3, 2) if kind == 'F32' else bf16(rng, (4 if four else 1, HIDDEN), -3, 2)}


for way_ in ('slow', 'fast', 'products'):
    @test('add_engram_rows' + dict(slow='', fast=' fast', products='_by_products')[way_], cases=[dict(four=True), dict(kind='BF16', gathered=True), dict(kind='BF16', four=True, images=True, m=2)])
    def _(rng, kind='F32', four=False, gathered=False, images=False, m=3, way=way_):
        streams, engram = bf16(rng, (m, 4, HIDDEN), -4, 2), bf16(rng, (4, 5, HIDDEN), -4, 2); streams[0, 1:3] = engram[2, 1:3] ^ np.uint16([[0], [0x8000]]) if gathered else 0
        it = dict(streams=streams, engram=engram) | weighing(rng, 'query', kind, four) | weighing(rng, 'key', kind, False) | dict(sources=i32(*[2, 0, 1][:m]), images=np.uint8([0, 1, 0][:m]))
        if gathered: it['key'] = np.full_like(it['key'], 0x3F80); it['query'] = it['key']
        given = ['query', int(kind != 'F32'), four, 'key', int(kind != 'F32'), False]; more = [some('sources', gathered), some('images', images)]; port = [part('sources', gathered), part('images', images)]; weights = either('query', kind) + either('key', kind)
        if way == 'products': it |= dict(products=floats(rng, (4 if four else 1, HIDDEN), -5, 3)); weights = [Slice('products')]
        cpp = Call('rt_engram_gate_add_kernel', (5, m + 1), 256, ['streams', 'engram'] + given + [m, HIDDEN, 1e-6] + more) if way == 'slow' else \
            Call(f'rt_engram_gate_add_fast_kernel<{low(way == "products")}>', (5, m + 1), 256, ['streams', 'engram', some('products', way == 'products'), four] + given + [m, HIDDEN, 1e-6] + more)
        return it, cpp, Call('add_engram_rows' + '_by_products' * (way == 'products'), (5, m + 1), 256, [Slice('streams'), Slice('engram')] + weights + [m, 1e-6] + port)


@test('multiply_weights', cases=[dict(kind='F32', four=True), dict(kind='BF16', four=False), dict(kind='BF16', four=True)])
def _(rng, kind, four):
    rows = 4 if four else 1; it = weighing(rng, 'query', kind, four) | weighing(rng, 'key', kind, False) | dict(products=junk(rng, (rows, HIDDEN), np.float32), inexact=np.zeros(1, np.uint32))
    return it, Call('rt_engram_weight_product_kernel', 3 * rows, 256, ['query', int(kind != 'F32'), four, 'key', int(kind != 'F32'), False, 'products', 'inexact', rows, HIDDEN]), \
        Call('multiply_weights', 3 * rows, 256, either('query', kind) + either('key', kind) + [Slice('products', rows * HIDDEN), Slice('inexact')])


@test('gather_coded')
def _(rng):
    n, k = 5, 6144; it = dict(x=bf16(rng, (9, k), -8, 6), which=i32(*rng.integers(0, 9, n)), codes=junk(rng, (n, k), np.uint8), scales=junk(rng, (n, k // 32), np.uint8)); it['x'][:, 7] = 0x7FC0; it['x'][:, 32:64] = 0
    return it, Call('rt_engram_gather_quant_mxfp8_kernel', n * k // 512 + 1, 128, ['x', 'which', 'codes', 'scales', n, k]), Call('gather_coded', n * k // 512 + 1, 128, [Slice('x'), Slice('which'), Slice('codes', n * k // 4), Slice('scales'), k // 32])


@test('decode_rows', module='engine', cases=[dict(), dict(every=True)])
def _(rng, every=False):
    n = 256 if every else 4; rows = raw(rng, (n, 264))
    # `every` scale with every code: 32 codes for eight scales in each row.
    if every: at = np.arange(256)[:, None]; rows[:, :256] = at % 8 * 32 + np.arange(256) % 32; rows[:, 256:] = at // 8 * 8 + np.arange(8)
    else: rows[0, :256] = np.arange(256); rows[0, 256:] = 127; rows[1, :256] = np.arange(256); rows[1, 256:] = [0, 1, 255, 254, 100, 120, 140, 135]
    return dict(rows=rows, out=junk(rng, (n, 256), np.uint16)), Call('rt_engram_dequant_264b_to_bf16_kernel', n + 1, 256, ['rows', 'out', np.uint64(n)]), \
        Call('decode_rows', n + 1, 256, [Slice('rows'), Slice('out', n * 256), n])


# ---------------------------------------------------------------- early.rs
@test('commit_staged')
def _(rng, slots=3):
    n = 5; rows = np.zeros((3, 64), np.int32); at = rng.permutation(slots * 128)[:n]; rows[0, :n] = rng.permutation(64)[:n]; rows[1, :n], rows[2, :n] = at // 128, at % 128; given = i32(n).tobytes() + rows.tobytes()
    it = dict(staged=junk(rng, (3, 64, 512), np.uint16)) | {name: junk(rng, (slots, 128, 512), np.uint16) for name in ('first', 'second', 'third')}
    return it, Call('rt_dspark_commit_staged_kernel', (n + 1, 3), 128, [given] + list(it)), Call('commit_staged', (n + 1, 3), 128, [given] + [Slice(name) for name in it])


@test('prefetch_early', hints=True, cases=[dict(), dict(parts=1), dict(stop=8)])
def _(rng, parts=3, stop=3):
    it = {name: junk(rng, 40 * 1000, np.uint8) for name in ('first', 'second', 'third')[:parts]} | dict(stop=np.uint32([stop])); heads = [(40, 1000, 640), (30, 1024, 1000), (17, 2000, 100)]
    return it, Call('rt_early_l2_prefetch_kernel', 1, 256, [Struct('QIII4x', name if k < parts else 0, *heads[k]) for k, name in enumerate(('first', 'second', 'third'))] + ['stop', 8]), \
        Call('prefetch_early', 1, 256, [Slice(name) if k < parts else Slice('first', 0) for k, name in enumerate(('first', 'second', 'third'))] + [np.uint32(heads).tobytes(), Slice('stop'), 8])


@test('stamp')
def _(rng): return dict(time=junk(rng, 1, np.uint64)), Call('stamp_kernel', 1, 1, ['time']), Call('stamp', 1, 1, [Slice('time')])


if __name__ == '__main__': main('streams')
