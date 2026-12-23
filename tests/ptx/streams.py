"""The model's four streams, the embedding and the vision encoder, kernels/streams."""
from inputs import *
from ptx import At, Call, Slice, main, test


def blocks(n, of=256): return -(-n // of)
def some(name, there): return name if there else None
def part(name, there): return Slice(name, None if there else 0)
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


@test('patch_angles', module='vision')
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


@test('split_heads', module='vision', cases=[dict(kernel=k, heads=h, bias=b) for k, h, b in (('1214', 16, True), ('1214', 16, False), ('sharded', 4, True), ('sharded', 16, False), ('parts_sharded', 4, True), ('parts_sharded', 4, False))])
def _(rng, kernel, heads, bias, n=3):
    width = heads * 64; angle = rng.uniform(-3, 3, (n, 32)); apart = kernel.startswith('parts')
    b = dict(q=bf16(rng, (n, width)), k=bf16(rng, (n, width)), v=bf16(rng, (n, width)), qkv=bf16(rng, (n, 3 * width)), qb=bf16(rng, width), kb=bf16(rng, width), vb=bf16(rng, width), bias=bf16(rng, 3 * width),
             cos=np.cos(angle).astype(np.float32), sin=np.sin(angle).astype(np.float32), qh=junk(rng, (heads, n, 64), np.uint16), kh=junk(rng, (heads, n, 64), np.uint16), vh=junk(rng, (heads, n, 64), np.uint16))
    tail = ['cos', 'sin', 'qh', 'kh', 'vh', n] + ([] if kernel == '1214' else [heads])
    cpp = ['q', 'k', 'v'] + [some(k, bias) for k in ('qb', 'kb', 'vb')] + tail if apart else ['qkv', some('bias', bias)] + tail
    mine = [Slice(k) for k in ('q', 'k', 'v')] + [part(k, bias) for k in ('qb', 'kb', 'vb')] if apart else [Slice('qkv'), part('bias', bias)]
    return b, Call(f'qkv_bias_split_rope_{kernel}_kernel', n, 256, cpp), Call('split_heads_parts' if apart else 'split_heads', n, 256, mine + [Slice(k) for k in ('cos', 'sin', 'qh', 'kh', 'vh')] + [n, heads])


@test('attend', module='vision', cases=[dict(sharded=False, n=38), dict(sharded=True, n=38), dict(sharded=True, n=33, bad=True), dict(sharded=False, n=5, bad=True)], flips=12)
def _(rng, sharded, n, bad=False):
    heads = 4 if sharded else 16
    b = dict(q=bf16(rng, (heads, n, 64), -3, 2), k=bf16(rng, (heads, n, 64), -3, 2), v=bf16(rng, (heads, n, 64)), out=junk(rng, (n, heads * 64), np.uint16))
    if bad: b['q'][1, 2, 7] = 0x7FC0
    return b, Call('flash_attn_noncausal_d64_sharded_kernel' if sharded else 'flash_attn_noncausal_d64_kernel', (blocks(n, 4), heads), 128, ['q', 'k', 'v', 'out', n] + ([heads] if sharded else [])), \
        Call('attend', (blocks(n, 4), heads), 128, [Slice('q'), Slice('k'), Slice('v'), Slice('out'), n, heads, sharded])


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
    return dict(parts=floats(rng, (4, m, width)), out=junk(rng, (m, width), np.uint16)), Call('rt_sp_wo_a2a_reduce4_to_bf16_kernel', blocks(m * width, 1024), 256, ['parts', 'out', m * width]), Call('add_ranks', blocks(m * width, 1024), 256, [Slice('parts'), Slice('out')])


def activations(rng, m): return dict(codes=junk(rng, (m, HIDDEN), np.uint8), scales=junk(rng, (m, 160), np.uint8), experts=junk(rng, (m, 6), np.int32), weights=junk(rng, (m, 6), np.float32))


@test('pack_activations', cases=[dict(wide=333), dict(wide=336)])
def _(rng, wide, m=3):
    n = blocks(m * wide); return dict(**activations(rng, m), packed=junk(rng, (m, wide * 16), np.uint8)), Call('rt_sp_pack_moe_ag_kernel', n, 256, ['codes', 'scales', 'experts', 'weights', 'packed', m, wide]), \
        Call('pack_activations', n, 256, [Slice(k) for k in ('codes', 'scales', 'experts', 'weights', 'packed')] + [m, wide])


@test('unpack_activations', cases=[dict(wide=333, own=1), dict(wide=336, own=-1)])
def _(rng, wide, own, m=7, stride=2):
    n = blocks(m * wide); return dict(packed=junk(rng, (4 * stride, wide * 16), np.uint8), **activations(rng, m)), Call('rt_sp_unpack_moe_ag_kernel', n, 256, ['packed', 'codes', 'scales', 'experts', 'weights', m, stride, own, wide]), \
        Call('unpack_activations', n, 256, [Slice(k) for k in ('packed', 'codes', 'scales', 'experts', 'weights')] + [m, wide, stride, own])


def ranges(rng, room, start=0):
    counts = i32(room, 0, 1, room - 1); return start + np.cumsum(np.concatenate([[0], counts[:-1]])).astype(np.int32), counts


@test('pack_streams')
def _(rng, room=3):
    firsts, counts = ranges(rng, room); m = int(counts.sum()); n = blocks(room * 2561)
    b = dict(streams=junk(rng, (m, 4 * HIDDEN), np.uint16), mixes=junk(rng, (m, 4), np.float32), packed=junk(rng, (4 * room, 40976), np.uint8), firsts=firsts, counts=counts)
    return b, Call('rt_sp_ced_pack_h4_ranges_kernel', (n, 4), 256, ['streams', 'mixes', 'packed', firsts.tobytes() + counts.tobytes(), room]), Call('pack_streams', (n, 4), 256, [Slice(k) for k in b] + [room])


@test('unpack_streams', cases=[dict(own=0, base=0), dict(own=-1, base=5)])
def _(rng, own, base, room=3):
    firsts, counts = ranges(rng, room, base); m = int(counts.sum()); n = blocks(room * 2561)
    b = dict(packed=junk(rng, (4 * room, 40976), np.uint8), streams=junk(rng, (m, 4 * HIDDEN), np.uint16), mixes=junk(rng, (m, 4), np.float32), firsts=firsts, counts=counts)
    return b, Call('rt_sp_ced_unpack_h4_ranges_kernel', (n, 4), 256, ['packed', 'streams', 'mixes', firsts.tobytes() + counts.tobytes(), room, base, own]), Call('unpack_streams', (n, 4), 256, [Slice(k) for k in b] + [room, base, own])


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


@test('project_narrow', cases=[dict(m=3), dict(m=11)])
def _(rng, m):
    it = projection(rng, m); it = dict(x=it['x'], rsqrt=it['rsqrt'], by=bf16(rng, (24, 4 * HIDDEN), -9, -5), mixes=junk(rng, (m, 24), np.float32))
    return it, Call('rt_mhc_project_smallm_bf16_kernel', (24, blocks(m, 8)), 256, ['x', 'by', 'rsqrt', 'mixes', m, 4 * HIDDEN]), Call('project_narrow', (24, blocks(m, 8)), 256, [Slice('x'), Slice('by'), Slice('rsqrt'), Slice('mixes')])


@test('project_wide', cases=[dict(m=3), dict(m=11)])
def _(rng, m):
    it = projection(rng, m); it = {k: it[k] for k in ('x', 'by', 'rsqrt')} | dict(mixes=junk(rng, (m, 24), np.float32))
    return it, Call('rt_mhc_project_smallm_f32_kernel<8, 1, 1, false>', (24, blocks(m, 8)), 256, ['x', 'by', 'rsqrt', 'mixes', m, 4 * HIDDEN] + balance_cpp(False)), Call('project_wide', (24, blocks(m, 8)), 256, [Slice('x'), Slice('by'), Slice('rsqrt'), Slice('mixes')])


@test('split_weights')
def _(rng):
    return dict(by=rng.normal(0, 0.01, (24, 4 * HIDDEN)).astype(np.float32), out=junk(rng, (80, 4, 3, 24, 64), np.uint16)), Call('rt_split_pack_hc_fn_f32_kernel', (80, 4), 192, ['by', 'out', HIDDEN]), Call('split_weights', (80, 4), 192, [Slice('by'), Slice('out')])


def in_8(name, rows, columns, exact, sizes):
    @test(name, seeds=1, flips=16, handover=LAST, cases=[dict(m=m, last=last) for m, last in sizes])
    def _(rng, m, last):
        it = projection(rng, m) | dict(parts=junk(rng, (m, 24, 8), np.float32)); grid = (24 // columns, blocks(m, rows), 8)
        return it, Call(f'rt_mhc_project_smallm_f32_kernel<{rows}, 8, {columns}, {str(exact).lower()}>', grid, 128, ['x', 'by', 'rsqrt', 'parts', m, 4 * HIDDEN] + balance_cpp(last)), \
            Call(name, grid, 128, [Slice('x'), Slice('by'), Slice('rsqrt'), Slice('parts'), m, part('arrived', last), Slice('factor'), Slice('offset'), Slice('before'), Slice('after'), Slice('matrix')])


in_8('project_row_in_8', 1, 1, True, [(1, True), (1, False)])
in_8('project_4_in_8', 4, 1, False, [(3, True), (4, False)])
in_8('project_6_in_8', 6, 1, True, [(6, True)])
in_8('project_8_in_8', 8, 1, False, [(5, True), (8, False)])
in_8('project_16_in_8', 16, 1, False, [(13, True)])
in_8('project_many_in_8', 8, 4, False, [(11, True), (17, False)])


def in_three(by):
    """The f32 weights as three bf16 terms, as `split_weights` orders them."""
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
            Call(name, grid, block, [Slice('x'), Slice('by'), Slice('parts'), m, part('arrived', last), Slice('rsqrt'), Slice('factor'), Slice('offset'), Slice('before'), Slice('after'), Slice('matrix')])


for it in (1, 2, 4, 6, 8):
    for split in (False, True): in_40(it, split, False, [(16 * it - 3, True), (16 * it, False)] if it < 4 else [(16 * it - 5, True)])
in_40(1, False, True, [(5, True), (16, True)])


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
    @test('project_and_norm' + ('' if floats_ else '_split'), seeds=1, flips=16, cases=[dict(m=19, keep=1), dict(m=16, keep=0, spread=True)])
    def _(rng, m, keep, spread=False, floats_=floats_):
        it = picked(tile_inputs(rng, m, floats=floats_, spread=spread), 'x pre by norm mixes out codes scales')
        return it, Call(f'rt_mhc_project_and_pre_mix_fused_hilo_kernel<{low(floats_)}>', blocks(m, 16), 128, ['x', 'pre', 'by', 'norm', 'mixes', 'out', 'codes', 'scales', m, HIDDEN, 1e-6, keep]), \
            Call('project_and_norm' + ('' if floats_ else '_split'), blocks(m, 16), 128, [Slice(n) for n in ('x', 'pre', 'by', 'norm', 'mixes', 'out', 'codes', 'scales')] + [m, 1e-6, keep])


def update_and_norm(narrow, floats_, exact):
    name = ('update_and_norm' if narrow else 'update_wide_and_norm') + ('' if floats_ else '_split') + ('_exact' if exact else '')
    cases = [dict(m=19, keep=1), dict(m=21, keep=0, spread=True)] + ([dict(m=37, keep=0, grid=2), dict(m=35, keep=1, grid=2, packed=True)] if exact else [])
    @test(name, seeds=1, flips=16, cases=cases)
    def _(rng, m, keep, spread=False, grid=None, packed=False):
        it = tile_inputs(rng, m, narrow, floats_, spread) | dict(packed=junk(rng, (m, 5328), np.uint8)); grid = grid or blocks(m, 16)
        cpp = ['x', 'sub', 'post', 'mix', 'pre', 'by', 'norm', some('after', not packed), 'mixes', 'out', some('codes', not packed), some('scales', not packed), m, HIDDEN, 1e-6, keep]
        return it, Call(f"rt_mhc_post_update_next_fused_{'p13e' if exact else 'hilo'}_kernel<{low(narrow)}, {low(floats_)}>", grid, 128, cpp + ([0, some('packed', packed), 5328] if exact else [])), \
            Call(name, grid, 128, [Slice(n) for n in ('x', 'sub', 'post', 'mix', 'pre', 'by', 'norm')] + [part('after', not packed), Slice('mixes'), Slice('out'), part('codes', not packed), part('scales', not packed), part('packed', packed), m, 1e-6, keep])


for it in range(8): update_and_norm(bool(it & 1), bool(it & 2), bool(it & 4))


def twice_inputs(rng, m, band, stride, **more):
    it = tile_inputs(rng, m, **more); return it | dict(post1=weights(rng, (m, 4)), mix1=weights(rng, (m, 16)), experts=bf16(rng, max(m, stride) * HIDDEN, -5, 2))


for floats_ in (False, True):
    @test('update_twice_and_norm' + ('' if floats_ else '_split'), seeds=1, flips=16, cases=[dict(m=19, keep=1), dict(m=21, keep=0, spread=True, band=2560), dict(m=37, keep=0, grid=2, band=1280, stride=40)])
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
@test('project_and_mix', seeds=1, flips=16, cases=[dict(m=35), dict(m=32, spread=True)])
def _(rng, m, spread=False):
    it = picked(tile_inputs(rng, m, spread=spread), 'x pre by mixes out') | dict(rms=junk(rng, m, np.float32))
    return it, Call('rt_mhc_project_and_pre_mix_fused_f32_kernel', blocks(m, 32), 256, ['x', 'pre', 'by', 'mixes', 'out', 'rms', m, HIDDEN, 1e-6]), \
        Call('project_and_mix', blocks(m, 32), 256, [Slice(n) for n in ('x', 'pre', 'by', 'mixes', 'out', 'rms')] + [m, 1e-6])


for narrow_ in (False, True):
    @test('update_and_mix' if narrow_ else 'update_wide_and_mix', seeds=1, flips=16, cases=[dict(m=35), dict(m=32, spread=True)])
    def _(rng, m, spread=False, narrow_=narrow_):
        names = ['x', 'sub', 'post', 'mix', 'pre', 'by', 'after', 'mixes', 'out', 'rms']; it = picked(tile_inputs(rng, m, narrow_, spread=spread) | dict(rms=junk(rng, m, np.float32)), ' '.join(names))
        return it, Call(f'rt_mhc_post_update_next_fused_f32_kernel<{low(narrow_)}>', blocks(m, 32), 256, names + [m, HIDDEN, 1e-6]), \
            Call('update_and_mix' if narrow_ else 'update_wide_and_mix', blocks(m, 32), 256, [Slice(n) for n in names] + [m, 1e-6])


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
        return it, Call(f'rt_mhc_post_update_rsqrt_premix_256t_p12_kernel<false, {low(early)}>', m + 1, 256, names + [m, HIDDEN, 1e-6]), Call('update_row_and_norm_short', m + 1, 256, [own(n, m) for n in names] + [1e-6])

    @test('update_part' + (' early' if early_ else ''), cases=ROWS)
    def _(rng, m, spread=False, early=early_):
        names = 'x sub post mix pre after out all some'; it = row_inputs(rng, m, names, spread); names = names.split()
        return it, Call(f'rt_mhc_post_update_phase1_96t_p15i_kernel<false, {low(early)}>', (9, m + 1), 96, names + [m, HIDDEN]), Call('update_part', (9, m + 1), 96, [own(n, m) for n in names])

    @test('norm_part' + (' early' if early_ else ''), cases=[dict(m=2), dict(m=1)])
    def _(rng, m, early=early_):
        names = ['mixed', 'norm', 'all', 'some', 'rms', 'out', 'codes', 'scales']; it = row_inputs(rng, m, 'norm rms out codes scales') | dict(mixed=bf16(rng, (m, HIDDEN), -5, 2))
        it |= dict(all=rng.uniform(1, 9, (m, 8)), some=rng.uniform(1, 9, (m, 8)))
        return it, Call(f'rt_mhc_post_update_phase2_48cta_pdl_p15i_kernel<{low(early)}>', (9, m + 1), 160, names + [m, HIDDEN, 1e-6]), Call('norm_part', (9, m + 1), 160, [own(n, m) for n in names] + [1e-6])


@test('update_row_and_norm', cases=ROWS)
def _(rng, m, spread=False):
    names = 'x sub post mix pre norm after rms out codes scales'; it = row_inputs(rng, m, names, spread); names = names.split()
    return it, Call('rt_mhc_post_update_rsqrt_premix_kernel<false>', m + 1, 256, names + [m, HIDDEN, 1e-6]), Call('update_row_and_norm', m + 1, 256, [own(n, m) for n in names] + [1e-6])


@test('mix_and_norm', cases=[dict(m=2, keep=1), dict(m=1, keep=0, spread=True)])
def _(rng, m, keep, spread=False):
    it = row_inputs(rng, m, 'x pre norm rms out codes scales', spread)
    return it, Call('rt_mhc_prefill_premix_kernel<false>', m + 1, 256, ['x', 0, 0, 0, 'pre', 'norm', 0, 'rms', 'out', 'codes', 'scales', m, 1e-6, keep]), \
        Call('mix_and_norm', m + 1, 256, [own(n, m) for n in it] + [1e-6, keep])


@test('update_mix_and_norm', cases=[dict(m=2, keep=1), dict(m=1, keep=0, spread=True)])
def _(rng, m, keep, spread=False):
    names = 'x sub post mix pre norm after rms out codes scales'; it = row_inputs(rng, m, names, spread)
    return it, Call('rt_mhc_prefill_premix_kernel<true>', m + 1, 256, names.split() + [m, 1e-6, keep]), Call('update_mix_and_norm', m + 1, 256, [own(n, m) for n in names.split()] + [1e-6, keep])


# ---------------------------------------------------------------- dense.rs
def turns(rng, m):
    """Positions of `m` rows, of which one is so large that its angles need all digits of pi, and the 32 speeds."""
    at = rng.integers(0, 100_000, m).astype(np.int32); at[-1] = 900_001; return dict(at=at, speeds=(1e4 ** (np.arange(32) / -32)).astype(np.float32))


def dense(name, rows, across, step, stages, load='', head=512, early=(False, True), smaller=0):
    """A kernel for tiles of `rows` rows and `across` times eight columns. `load` is how the weights come. `smaller` are the groups of a last step that has fewer."""
    end = name.split('_')[0]; tall = blocks(rows, 16); threads = tall * across * 32
    @test(name, seeds=2, flips=16, cases=[dict(early=it, m=m) for it, m in zip(early, (rows - 3, rows + (rows == 64 and not load)))])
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
            Call(name, grid, threads, [Slice(it) for it in ('x', 'xs', 'w', 'ws')] + out + [m, n, k // 32, 32, k // 32, wide // 32, groups * k // 32, k // 32, groups * n, n, n])


for rows_, tall_, early_ in ((8, 1, (False, True)), (16, 1, (False, True)), (32, 2, (False,)), (64, 4, (False,))):
    dense(f'floats_{rows_}_by_6', rows_, 2, 6, 2, early=early_, smaller=1)
    dense(f'floats_{rows_}_by_' + ('8' if rows_ == 64 else '16'), rows_, 2, 8 if rows_ == 64 else 16, 2, early=early_, smaller=5)
dense('turned_16', 16, 4, 8, 2, head=128, early=(False,), smaller=3); dense('turned_32', 32, 4, 8, 2, smaller=3); dense('turned_64', 64, 2, 8, 2, early=(False,), smaller=3)
dense('turned_8_in_three', 8, 4, 8, 3, smaller=3); dense('turned_16_in_three', 16, 4, 8, 3, smaller=3); dense('turned_8_deep', 8, 4, 8, 3, 'deep')
for rows_ in (8, 16, 32, 48, 64): dense(f'turned_{rows_}_wide', rows_, 2 if rows_ > 32 else 4, 8, 2, 'wide'); dense(f'coded_{rows_}_wide', rows_, 4, 16 if rows_ < 32 else 8, 2, 'wide')
for rows_, early_ in ((8, (False, True)), (16, (False, True)), (32, (False,))): dense(f'coarse_{rows_}', rows_, 4, 8, 2, head=128, early=early_, smaller=3)
for rows_, early_ in ((8, (False, True)), (16, (False, True)), (32, (False, True)), (48, (False,))): dense(f'coded_{rows_}', rows_, 4, 16 if rows_ < 32 else 8, 2, early=early_, smaller=5)
dense('coded_8_deep', 8, 4, 8, 3, 'deep')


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
                Call(f'pick_and_list_{most}', 1, threads, [Slice('scores')] + either('bias', kind) + [counted(n, m) for n in lists_] + [part('slots', more), counted('actives', m), counted('work', m) if more else part('work', False), m, part('tap', more),
                     Slice('sink', int(more), 4 * ROUTER_ROW)])


if __name__ == '__main__': main('streams')
