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
      pairs='the C++ has a turn of the loop by itself for an odd number of them, and 16 heads take two')
def _(rng, kernel, heads, bias, n=3):
    width = heads * 64; angle = rng.uniform(-3, 3, (n, 32)); apart = kernel.startswith('parts')
    b = dict(q=bf16(rng, (n, width)), k=bf16(rng, (n, width)), v=bf16(rng, (n, width)), qkv=bf16(rng, (n, 3 * width)), qb=bf16(rng, width), kb=bf16(rng, width), vb=bf16(rng, width), bias=bf16(rng, 3 * width),
             cos=np.cos(angle).astype(np.float32), sin=np.sin(angle).astype(np.float32), qh=junk(rng, (heads, n, 64), np.uint16), kh=junk(rng, (heads, n, 64), np.uint16), vh=junk(rng, (heads, n, 64), np.uint16))
    tail = ['cos', 'sin', 'qh', 'kh', 'vh', n] + ([] if kernel == '1214' else [heads])
    cpp = ['q', 'k', 'v'] + [some(k, bias is True or k[0] in (bias or '')) for k in ('qb', 'kb', 'vb')] + tail if apart else ['qkv', some('bias', bias)] + tail
    mine = [Slice(k) for k in ('q', 'k', 'v')] + [part(k, bias is True or k[0] in (bias or '')) for k in ('qb', 'kb', 'vb')] if apart else [Slice('qkv'), part('bias', bias)]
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


if __name__ == '__main__': main('streams')
