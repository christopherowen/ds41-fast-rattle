"""The dense layers and the MoE, kernels/moe."""
from inputs import *
from ptx import Call, Slice, main, test


# ---------------------------------------------------------------- linear.rs
KINDS = dict(plain=('false, 0', np.float32), bf16=('true, 0', np.uint16), chance=('false, 2', np.float32), index=('false, 3', np.float32))


def dense(rust, cpp, kind, block, tile, cases, inner=HIDDEN, **how):
    """A dense layer whose blocks have `tile` rows and columns of the result. `cases` are rows and columns."""
    first, out = KINDS[kind]
    @test(rust, cases=[dict(m=m, n=n) for m, n in cases], **how)
    def _(rng, m, n):
        b = dict(x=bf16(rng, (m, inner), -9, 2), w=bf16(rng, (n, inner), -9, 1), y=junk(rng, (m, n), out)); grid = (-(-n // tile[1]), -(-m // tile[0]))
        return b, Call(f'{cpp[0]}<{first}, {cpp[1]}>', grid, block, ['x', 'w', 'y', m, n, inner, 0.75, None]), Call(rust, grid, block, [Slice('x'), Slice('w'), Slice('y'), m, n, 0.75])


for kind in ('plain', 'bf16', 'chance', 'index'):
    end = '' if kind == 'plain' else f'_{kind}'; small, large = 'rt_linear_bf16_mma_smallm_kernel', 'rt_linear_bf16_mma_large_kernel'
    dense(f'linear_32x32{end}', (large, '32, 32, 2, 4'), kind, 256, (32, 32), [(37, 40), (5, 31)], flips=12)
    if kind == 'index': continue
    dense(f'linear_small{end}', (small, '64, 256'), kind, 256, (16, 64), [(16, 70), (3, 64), (21, 9)], flips=12)
    dense(f'linear_one_warp{end}', (small, '8, 32'), kind, 32, (16, 8), [(21, 13), (3, 8)], flips=12)
    dense(f'linear_64x128{end}', (large, '64, 128, 4, 2'), kind, 256, (64, 128), [(70, 131), (9, 60)], flips=12)
    dense(f'linear_128x128{end}', (large, '128, 128, 4, 2'), kind, 256, (128, 128), [(131, 130), (90, 77)], flips=12)
    for most, exact in ((1, 'true'), (4, 'false'), (6, 'true'), (8, 'false')):
        dense(f'linear_{most}_rows{end}' if most > 1 else f'linear_row{end}', ('rt_linear_bf16_gemv_multi_kernel', f'{most}, {exact}'), kind, (32, 4), (most, 4), [(most, 9)] + ([(most // 2 + 1, 4)] if exact == 'false' else []), flips=12)


# ---------------------------------------------------------------- coded.rs
def coded(rust, cpp, block, tile, m, n, k, seeds=1, flips=16, groups=1, last=None, codes=False, **how):
    """A layer of codes: some groups of `m` rows times `n` columns, with rows of weights before and after them."""
    wide = 'bf16' in rust; name = f"rt_linear_mxfp8_{cpp[0]}_kernel<{'true' if wide or codes else 'false'}{cpp[1]}>"
    @test(rust, seeds=seeds, flips=flips, **how)
    def _(rng):
        few = 'coded_one' in rust; before, left, groups_ = 32, 64, 1 if few else groups
        x_stride, w_columns, w_rows = k * groups_, k + 128, before + n * groups_ + 32; y_stride = n * groups_ + (0 if few else 32)
        b = dict(x=fp8(rng, (m, x_stride)), xs=scales(rng, (m, x_stride // 32)), w=fp8(rng, (w_rows, w_columns)), ws=scales(rng, (w_rows // 32, w_columns // 32)))
        first = ['x', 'xs', 'w', 'ws']; grid = (-(-n // tile[1]), -(-m // tile[0]), groups_); inner = [k // 32, before, left // 32, w_columns // 32]
        if codes: b |= dict(c=junk(rng, (m, y_stride), np.uint8), cs=junk(rng, (m, y_stride // 32), np.uint8)); out, end, mine = None, ['c', 'cs', False], ['c', 'cs']
        else: b |= dict(y=junk(rng, (m, y_stride), np.uint16 if wide else np.float32)); out, end, mine = 'y', [] if last is None else [None, None, last], ['y']
        strides = [] if few else [y_stride, n, n]; ours = [] if few else [x_stride // 32, k // 32]
        theirs = [] if few else [x_stride, k]
        return (b, Call(name, grid, block, [*first, out, m, n, k, before, left, w_columns, *theirs, *strides, *end]),
                Call(rust, grid, block, [*map(Slice, first), *map(Slice, mine), m, n, *inner, *ours, *strides, *([last] if last is not None and not wide and not codes else [])]))


for end in ('', '_bf16'):
    coded(f'coded_one{end}', ('gemv', ''), (32, 4), (1, 4), 3, 9, 1120)
    coded(f'coded_row{end}', ('gemv_multi', ', 1'), (32, 4), (1, 4), 1, 32, 640, groups=2)
    coded(f'coded_4_rows{end}', ('gemv_multi', ', 4'), (32, 4), (4, 4), 3, 32, 640, groups=2)
    coded(f'coded_8_rows{end}', ('gemv_multi', ', 8'), (32, 4), (8, 4), 7, 32, 640, groups=2)
    coded(f'coded_16x32{end}', ('mma_smallm', ', 32'), 128, (16, 32), 21, 64, 256, groups=2)
    coded(f'coded_16x64{end}', ('mma_smallm', ', 64'), 128, (16, 64), 13, 96, 256, groups=2)
    coded(f'coded_64x64{end}', ('mma_tiled', ', 64, 64, false'), 256, (64, 64), 70, 96, 256, groups=2, last=True)
    coded(f'coded_128x128{end}', ('mma_tiled', ', 128, 128, false'), 256, (128, 128), 140, 160, 320, last=False)
coded('coded_64x64_codes', ('mma_tiled', ', 64, 64, true'), 256, (64, 64), 70, 96, 256, groups=2, codes=True)
coded('coded_128x128_codes', ('mma_tiled', ', 128, 128, true'), 256, (128, 128), 140, 160, 320, codes=True)


if __name__ == '__main__': main('moe')
