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


if __name__ == '__main__': main('moe')
