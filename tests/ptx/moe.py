"""The dense layers and the MoE, kernels/moe."""
from inputs import *
from ptx import Call, Slice, main, test


@test('linear_small', cases=[dict(m=16, n=70), dict(m=3, n=64), dict(m=21, n=9)])
def _(rng, m, n, k=5120):
    b = dict(x=bf16(rng, (m, k)), w=bf16(rng, (n, k)), y=junk(rng, (m, n), np.float32)); grid = (-(-n // 64), -(-m // 16))
    return b, Call('rt_linear_bf16_mma_smallm_kernel<false, 0, 64, 256>', grid, 256, ['x', 'w', 'y', m, n, k, 0.75, None]), Call('linear_small', grid, 256, [Slice('x'), Slice('w'), Slice('y'), Slice('y', 0), m, n, 0.75])


if __name__ == '__main__': main('moe')
