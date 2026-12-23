"""The choice of a token, kernels/head."""
from inputs import *
from ptx import At, Call, Slice, main, test

# ---------------------------------------------------------------- tap.rs
def blocks_of_32(rng, rows, width):
    """bf16 rows whose groups of 32 have scales of their own, one of them all zeros, and an infinity and a NaN."""
    it = np.concatenate([bf16(rng, 32, k, k + 6) for k in rng.integers(-60, 60, rows * width // 32)]); it[32:64] = 0x8000; it[70] = 0x7F80; it[100] = 0xFFC1
    it[128:160] = rng.integers(0, 2, 32) << 15 | 0x7F7F; return it.reshape(rows, width)


def quantize(rng, picked, rows=3, width=1280):
    b = dict(x=blocks_of_32(rng, 5 if picked else rows, width), rows=i32(4, 0, 2), codes=junk(rng, (rows, width), np.uint8), scales=junk(rng, (rows, width // 32), np.uint8)); grid = -(-rows * width // 512)
    return b, Call(f'rt_act_quant_mxfp8_bf16_kernel<{"true" if picked else "false"}>', grid, 128, ['x', 'codes', 'scales', rows, width, 'rows' if picked else None]), \
        Call('quantize_chosen_rows' if picked else 'quantize_rows', grid, 128, [Slice('x')] + [Slice('rows')] * picked + [Slice('codes'), Slice('scales')] + [width // 32] * picked)


@test('quantize_rows')
def _(rng): return quantize(rng, False)
@test('quantize_chosen_rows')
def _(rng): return quantize(rng, True)


@test('gather_taps')
def _(rng, rows=3, width=3000):
    return dict(taps=junk(rng, (4, width), np.uint16), slots=i32(3, 0, 2), out=junk(rng, (rows, width), np.uint16)), Call('rt_gather_slot_taps_kernel', (2, 4), 256, ['taps', 'slots', 'out', rows, width]), \
        Call('gather_taps', (2, 4), 256, [Slice('taps'), Slice('slots'), Slice('out'), width // 8])


@test('publish_tokens', cases=[dict(wide=True, rows=32), dict(wide=False, rows=3), dict(wide=True, rows=3, grid=2)])
def _(rng, wide, rows, grid=1, step=2, first=5):
    words, most = 12 if wide else 4, 512; b = dict(records=junk(rng, (first + rows, words), np.int32), box=junk(rng, 16 + 3 * most, np.uint32))
    tokens, published = 64, 16
    return b, Call('rt_dspark_publish_step_toks_host_kernel', grid, 32, ['records', wide, first, rows, step, 'box']), \
        Call('publish_tokens', grid, 32, [Slice('records')] + [Slice('box', most, tokens + 4 * most * k) for k in range(3)] + [Slice('box', 1, published), words, 0 if wide else 2, first, rows, step])


if __name__ == '__main__': main('head')
