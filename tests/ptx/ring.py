"""The ring between the ranks, kernels/ring."""
from inputs import *
from ptx import At, Call, Slice, main, test


def blocks(n, most=256): return min(most if n != LONG else 1, max(1, -(-n // 1024)))


LONG = 11 * 1024 + 3  # With this many elements a block does what 256 share of a thousand times as many.
COUNTS = [dict(n=1), dict(n=1023), dict(n=5120), dict(n=LONG)]


@test('copy_floats', module='engine', cases=COUNTS)
def _(rng, n):
    b = dict(a=floats(rng, n), to=junk(rng, n, np.float32)); grid = blocks(n)
    return b, Call('ds41_ar_copy_f4_kernel', grid, 256, ['to', 'a', n]), Call('copy_floats', grid, 256, [Slice('a'), Slice('to')])


@test('add_floats', module='engine', cases=COUNTS)
def _(rng, n):
    b = dict(a=floats(rng, n), b=floats(rng, n), to=junk(rng, n, np.float32)); grid = blocks(n)
    return b, Call('ds41_ar_add_mapped_f32_kernel', grid, 256, ['to', 'a', 'b', n]), Call('add_floats', grid, 256, [Slice('a'), Slice('b'), Slice('to')])


@test('floats_to_bf16', module='engine', cases=COUNTS)
def _(rng, n):
    b = dict(a=floats(rng, n), to=junk(rng, n, np.uint16)); grid = blocks(n)
    return b, Call('ds41_ar_f32_to_bf16_kernel', grid, 256, ['to', 'a', n]), Call('floats_to_bf16', grid, 256, [Slice('a'), Slice('to')])


@test('bf16_to_floats', module='engine', cases=COUNTS)
def _(rng, n):
    b = dict(a=bf16(rng, n), to=junk(rng, n, np.float32)); grid = blocks(n)
    return b, Call('ds41_ar_bf16_to_f32_kernel', grid, 256, ['to', 'a', n]), Call('bf16_to_floats', grid, 256, [Slice('a'), Slice('to')])


@test('add_floats_to_bf16', module='engine', cases=COUNTS)
def _(rng, n):
    b = dict(a=floats(rng, n), b=floats(rng, n), to=junk(rng, n, np.uint16)); grid = blocks(n)
    return b, Call('ds41_ar_add_mapped_f32_to_bf16_kernel', grid, 256, ['to', 'a', 'b', n]), Call('add_floats_to_bf16', grid, 256, [Slice('a'), Slice('b'), Slice('to')])


@test('copy_bytes', module='engine', cases=[dict(n=n, off=off) for n in (LONG, 4096, 7) for off in (0, 4, 8, 1)])
def _(rng, n, off):
    b = dict(a=raw(rng, n + 16), to=junk(rng, n + 16, np.uint8)); grid = blocks(n)
    return b, Call('ds41_ar_copy_bytes_kernel', grid, 256, [At('to', off), At('a', 16 - off), n]), Call('copy_bytes', grid, 256, [Slice('a', n, 16 - off), Slice('to', n, off)])


THREE = [dict(n=(5120, 5120, 4096)), dict(n=(1027, 0, 2)), dict(n=(3, LONG, 1024))]


def three(rng, n, make, dtype):
    grid = (blocks(max(n)), 3); b = {f'a{k}': make(rng, max(n[k], 1)) for k in range(3)} | {f'to{k}': junk(rng, max(n[k], 1), dtype) for k in range(3)}
    return b, grid, [it for k in range(3) for it in (f'to{k}', f'a{k}', n[k])], [Slice(f'a{k}', n[k]) for k in range(3)] + [Slice(f'to{k}', n[k]) for k in range(3)]


@test('copy_three', module='engine', cases=THREE)
def _(rng, n): b, grid, cpp, port = three(rng, n, floats, np.float32); return b, Call('ds41_ar_copy3_f4_kernel', grid, 256, cpp), Call('copy_three', grid, 256, port)


@test('copy_three, unpack', module='engine', cases=THREE)
def _(rng, n): b, grid, cpp, port = three(rng, n, floats, np.float32); return b, Call('ds41_ar_unpack3_from_rx_kernel<false>', grid, 256, cpp), Call('copy_three', grid, 256, port)


@test('widen_three', module='engine', cases=THREE)
def _(rng, n): b, grid, cpp, port = three(rng, n, bf16, np.float32); return b, Call('ds41_ar_unpack3_from_rx_kernel<true>', grid, 256, cpp), Call('widen_three', grid, 256, port)


def four(rng, n, rank, dtype):
    b = {f'r{k}': floats(rng, n) for k in range(4)} | {f'tx{k}': junk(rng, n, dtype) for k in range(3)}; mine = f'r{rank}'
    return b, [*(f'r{k}' for k in range(4)), mine, 'tx0', 'tx1', 'tx2', n], [Slice(f'r{rank ^ 1}'), Slice(f'r{rank ^ 2}'), Slice(f'r{rank ^ 3}'), Slice(mine), Slice('tx0'), Slice('tx1'), Slice('tx2')]


FOUR = [dict(n=n, rank=rank) for n, rank in ((5120, 0), (1027, 1), (3, 2), (LONG, 3))]


@test('add_four', module='engine', cases=FOUR)
def _(rng, n, rank): b, cpp, port = four(rng, n, rank, np.float32); return b, Call('ds41_ar_add4_and_bcast3_kernel<false>', blocks(n), 256, cpp), Call('add_four', blocks(n), 256, port)


@test('add_four_send_bf16', module='engine', cases=FOUR)
def _(rng, n, rank): b, cpp, port = four(rng, n, rank, np.uint16); return b, Call('ds41_ar_add4_and_bcast3_kernel<true>', blocks(n), 256, cpp), Call('add_four_send_bf16', blocks(n), 256, port)


@test('clear_unused_rows', module='engine', cases=[dict(rows=0), dict(rows=3), dict(rows=5)])
def _(rng, rows, of=5):
    b = dict(rows=i32(rows), out=junk(rng, (of, HIDDEN), np.float32))
    return b, Call('ds41_bound_padded_rows_kernel', of, 256, ['out', 'rows', of, HIDDEN]), Call('clear_unused_rows', of, 256, [Slice('rows'), Slice('out'), HIDDEN])


def spread(work): return min(48, max(1, -(-work // 256)))


@test('join_rows', cases=[dict(rows=3, width=6400), dict(rows=1, width=1280), dict(rows=9, width=1280)])
def _(rng, rows, width):
    n = 4 * rows * width; b = dict(a=raw(rng, n, np.uint16), out=junk(rng, n, np.uint16)); grid = spread(n // 8)
    return b, Call('rt_unpack_rowshard_bf16', grid, 256, ['a', 'out', rows, width]), Call('join_rows', grid, 256, [Slice('a', n // 8), Slice('out', n // 8), rows, width // 8])


@test('join_q_and_kv', cases=[dict(rows=1), dict(rows=5), dict(rows=33)])
def _(rng, rows, q=320, kv=128):
    n = 4 * rows * (q + kv); b = dict(a=raw(rng, n, np.uint16), q=junk(rng, 4 * rows * q, np.uint16), kv=junk(rng, 4 * rows * kv, np.uint16)); grid = spread(n // 8)
    return b, Call('rt_unpack_qkv_ag_bf16', grid, 256, ['a', 'q', 'kv', rows, q, kv]), Call('join_q_and_kv', grid, 256, [Slice('a', n // 8), Slice('q', rows * q // 2), Slice('kv', rows * kv // 2), rows, q // 8, kv // 8])


if __name__ == '__main__': main('ring')
