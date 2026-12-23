"""The ring between the ranks, kernels/ring."""
from inputs import *
from ptx import At, Call, Slice, Struct, main, test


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


for name, template, block, most, wide in ('multiply_q_and_kv_16', '1, 1, 16', 32, 16, 8), ('multiply_q_and_kv_16_wide', '1, 2, 16', 64, 16, 16), ('multiply_q_and_kv_32', '2, 2, 8', 128, 32, 16):
    @test(name, seeds=1, flips=16, cases=[dict(rows=most - 9, rank=2), dict(rows=most, rank=0), dict(rows=1, rank=1)])
    def _(rng, rows, rank, q=64, kv=32, name=name, template=template, block=block, wide=wide):
        b = dict(x=fp8(rng, (rows, HIDDEN)), xs=scales(rng, (rows, 160)), q=fp8(rng, (4 * q, HIDDEN)), qs=scales(rng, (q // 8, 160)), kv=fp8(rng, (4 * kv, HIDDEN)), kvs=scales(rng, (kv // 8, 160)), out=junk(rng, rows * (q + kv), np.uint16)); grid = (q + kv) // wide
        return b, Call(f'rt_fused_qkv_shard_mxfp8_kernel<{template}>', grid, block, ['x', 'xs', 'q', 'qs', 'kv', 'kvs', 'out', rows, q, kv, HIDDEN, rank * q, rank * kv]), Call(name, grid, block, [*map(Slice, ('x', 'xs', 'q', 'qs', 'kv', 'kvs', 'out')), rows, q, kv, rank * q, rank * kv])


OPS = dict(sum=1, scatter=3, swap=4, prefill=6, gather=7, gather_bytes=8, swap_some=9, four_sum=10, four_scatter=11, two=12, first=13)
UNSET = 0xFFFFFFFF


class Ring:
    """The control block, the state and the slab of a rank. `last` collectives have been signalled since `first_seq`.
    By default the card is done with all of them, and the settings are in the state."""
    def __init__(self, rng, last=4, rank=1, first_seq=1000, send=4096, receive=4096, aux=1024, direct=1, settled=True, balance=1, balance_from=1024, fault=0, failed=0, credit=True, profile=0, compact=0):
        self.first, self.seq, self.rank = first_seq, first_seq + last & 2 ** 64 - 1, rank
        self.control, self.state = np.zeros(29312, np.uint8), np.zeros(640, np.uint8); each = send + 3 * receive + aux
        self.slab = raw(rng, 3 * each); self.links = {}; self.spans = dict(send=send, receive=receive, aux=aux); self.each = each
        self.write(self.control, 0, self.seq, self.first); self.write(self.control, 16, rank, 4, 3, fault, direct, balance, dtype=np.uint32); self.write(self.control, 40, balance_from)
        self.write(self.state, 0, self.seq, self.first); self.write(self.state, 16, rank, failed, dtype=np.uint32); self.write(self.state, 152, receive)
        self.write(self.state, 160, direct if settled else UNSET, balance if settled else 77, dtype=np.uint32); self.write(self.state, 144, balance_from if settled else 0); self.write(self.state, 448, profile, compact, dtype=np.uint32)
        for slot in range(3):
            self.write(self.control, self.at(slot, 280), *rng.integers(1, 2 ** 60, 10))
            for at, offset in [(24 + 8 * slot, 0)] + [(48 + 24 * slot + 8 * k, send + k * receive) for k in range(3)] + [(120 + 8 * slot, send + 3 * receive)]: self.links[at] = 'slab', slot * each + offset
        if credit:
            for seq in range(max(0, last - 2), last + 1): self.write(self.control, self.at((seq - 1) % 3, 384), self.first + seq)

    def write(self, to, at, *values, dtype=np.uint64): it = np.array([int(v) & 2 ** (8 * np.dtype(dtype).itemsize) - 1 for v in values], dtype).view(np.uint8); to[at:at + it.nbytes] = it
    def at(self, slot, offset=0): return 128 + slot * 9728 + offset
    def slot(self, seq): return ((seq - self.first & 2 ** 64 - 1) - 1) % 3
    def place(self, slot, what, k=0): return slot * self.each + dict(send=0, receive=self.spans['send'] + k * self.spans['receive'], aux=self.spans['send'] + 3 * self.spans['receive'])[what]
    def begin(self, op, seq=None, flags=1, rows=0, split=0):
        """Notes in the state what the last collective is, or another."""
        slot = self.slot(self.seq if seq is None else seq)
        for at, it in (168, op), (180, flags), (212, rows), (244, split): self.write(self.state, at + 4 * slot, it, dtype=np.uint32)
    def land(self, seq=None, but=None, done=None):
        """The card raises all flags of a collective but one: a pair of peer and rail, or 'own'. With `done` the CPU does, and says how it went."""
        seq = self.seq if seq is None else seq; slot = self.slot(seq); up = lambda at, k: self.write(self.control, self.at(slot, at + 128 * k), seq - (k == n))
        if done is not None: self.write(self.control, self.at(slot, 128), seq); self.write(self.control, self.at(slot, 136), done, dtype=np.uint32); return
        n = 0 if but == 'own' else -1
        for at, count in (512, 1), (3072, 4): [up(at, k) for k in range(count)]
        n = 2 * but[0] + but[1] if isinstance(but, tuple) else -1
        for at in 640, 1408: [up(at, k) for k in range(6)]
        n = 8 * but[0] + 2 * (but[2] if len(but) > 2 else 0) + but[1] if isinstance(but, tuple) else -1
        for at in 3584, 6656: [up(at, k) for k in range(24)]
    def buffers(self, **more): return dict(control=self.control, state=self.state, slab=self.slab) | more
    def sides(self, buffers, cpp, port, loose=()): return buffers, cpp, port, loose, dict(state=self.links)


CONTROL, STATE, SLAB = Slice('control', 1), Slice('state', 1), Slice('slab')
CREDITS = [dict(), dict(last=0), dict(last=2, settled=False), dict(credit=False), dict(fault=2), dict(last=1, fault=2), dict(failed=1), dict(settled=False, rank=3), dict(direct=0, credit=False), dict(settled=False, direct=0, credit=False), dict(first_seq=2 ** 64 - 3)]


@test('wait_for_credit', cases=CREDITS)
def _(rng, **how):
    r = Ring(rng, **how); return r.sides(r.buffers(), Call('ds41_ring_wait_send_credit_1thread_kernel', 1, 32, ['control', 'state', 40]), Call('wait_for_credit', 1, 32, [CONTROL, STATE, 40]))


@test('reserve', cases=[dict(clear=0)] + [dict(rank=k) for k in range(4)] + [dict(ranks=15, clear=63, at=1, ahead=2), dict(own=False), dict(ahead=0, which=5)] + CREDITS)
def _(rng, quarter=256, at=192, clear=64, ranks=8, ahead=1, own=True, which=1, **how):
    r = Ring(rng, **how); b = r.buffers(own=junk(rng, quarter, np.float32))
    return r.sides(b, Call('ds41_ring_reserve_tx_slot_kernel', 1, 32, ['control', 'state', which, quarter, at, clear, 'own' if own else None, 40, ranks, ahead]),
                   Call('reserve', 1, 32, [CONTROL, STATE, SLAB, Slice('own', None if own else 0), which, quarter, at, clear, ranks, ahead, 40]))


def reserve(r, which=1, ok=1, seq=None, slot=None):
    """Fills in a reservation for the next collective."""
    seq = r.seq + 1 if seq is None else seq; r.write(r.state, 256 + 64 * which, 0, r.rank); r.links[256 + 64 * which] = 'slab', r.place(r.slot(r.seq + 1), 'send')
    r.write(r.state, 268 + 64 * which, r.slot(seq) if slot is None else slot, ok, dtype=np.uint32); r.write(r.state, 280 + 64 * which, seq)


SIGNALS = [dict(), dict(reserved=1), dict(reserved=4), dict(reserved=1, ok=0), dict(reserved=1, seq=1003), dict(reserved=1, slot=0), dict(reserved=1, fault=2), dict(fault=2), dict(failed=1), dict(first_seq=2 ** 64 - 5)]


@test('signal', cases=SIGNALS)
def _(rng, reserved=-1, ok=1, seq=None, slot=None, **how):
    r = Ring(rng, **how); reserve(r, 1, ok, seq, slot)
    return r.sides(r.buffers(), Call('ds41_ring_signal_ready_kernel', 1, 1, ['control', OPS['prefill'], 12345, 4, 0x80000005, 'state', reserved]), Call('signal', 1, 1, [CONTROL, STATE, OPS['prefill'], 12345, 4, 0x80000005, reserved]))


@test('signal_band', cases=SIGNALS)
def _(rng, reserved=-1, ok=1, seq=None, slot=None, band=5, **how):
    r = Ring(rng, **how); reserve(r, 1, ok, seq, slot); r.state[480:608] = 0xA5
    return r.sides(r.buffers(), Call('ds41_ring_signal_ready_decoupled_kernel', 1, 1, ['control', OPS['prefill'], 12345, 4, 5, 'state', reserved, band]), Call('signal_band', 1, 1, [CONTROL, STATE, OPS['prefill'], 12345, 4, 5, reserved, band]))


@test('stage_floats', cases=[dict(n=5120), dict(n=1027, last=3), dict(n=LONG, last=2), dict(n=1000, off=4), dict(n=2560, failed=1)])
def _(rng, n, off=0, **how):
    r = Ring(rng, send=48 * 1024, **how); b = r.buffers(a=floats(rng, n + 4)); grid = blocks(n, 48)
    return r.sides(b, Call('ds41_ring_stage_tx_f32_kernel', grid, 256, ['control', At('a', off), n, 'state']), Call('stage_floats', grid, 256, [Slice('a', n, off), SLAB, STATE]))


@test('stage_quarters', cases=[dict(rank=k, last=k + 2) for k in range(4)] + [dict(quarter=2047, at=1021, count=1025), dict(failed=1), dict(grid=1)])
def _(rng, quarter=2560, at=1024, count=1536, grid=5, **how):
    r = Ring(rng, send=48 * 1024, **how); b = r.buffers(a=floats(rng, 4 * quarter))
    return r.sides(b, Call('ds41_ring_stage_prefill_rs_f32_kernel', grid, 256, ['control', 'a', quarter, at, count, 'state']), Call('stage_quarters', grid, 256, [Slice('a'), SLAB, STATE, quarter, at, count]))


for threads in (512, 1024):
    @test(f'send_floats_{threads}', cases=[dict(n=5120), dict(n=15360, last=2), dict(n=2999), dict(n=77, off=4), dict(n=77, fault=1), dict(n=77, failed=1), dict(n=5120, settled=False), dict(n=5120, first_seq=2 ** 64 - 4)])
    def _(rng, n, off=0, threads=threads, **how):
        r = Ring(rng, send=64 * 1024, **how); b = r.buffers(a=floats(rng, n + 4))
        return r.sides(b, Call('ds41_ring_stage_and_signal_f32_kernel', 1, threads, ['control', At('a', off), OPS['sum'], n, 0x80000005, 'state']), Call(f'send_floats_{threads}', 1, threads, [CONTROL, STATE, SLAB, Slice('a', n, off), OPS['sum'], 0x80000005]))


def waiting(rng, op, lag=0, begin=None, land=None, **how):
    r = Ring(rng, **how); seq = r.seq - lag; r.begin(OPS[op] if isinstance(op, str) else op, seq, **(begin or {})); r.land(seq, **(land or {})); return r


LANDED = [dict(), dict(flags=2), dict(flags=0), dict(rank=3, lag=1), dict(land=dict(but=(1, 0))), dict(land=dict(but=(2, 1))), dict(land=dict(but=(2, 1)), flags=0), dict(land=dict(but=(0, 1)), balance=0), dict(land=dict(but=(1, 1)), balance_from=10 ** 6),
          dict(fault=2), dict(failed=1), dict(settled=False), dict(settled=False, direct=0, land=dict(done=0)), dict(direct=0, land=dict(done=0)), dict(direct=0, land=dict(done=7)), dict(direct=0), dict(op=5, land=dict(done=0)), dict(first_seq=2 ** 64 - 3)]


# Collectives whose data come with flags, or without because they don't fit into the receive buffers in two halves.
FITS = [dict(op=op) for op in range(16)] + [dict(op=op, receive=receive, rows=rows, split=split) for receive in (10240, 10112, 24576) for rows in (1, 2, 3) for op, split in (('four_scatter', 0), ('two', 2560), ('two', 3840), ('two', 4096), ('two', 1280))] + [dict(op='scatter', n=n, receive=receive) for n, receive in ((2048, 4096), (2063, 4112), (2063, 4096))]


@test('wait_for_floats', cases=LANDED + FITS)
def _(rng, op='sum', n=5120, lag=0, flags=1, rows=0, split=0, **how):
    r = waiting(rng, op, lag, dict(flags=flags, rows=rows, split=split), **how); return r.sides(r.buffers(), Call('ds41_ring_wait_ready_1thread_kernel', 1, 32, ['control', n, 40, lag, 'state']), Call('wait_for_floats', 1, 32, [CONTROL, STATE, n, lag, 40]))


@test('wait_for_peer', cases=[dict(at=k) for k in range(3)] + [dict(at=2, land=dict(but=(1, 0)))] + LANDED)
def _(rng, op='prefill', n=5120, lag=0, flags=1, at=1, **how):
    r = waiting(rng, op, lag, dict(flags=flags), **how); return r.sides(r.buffers(), Call('ds41_ring_wait_one_peer_kernel', 1, 32, ['control', n, at, 40, lag, 'state']), Call('wait_for_peer', 1, 32, [CONTROL, STATE, n, at, lag, 40]))


@test('wait_for_band', cases=[dict(sent=0), dict(band=7, ago=2)] + [it for it in LANDED if 'lag' not in it and 'failed' not in it])
def _(rng, op='prefill', n=5120, flags=1, band=3, sent=1, ago=0, **how):
    r = waiting(rng, op, ago, dict(flags=flags), **how); r.write(r.state, 480 + 8 * band, r.seq - ago); r.write(r.state, 544 + 4 * band, sent, dtype=np.uint32); r.write(r.state, 576 + 4 * band, 9, dtype=np.uint32)
    return r.sides(r.buffers(), Call('ds41_ring_wait_ready_band_kernel', 1, 32, ['control', n, band, 40, 'state']), Call('wait_for_band', 1, 32, [CONTROL, STATE, n, band, 40]))


# With `early`, the flag that lets the next kernel start.
DECODE = LANDED + [dict(profile=1), dict(profile=1, lag=1), dict(profile=1, land=dict(but=(0, 0))), dict(flags=2 ** 31 + 1, profile=1), dict(flags=2 ** 31 + 1, direct=0, land=dict(done=0))]
# How large the two spans of weights are, whether there are heads of rows, and if the waiting warp asks for the weights itself.
FETCH = [dict(sizes=(40000, 0)), dict(sizes=(100, 300000), heads=True), dict(sizes=(5120, 1290), compact=1), dict(sizes=(5120, 12900), compact=1, land=dict(but=(1, 0))), dict(sizes=(50000, 5120), compact=1, lag=1), dict(sizes=(0, 5000), land=dict(but=(1, 0)), heads=True), dict(sizes=(300, 5000), failed=1), dict(sizes=(300, 5000), direct=0, land=dict(done=0)), dict(sizes=(9 << 20, 100))]


# The flag of one peer never comes, so that all is asked for before the wait gives up.
HINTS = [dict(sizes=sizes, heads=heads, compact=compact, land=dict(but=(1, 0))) for sizes, heads, compact in (((40000, 0), False, 0), ((129, 300000), True, 0), ((0, 5000), True, 0), ((5120, 1290), False, 1), ((5120, 12900), True, 1), ((9 << 20, 100), False, 0), ((100, 9 << 20), False, 1))]


def fetching(rng, name, theirs, op, n, sizes=(0, 0), heads=False, lag=0, flags=1, spins=40, **how):
    r = waiting(rng, op, lag, dict(flags=flags), **how); block = 256 if sum(sizes) else 32; b = r.buffers()
    if block == 32: return r.sides(b, Call(theirs, 1, 32, ['control', n, spins, lag, 'state', None, 0, None, 0, bytes(24)]), Call(name, 1, 32, [CONTROL, STATE, n, lag, spins]))
    b |= dict(first=raw(rng, max(sizes[0], 1)), second=raw(rng, max(sizes[1], 1)), heads=raw(rng, 7 * 5120)); rows, stride, head = (7, 5120, 1500) if heads else (0, 0, 0)
    span = Struct('Q4I', 'heads' if heads else None, rows, stride, head, 0)
    return r.sides(b, Call(theirs, 1, 256, ['control', n, spins, lag, 'state', 'first' if sizes[0] else None, sizes[0], 'second' if sizes[1] else None, sizes[1], span]),
                   Call(name + '_and_fetch', 1, 256, [CONTROL, STATE, Slice('first', sizes[0]), Slice('second', sizes[1]), Slice('heads', None if heads else 0), n, lag, rows, stride, head, spins]))


OWN = dict(land=dict(but='own')); ODD = dict(n=2050, balance_from=1024, land=dict(but=(1, 1)), rank=1)
for block, hints, cases in ('', False, DECODE + [OWN, ODD]), ('_and_fetch', False, FETCH + [it | dict(sizes=(0, 300)) for it in (OWN, ODD)]), ('_and_fetch, hints', True, HINTS):
    @test('wait_for_peers' + block, cases=cases, hints=hints)
    def _(rng, op='sum', n=20480, spins=2000 if hints else 40, **how): return fetching(rng, 'wait_for_peers', 'ds41_ring_wait_peer_flags_1thread_kernel', op, n, spins=spins, **how)

    @test('wait_for_quarters' + block, cases=cases, hints=hints)
    def _(rng, op='scatter', n=5120, spins=2000 if hints else 40, **how): return fetching(rng, 'wait_for_quarters', 'ds41_ring_wait_bf16ag_1thread_kernel', op, n, spins=spins, **how)


for early in False, True:
    @test('begin_waves' + '_early' * early, module='engine', cases=CREDITS + [dict(op='four_scatter', rows=9, flags=3)])
    def _(rng, op='four_sum', rows=4, flags=1, early=early, **how):
        r = Ring(rng, **how); return r.sides(r.buffers(), Call(f'ds41_ring_wormhole_begin_op_kernel<{str(early).lower()}>', 1, 32, ['control', 'state', OPS[op], rows, flags, 40]), Call('begin_waves' + '_early' * early, 1, 32, [CONTROL, STATE, OPS[op], rows, flags, 40]))


MANY = dict(rows=2, receive=65536)
WAVES = {'four': [dict(op='four_sum', rows=1), dict(op='four_sum', rows=1, land=dict(but=(1, 0, 2))), dict(op='four_sum', rows=1, land=dict(but='own')), dict(op='four_sum', rows=1, flags=0, land=dict(but=(1, 1, 3))), dict(op='four_scatter', **MANY), dict(op='four_scatter', land=dict(but=(2, 1)), **MANY),
                  dict(op='four_scatter', land=dict(but='own'), **MANY), dict(op='four_scatter', rows=1, receive=10112, land=dict(done=0)), dict(op='four_scatter', rows=2, balance_from=1281, land=dict(but=(0, 1)), receive=65536), dict(op='four_scatter', rows=2, balance_from=1280, land=dict(but=(0, 1)), receive=65536), dict(op='four_sum', rows=1, balance_from=5121, land=dict(but=(0, 1)))],
         'two': [dict(split=split, **MANY) for split in (2560, 3840, 4096)] + [dict(split=split, land=dict(but=but), **MANY) for split, but in ((2560, 'own'), (3840, 'own'), (3840, (2, 0, 1)), (4096, (1, 1, 1)), (4096, (1, 1, 0)), (2560, (0, 0, 3)))]
                + [dict(split=split, balance_from=size, land=dict(but=(1, 1, wave)), **MANY) for split, wave, sizes in ((2560, 0, (2560, 2561)), (4096, 1, (1024, 1025)), (3840, 1, (10240, 10241))) for size in sizes] + [dict(split=1280, land=dict(done=0), **MANY), dict(split=2560, land=dict(done=3), rows=9, receive=65536)]}
WAIT = [dict(fault=2), dict(failed=1), dict(settled=False, lag=1), dict(rank=3, first_seq=2 ** 64 - 3), dict(direct=0, land=dict(done=0)), dict(direct=0)]
for kind, early, block in ((kind, early, block) for kind in WAVES for early in (False, True) for block in ('', '_and_fetch', '_and_fetch, hints')):
    theirs = f'ds41_ring_wormhole_{dict(four="wait_waves", two="2wave_wait")[kind]}_1warp_kernel<{str(early).lower()}>'; ours = f'wait_for_{kind}_waves' + '_early' * early; first = WAVES[kind][0]
    if not block:
        @test(ours, module='engine', cases=WAVES[kind] + [first | it for it in WAIT])
        def _(rng, op='two', lag=0, rows=2, split=0, flags=1, theirs=theirs, ours=ours, kind=kind, **how):
            r = waiting(rng, op, lag, dict(flags=flags, rows=rows, split=split), **how); return r.sides(r.buffers(), Call(theirs, 1, 32, ['control', 'state', lag, 40, None, 0, None, 0, *[None] * (kind == 'two')]), Call(ours, 1, 32, [CONTROL, STATE, lag, 40]))
        continue
    missing = dict(land=dict(but=(1, 0, 0)))
    many = [first | missing | dict(sizes=sizes, cursor=cursor) for sizes in ((40000, 0), (129, 300000), (0, 5000), (28672, 28673)) for cursor in ((False, True) if kind == 'two' else (False,))]
    @test(ours + block, module='engine', hints=',' in block, cases=many if ',' in block else [first | dict(sizes=(300, 5000), settled=False), first | dict(sizes=(300, 5000), failed=1), first | dict(sizes=(300, 5000), direct=0, land=dict(done=0))] + [first | dict(sizes=(300, 5000), cursor=True)] * (kind == 'two'))
    def _(rng, sizes, cursor=False, op='two', lag=0, rows=2, split=0, flags=1, theirs=theirs, ours=ours, kind=kind, spins=2000 if ',' in block else 40, **how):
        r = waiting(rng, op, lag, dict(flags=flags, rows=rows, split=split), **how); b = r.buffers(first=raw(rng, max(sizes[0], 1)), second=raw(rng, max(sizes[1], 1)), cursor=junk(rng, 64, np.uint8))
        return r.sides(b, Call(theirs, 1, 256, ['control', 'state', lag, spins, 'first' if sizes[0] else None, sizes[0], 'second' if sizes[1] else None, sizes[1], *['cursor' if cursor else None] * (kind == 'two')]),
                       Call(ours + '_and_fetch', 1, 256, [CONTROL, STATE, Slice('first', sizes[0]), Slice('second', sizes[1]), Slice('cursor', int(cursor)), lag, spins]))


if __name__ == '__main__': main('ring')
