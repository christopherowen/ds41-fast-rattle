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
    b = dict(a=raw(rng, n, np.uint16), to=junk(rng, n, np.float32)); grid = blocks(n)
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
def _(rng, n): b, grid, cpp, port = three(rng, n, lambda rng, n: raw(rng, n, np.uint16), np.float32); return b, Call('ds41_ar_unpack3_from_rx_kernel<true>', grid, 256, cpp), Call('widen_three', grid, 256, port)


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
    return b, Call('rt_unpack_rowshard_bf16<4>', grid, 256, ['a', 'out', rows, width]), Call('join_rows', grid, 256, [Slice('a', n // 8), Slice('out', n // 8), rows, width // 8])


@test('join_q_and_kv', cases=[dict(rows=1), dict(rows=5), dict(rows=33)])
def _(rng, rows, q=320, kv=128):
    n = 4 * rows * (q + kv); b = dict(a=raw(rng, n, np.uint16), q=junk(rng, 4 * rows * q, np.uint16), kv=junk(rng, 4 * rows * kv, np.uint16)); grid = spread(n // 8)
    return b, Call('rt_unpack_qkv_ag_bf16<4>', grid, 256, ['a', 'q', 'kv', rows, q, kv]), Call('join_q_and_kv', grid, 256, [Slice('a', n // 8), Slice('q', rows * q // 2), Slice('kv', rows * kv // 2), rows, q // 8, kv // 8])


for name, template, block, most, wide in ('multiply_q_and_kv_16', '1, 1, 16', 32, 16, 8), ('multiply_q_and_kv_16_wide', '1, 2, 16', 64, 16, 16), ('multiply_q_and_kv_32', '2, 2, 8', 128, 32, 16):
    @test(name, seeds=1, flips=16, cases=[dict(rows=most - 9, rank=2), dict(rows=most, rank=0), dict(rows=1, rank=1)])
    def _(rng, rows, rank, q=64, kv=32, name=name, template=template, block=block, wide=wide):
        b = dict(x=fp8(rng, (rows, HIDDEN)), xs=scales(rng, (rows, 160)), q=fp8(rng, (4 * q, HIDDEN)), qs=scales(rng, (q // 8, 160)), kv=fp8(rng, (4 * kv, HIDDEN)), kvs=scales(rng, (kv // 8, 160)), out=junk(rng, rows * (q + kv), np.uint16)); grid = (q + kv) // wide
        return b, Call(f'rt_fused_qkv_shard_mxfp8_kernel<{template}>', grid, block, ['x', 'xs', 'q', 'qs', 'kv', 'kvs', 'out', rows, q, kv, HIDDEN, rank * q, rank * kv]), Call(name, grid, block, [*map(Slice, ('x', 'xs', 'q', 'qs', 'kv', 'kvs', 'out')), rows, q, kv, rank * q, rank * kv])


OPS = dict(sum=1, scatter=3, swap=4, prefill=6, gather=7, gather_bytes=8, swap_some=9, four_sum=10, four_scatter=11, two=12, first=13)
UNSET = 0xFFFFFFFF


def counters(*own):
    """`Waves` as a kernel finds it. The words that the C++ one counts in are 0. The others have what other kernels count there, so ours must not use them, and has to leave
    them as they are. Without that, nobody sees if it counts in the wrong word, since the last block sets it back to 0."""
    it = np.random.default_rng(32).integers(1, 2 ** 31, 32).astype(np.uint32); it[list(own)] = 0; return it


class Control(np.ndarray):
    """The control block. It knows its ring, so that `ptx.outside` can ask which flags the CPU and the card raised."""


class Ring:
    """The control block, the state and the slab of a rank. `last` collectives have been signalled since `first_seq`.
    By default the card is done with all of them, and the settings are in the state."""
    def __init__(self, rng, last=4, rank=1, first_seq=1000, send=4096, receive=4096, aux=1024, direct=1, settled=True, balance=1, balance_from=1024, fault=0, failed=0, credit=True, profile=0, compact=0, data=raw, world=4):
        self.first, self.seq, self.rank = first_seq, first_seq + last & 2 ** 64 - 1, rank
        self.control, self.state = np.zeros(29312, np.uint8).view(Control), np.zeros(640, np.uint8); self.control.ring = self; self.wanted = {}; self.cables = balance == 2 and world == 2; each = send + 3 * receive + aux
        self.slab = data(rng, 3 * each // (4 if data is floats else 2 if data is bf16 else 1)).view(np.uint8); self.links = {}; self.spans = dict(send=send, receive=receive, aux=aux); self.each = each
        self.write(self.control, 0, self.seq, self.first); self.write(self.control, 16, rank, world, 3, fault, direct, balance, dtype=np.uint32); self.write(self.control, 40, balance_from)
        self.write(self.state, 0, self.seq, self.first); self.write(self.state, 16, rank, failed, dtype=np.uint32); self.write(self.state, 152, receive)
        self.write(self.state, 160, direct if settled else UNSET, balance if settled else 77, dtype=np.uint32); self.write(self.state, 144, balance_from if settled else 0); self.write(self.state, 448, profile, compact, dtype=np.uint32)
        # With two or three ranks the original's kernels tell its CPU side in `rx_consumed_seq` that the slot before has been read. Our CPU side lets
        # the others write to a slot when this rank has begun the next collective there, and doesn't look at that word (mover-ring/src/serve.rs).
        if world < 4: self.control.spared = [(self.at(slot, 8), 8) for slot in range(3)]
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
        seq = self.seq if seq is None else seq; slot = self.slot(seq); self.wanted[slot] = seq; up = lambda at, k: self.write(self.control, self.at(slot, at + 128 * k), seq - (k == n))
        if done is not None: self.write(self.control, self.at(slot, 128), seq); self.write(self.control, self.at(slot, 136), done, dtype=np.uint32); return
        n = 0 if but == 'own' else -1
        for at, count in (512, 1), (3072, 4): [up(at, k) for k in range(count)]
        n = 2 * but[0] + but[1] if isinstance(but, tuple) else -1
        for at in 640, 1408: [up(at, k) for k in range(6)]
        n = 8 * but[0] + 2 * (but[2] if len(but) > 2 else 0) + but[1] if isinstance(but, tuple) else -1
        for at in 3584, 6656: [up(at, k) for k in range(24)]
    def handed(self):
        """Which flags the CPU and the card have for the GPU, {place in the control block: whether it's up}, and which bytes of the slab they wrote or read before they
        raise them: (place, size, whether they read them, [(flag, whether a launch that looks at it must do so before it touches the bytes)])."""
        flags, spans = {}, []
        def flag(slot, offset):
            at = self.at(slot, offset); left = int(self.control[at:at + 8].view(np.uint64)[0]) - self.wanted.get(slot, last[slot]); flags[at] = (left + 2 ** 63) % 2 ** 64 >= 2 ** 63; return at
        last = {self.slot(seq): seq for seq in (self.first + k for k in range(max(1, (self.seq - self.first) % 2 ** 64 - 2), (self.seq - self.first) % 2 ** 64 + 1))}
        for slot in sorted({*last, *self.wanted}):
            done = flag(slot, 128), True
            for k in range(3):
                arrived = [(flag(slot, 640 + 128 * rail), True) for rail in (range(4) if self.cables and k == 0 else (2 * k, 2 * k + 1))]; first = [(flag(slot, 1408 + 128 * (2 * k + rail)), False) for rail in range(2)]
                waves = [(flag(slot, at + 128 * (8 * k + it)), False) for at in (3584, 6656) for it in range(8)]; spans.append((self.place(slot, 'receive', k), self.spans['receive'], False, [done, *arrived, *first, *waves]))
            spans.append((self.place(slot, 'aux'), self.spans['aux'], False, [done, (flag(slot, 512), True), *((flag(slot, 3072 + 128 * wave), False) for wave in range(4))]))
            if slot in last: spans.append((self.place(slot, 'send'), self.spans['send'], True, [(flag(slot, 384), True)]))
        return flags, [it for it in spans if it[1]]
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


STAGED = [dict(n=5120), dict(n=1027, last=3), dict(n=LONG, last=2), dict(n=1000, off=4), dict(n=2560, failed=1), dict(n=5, last=0), dict(n=2560, off=8)]
for name, theirs, make, size in ('stage_floats', 'f32', floats, 4), ('stage_bf16', 'bf16', bf16, 2), ('stage_bytes', 'bytes', raw, 1):
    @test(name, cases=STAGED)
    def _(rng, n, off=0, name=name, theirs=theirs, make=make, size=size, **how):
        r = Ring(rng, send=48 * 1024, **how); b = r.buffers(a=make(rng, n + 16)); grid = blocks(n, 48)
        return r.sides(b, Call(f'ds41_ring_stage_tx_{theirs}_kernel', grid, 256, ['control', At('a', off), n, 'state']), Call(name, grid, 256, [Slice('a', n, off), SLAB, STATE]))


@test('stage_bytes_wide', cases=[dict(n=16 * 5000, grid=2), dict(n=16 * 2048, grid=1, last=2), dict(n=16 * 2049, grid=3), dict(n=16 * 300, grid=1), dict(n=4096, grid=1, failed=1)])
def _(rng, n, grid, **how):
    r = Ring(rng, send=96 * 1024, **how); b = r.buffers(a=raw(rng, n)); return r.sides(b, Call('ds41_ring_stage_tx_bytes_wide_kernel', grid, 256, ['a', n, 'state']), Call('stage_bytes_wide', grid, 256, [Slice('a'), SLAB, STATE]))


@test('stage_quarters', cases=[dict(rank=k, last=k + 2) for k in range(4)] + [dict(quarter=2047, at=1021, count=1025), dict(failed=1), dict(grid=1)])
def _(rng, quarter=2560, at=1024, count=1536, grid=5, **how):
    r = Ring(rng, send=48 * 1024, **how); b = r.buffers(a=floats(rng, 4 * quarter))
    return r.sides(b, Call('ds41_ring_stage_prefill_rs_f32_kernel', grid, 256, ['control', 'a', quarter, at, count, 'state']), Call('stage_quarters', grid, 256, [Slice('a'), SLAB, STATE, quarter, at, count]))


SENT = [dict(n=5120), dict(n=15360, last=2), dict(n=2999), dict(n=77, off=4), dict(n=77, fault=1), dict(n=77, failed=1), dict(n=5120, settled=False), dict(n=5120, first_seq=2 ** 64 - 4), dict(n=5120, off=4), dict(n=5120, off=8)]
for kind, make, size, threads in [('floats', floats, 4, 512), ('floats', floats, 4, 1024), ('bf16', bf16, 2, 512)] + [('bytes', raw, 1, k) for k in (32, 256, 512)]:
    @test(f'send_{kind}_{threads}', cases=SENT)
    def _(rng, n, off=0, kind=kind, make=make, size=size, threads=threads, **how):
        r = Ring(rng, send=64 * 1024, **how); b = r.buffers(a=make(rng, n + 16)); op = OPS['gather_bytes'] if kind == 'bytes' else OPS['sum']
        cpp = Call('ds41_ring_stage_and_signal_bytes_1cta_kernel', 1, threads, ['control', At('a', off), n, 0x80000005, 'state']) if kind == 'bytes' else Call(f'ds41_ring_stage_and_signal_{dict(floats="f32", bf16="bf16")[kind]}_kernel', 1, threads, ['control', At('a', off), op, n, 0x80000005, 'state'])
        return r.sides(b, cpp, Call(f'send_{kind}_{threads}', 1, threads, [CONTROL, STATE, SLAB, Slice('a', n, off), op, 0x80000005]))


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
for kind, early, block in ((kind, early, block) for kind in WAVES for early in ('', '_early', '_then_early')[:3 if kind == 'two' else 2] for block in ('', '_and_fetch', '_and_fetch, hints')):
    theirs = f'ds41_ring_wormhole_{dict(four="wait_waves", two="2wave_wait")[kind]}_1warp_kernel<{str(bool(early)).lower()}>'; ours = f'wait_for_{kind}_waves' + early; first = WAVES[kind][0]
    why = 'its launch leaves out the attribute with which a kernel starts before the last one has ended' if early == '_then_early' else ''
    if not block:
        @test(ours, module='engine', early=why, cases=WAVES[kind] + [first | it for it in WAIT])
        def _(rng, op='two', lag=0, rows=2, split=0, flags=1, theirs=theirs, ours=ours, kind=kind, **how):
            r = waiting(rng, op, lag, dict(flags=flags, rows=rows, split=split), **how); return r.sides(r.buffers(), Call(theirs, 1, 32, ['control', 'state', lag, 40, None, 0, None, 0, *[None] * (kind == 'two')]), Call(ours, 1, 32, [CONTROL, STATE, lag, 40]))
        continue
    missing = dict(land=dict(but=(1, 0, 0)))
    many = [first | missing | dict(sizes=sizes, cursor=cursor) for sizes in ((40000, 0), (129, 300000), (0, 5000), (28672, 28673)) for cursor in ((False, True) if kind == 'two' else (False,))]
    @test(ours + block, module='engine', early=why, hints=',' in block, cases=many if ',' in block else [first | dict(sizes=(300, 5000), settled=False), first | dict(sizes=(300, 5000), failed=1), first | dict(sizes=(300, 5000), direct=0, land=dict(done=0))] + [first | dict(sizes=(300, 5000), cursor=True)] * (kind == 'two'))
    def _(rng, sizes, cursor=False, op='two', lag=0, rows=2, split=0, flags=1, theirs=theirs, ours=ours, kind=kind, spins=2000 if ',' in block else 40, **how):
        r = waiting(rng, op, lag, dict(flags=flags, rows=rows, split=split), **how); b = r.buffers(first=raw(rng, max(sizes[0], 1)), second=raw(rng, max(sizes[1], 1)), cursor=junk(rng, 64, np.uint8))
        return r.sides(b, Call(theirs, 1, 256, ['control', 'state', lag, spins, 'first' if sizes[0] else None, sizes[0], 'second' if sizes[1] else None, sizes[1], *['cursor' if cursor else None] * (kind == 'two')]),
                       Call(ours + '_and_fetch', 1, 256, [CONTROL, STATE, Slice('first', sizes[0]), Slice('second', sizes[1]), Slice('cursor', int(cursor)), lag, spins]))


def received(rng, bytes, extra=0, **how): return Ring(rng, send=bytes + 1024, receive=bytes + 128 + extra, aux=bytes + 1024, **how)


RANKS = [dict(rank=0, last=2), dict(rank=1), dict(rank=2, last=3), dict(rank=3, lag=1)]


@test('add_quarters', cases=RANKS + [dict(count=1001, quarter=1024), dict(extra=4), dict(at=516, off=8), dict(failed=1)])
def _(rng, quarter=2048, at=512, count=1280, lag=0, extra=0, off=0, **how):
    r = received(rng, 4 * count, extra, data=floats, **how); b = r.buffers(a=floats(rng, 4 * quarter), out=junk(rng, quarter + 8, np.uint16)); at = 0 if count + at > quarter else at; grid = blocks(count, 48)
    return r.sides(b, Call('ds41_ring_reduce_rs_f32_to_bf16_kernel', grid, 256, ['control', 'a', At('out', off), quarter, at, count, lag, 'state']), Call('add_quarters', grid, 256, [STATE, SLAB, Slice('a'), Slice('out', quarter, off), quarter, at, count, lag]))


STRIDED = [dict(stride=1280, columns=320, first=640), dict(stride=1280, columns=320, first=960, split=3), dict(stride=641, columns=320, first=5, split=2), dict(stride=640, columns=160, first=0, extra=4, split=6), dict(stride=640, columns=160, off=2)]


def strided(rng, n=1600, stride=0, columns=0, first=0, split=None, extra=0, off=0, **how):
    r = received(rng, 4 * n, extra, data=floats, **how); rows = n // columns if columns else 1; wide = stride or n; most = rows if split is None else split
    b = r.buffers(a=floats(rng, n), out=junk(rng, most * wide + 4, np.uint16), more=junk(rng, max(rows - most, 0) * wide + 4, np.uint16)); of = [stride, columns, first, split or 0]
    return r, b, blocks(n, 48), ['a', At('out', off), None if split is None else 'more', n, *of], [STATE, SLAB, Slice('a'), Slice('out', most * wide, off), Slice('more', 0 if split is None else None), *of]


@test('add_quarter_to_rows', cases=RANKS + STRIDED + [dict(n=1601), dict(failed=1)])
def _(rng, lag=0, **how):
    r, b, grid, cpp, port = strided(rng, **how); return r.sides(b, Call('ds41_ring_reduce_rs_f32_to_bf16_direct_kernel', grid, 256, ['control', *cpp, lag, 'state']), Call('add_quarter_to_rows', grid, 256, [*port, lag]))


@test('add_quarter_to_rows_of_band', cases=STRIDED + [dict(rank=3, ago=2, band=7), dict(there=0)])
def _(rng, band=2, there=1, ago=0, **how):
    r, b, grid, cpp, port = strided(rng, **how); r.write(r.state, 480 + 8 * band, r.seq - ago); r.write(r.state, 576 + 4 * band, there, dtype=np.uint32)
    return r.sides(b, Call('ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel', grid, 256, [*cpp, 'state', band]), Call('add_quarter_to_rows_of_band', grid, 256, [*port, band]))


@test('add_quarters, in bands', cases=[dict(rank=rank) for rank in range(4)])
def _(rng, rank, rows=5, width=1280, bands=2):
    """What ds41-fast adds up at once for 640 to 768 rows has the same bits as the sums of bands of columns, for the same floats of each rank."""
    n, columns = rows * width, width // bands; r = received(rng, 4 * n, data=floats, rank=rank); sent = floats(rng, (4, rows, width)); a = floats(rng, 4 * n); a[rank * n:(rank + 1) * n] = sent[rank].reshape(-1)
    part = lambda of, band: sent[of][:, band * columns:(band + 1) * columns].copy()
    for k in range(3):
        for seq, its in [(r.seq, sent[rank ^ k + 1])] + [(r.seq - 1 - band, part(rank ^ k + 1, band)) for band in range(bands)]: at = r.place(r.slot(seq), 'receive', k); r.slab[at:at + its.nbytes] = its.view(np.uint8).reshape(-1)
    for band in range(bands): r.write(r.state, 480 + 8 * band, r.seq - 1 - band); r.write(r.state, 576 + 4 * band, 1, dtype=np.uint32)
    b = r.buffers(a=a, out=junk(rng, n, np.uint16), more=junk(rng, 4, np.uint16), **{f'own{band}': part(rank, band).reshape(-1) for band in range(bands)})
    return r.sides(b, Call('ds41_ring_reduce_rs_f32_to_bf16_kernel', blocks(n, 48), 256, ['control', 'a', 'out', n, 0, n, 0, 'state']),
                   [Call('add_quarter_to_rows_of_band', blocks(n // bands, 48), 256, [STATE, SLAB, Slice(f'own{band}'), Slice('out'), Slice('more', 0), width, columns, band * columns, 0, band]) for band in range(bands)])


def of_band(r, band, ago=0, sent=1, there=1):
    """Notes in the state which collective a band of a prefill is, and whether it was sent and received. Returns the band for the original, which takes -1 for none, and for ours."""
    if band is None: return -1, 8
    r.write(r.state, 480 + 8 * band, r.seq - ago); r.write(r.state, 544 + 4 * band, sent, dtype=np.uint32); r.write(r.state, 576 + 4 * band, there, dtype=np.uint32); return band, band


# The partner's floats for the first part come as the first wave of the peer 1, and those for the second as the last that it sends. `wave` leaves out only the first.
PARTNER = [dict(), dict(land=dict(but=(1, 0))), dict(land=dict(but=(1, 0, 1))), dict(land=dict(but=(1, 1))), dict(land=dict(but=(1, 1)), flags=0), dict(land=dict(but=(1, 1)), flags=2, balance=0), dict(land=dict(but=(1, 1)), quarter=256), dict(land=dict(but=(1, 1)), quarter=255), dict(land=dict(but=(0, 0))), dict(land=dict(but=(2, 0))), dict(wave=False),
           dict(fault=2), dict(rank=3, first_seq=2 ** 64 - 3)]


@test('wait_for_partner', module='cables', cases=[it | dict(part=part) | band for it in PARTNER for part in range(3) for band in (dict(), dict(band=5, ago=1))] + [dict(failed=1), dict(failed=1, part=2)] + [dict(band=0, part=part) | it for part in range(3) for it in (dict(sent=0), dict(there=0), dict(sent=0, there=0), dict(failed=1))])
def _(rng, part=0, quarter=5120, band=None, ago=0, flags=1, wave=True, sent=1, there=1, **how):
    r = waiting(rng, 'prefill', ago, dict(flags=flags), **how); theirs, ours = of_band(r, band, ago, sent, there)
    if not wave: r.write(r.control, r.at(r.slot(r.seq - ago), 3584 + 128 * 8), r.seq - ago - 1)
    return r.sides(r.buffers(), Call('ds41_ring4_paired_step_kernel', 1, 32, ['control', quarter, part, theirs, 40, 'state']), Call('wait_for_partner', 1, 32, [CONTROL, STATE, quarter, part, ours, 40]))


def pairs_of(rng, quarter, extra=0, **how): return Ring(rng, send=12 * quarter + 1024, receive=4 * quarter + 128 + extra, data=floats, **how)


@test('add_partner', module='cables', cases=[dict(rank=rank, part=part, last=rank + 2) for rank in range(4) for part in (0, 1)] + [dict(quarter=1601, part=part) for part in (0, 1)] + [dict(extra=4), dict(quarter=64, part=0), dict(quarter=64), dict(band=6, ago=2), dict(band=1, there=0), dict(failed=1), dict(quarter=LONG)])
def _(rng, quarter=2048, part=1, band=None, ago=0, there=1, extra=0, **how):
    r = pairs_of(rng, quarter, extra, **how); theirs, ours = of_band(r, band, ago, there=there); grid = blocks(quarter // 2, 48)
    return r.sides(r.buffers(), Call('ds41_ring4_paired_partial_kernel', grid, 256, [quarter, part, theirs, 'state']), Call('add_partner', grid, 256, [STATE, SLAB, quarter, part, ours]))


@test('add_pairs_to_rows', module='cables', cases=RANKS + [it | band for it in STRIDED for band in (dict(), dict(band=4, ago=1))] + [dict(n=1601), dict(failed=1), dict(band=2, there=0)])
def _(rng, lag=0, band=None, ago=0, there=1, **how):
    r, b, grid, cpp, port = strided(rng, **how); theirs, ours = of_band(r, band, ago, there=there)
    return r.sides(b, Call('ds41_ring4_paired_reduce_kernel', grid, 256, [*cpp, lag, theirs, 'state']), Call('add_pairs_to_rows', grid, 256, [*port, lag, ours]))


@test('add_pairs_to_rows, all steps', module='cables', cases=[dict(rank=rank, band=band) for rank in range(4) for band in (None, rank)])
def _(rng, band, quarter=1600, **how):
    r = pairs_of(rng, quarter, **how); r.begin(OPS['prefill']); r.land(); theirs, ours = of_band(r, band, there=0); grid = blocks(quarter, 48); b = r.buffers(a=floats(rng, quarter), out=junk(rng, quarter, np.uint16), more=junk(rng, 4, np.uint16))
    step = lambda part: (Call('ds41_ring4_paired_step_kernel', 1, 32, ['control', quarter, part, theirs, 40, 'state']), Call('wait_for_partner', 1, 32, [CONTROL, STATE, quarter, part, ours, 40]))
    add = lambda part: (Call('ds41_ring4_paired_partial_kernel', 1, 256, [quarter, part, theirs, 'state']), Call('add_partner', 1, 256, [STATE, SLAB, quarter, part, ours]))
    rest = (Call('ds41_ring_wait_ready_1thread_kernel', 1, 32, ['control', quarter, 40, 0, 'state']), Call('wait_for_floats', 1, 32, [CONTROL, STATE, quarter, 0, 40])) if band is None else (Call('ds41_ring_wait_ready_band_kernel', 1, 32, ['control', quarter, band, 40, 'state']), Call('wait_for_band', 1, 32, [CONTROL, STATE, quarter, band, 40]))
    last = Call('ds41_ring4_paired_reduce_kernel', grid, 256, ['a', 'out', None, quarter, 0, 0, 0, 0, 0, theirs, 'state']), Call('add_pairs_to_rows', grid, 256, [STATE, SLAB, Slice('a'), Slice('out'), Slice('more', 0), 0, 0, 0, 0, 0, ours])
    cpp, port = map(list, zip(step(0), add(0), step(1), add(1), step(2), rest, last)); return r.sides(b, cpp, port)


@test('add_pairs_to_rows, as at a switch', cases=[dict(rank=rank) for rank in range(4)])
def _(rng, rank, n=1600):
    """The sums in pairs have the same bits as those that a rank adds up from all four."""
    r = received(rng, 4 * n, data=floats, rank=rank); sent = floats(rng, (4, n)); pair = lambda of: sent[of & 2] + sent[of & 2 | 1]
    for seq, its in (r.seq, [sent[rank ^ 1], sent[rank ^ 2], sent[rank ^ 3]]), (r.seq - 1, [sent[rank ^ 1], None, pair(rank ^ 2)]):
        for k, it in enumerate(its):
            if it is not None: at = r.place(r.slot(seq), 'receive', k); r.slab[at:at + 4 * n] = it.view(np.uint8).reshape(-1)
    b = r.buffers(a=sent[rank].copy(), out=junk(rng, n, np.uint16), more=junk(rng, 4, np.uint16)); grid = blocks(n, 48)
    return r.sides(b, Call('ds41_ring_reduce_rs_f32_to_bf16_direct_kernel', grid, 256, ['control', 'a', 'out', None, n, 0, 0, 0, 0, 0, 'state']), Call('add_pairs_to_rows', grid, 256, [STATE, SLAB, Slice('a'), Slice('out'), Slice('more', 0), 0, 0, 0, 0, 1, 8]))


SUMS = [it for it in RANKS if 'lag' not in it] + [dict(rank=3), dict(n=1023), dict(n=700, extra=4), dict(n=700, off=4), dict(failed=1)]


@test('add_floats_of_ranks', cases=SUMS)
def _(rng, n=5120, extra=0, off=0, **how):
    r = received(rng, 4 * n, extra, data=floats, **how); b = r.buffers(out=junk(rng, n + 4, np.float32)); grid = blocks(n, 48)
    return r.sides(b, Call('ds41_ring_reduce4_f32_vec_kernel', grid, 256, ['control', At('out', off), None, n, 0, 'state', None]), Call('add_floats_of_ranks', grid, 256, [STATE, SLAB, Slice('out', n, off)]))


NOT = [dict(land=dict(but=(1, 0))), dict(land=dict(but=(2, 1))), dict(fault=2), dict(direct=0, land=dict(done=0)), dict(settled=False)]


for hints, cases in (False, SUMS + NOT + [dict(n=700, sizes=(300, 5000)), dict(n=700, sizes=(0, 5000), land=dict(but=(0, 0)))]), (True, [dict(n=700, sizes=sizes, land=dict(but=(0, 0)), spins=2000) for sizes in ((129, 300000), (70000, 0))]):
    @test('wait_and_add_floats' + ', hints' * hints, cases=cases, hints=hints)
    def _(rng, n=5120, extra=0, off=0, sizes=(0, 0), land=None, spins=40, **how):
        r = received(rng, 4 * n, extra, data=floats, **how); r.begin(OPS['sum']); r.land(**(land or {})); b = r.buffers(out=junk(rng, n + 4, np.float32), first=raw(rng, max(sizes[0], 1)), second=raw(rng, max(sizes[1], 1)))
        return r.sides(b, Call('ds41_ring_wait_and_reduce4_f32_1cta_kernel', 1, 512, ['control', At('out', off), None, n, spins, 0, 'state', None, 'first' if sizes[0] else None, sizes[0], 'second' if sizes[1] else None, sizes[1]]),
                       Call('wait_and_add_floats', 1, 512, [CONTROL, STATE, SLAB, Slice('out', n, off), Slice('first', sizes[0]), Slice('second', sizes[1]), spins]))


@test('widen_quarters', cases=SUMS + [dict(n=5120, grid=2), dict(n=5120, extra=2), dict(n=9 * 5120, grid=1), dict(n=3), dict(n=5120, off=4)])
def _(rng, n=5120, extra=0, off=0, grid=None, **how):
    r = received(rng, 2 * n, extra, **how); b = r.buffers(out=junk(rng, n + 4, np.float32)); grid = grid or blocks(n, 48)
    return r.sides(b, Call('ds41_ring_unpack_bf16ag_vec_kernel', grid, 256, ['control', At('out', off), None, n, 0, 'state']), Call('widen_quarters', grid, 256, [STATE, SLAB, Slice('out', n, off)]))


GATHERED = [it for it in RANKS if 'lag' not in it] + [dict(rank=3), dict(n=1023), dict(n=1000, apart=1012), dict(n=1000, apart=1008), dict(n=704, extra=4), dict(n=704, off=4), dict(failed=1)]
PEERS = [dict(n=5119, peers=1), dict(n=77, peers=1, rank=2, apart=99)]


@test('gather_bf16', cases=GATHERED)
def _(rng, n=5120, apart=None, extra=0, off=0, **how):
    r = received(rng, 2 * n, extra, **how); apart = apart or n; b = r.buffers(out=junk(rng, 4 * apart + 8, np.uint16)); grid = blocks(4 * n, 48)
    return r.sides(b, Call('ds41_ring_unpack_allgather_bf16_vec_kernel', grid, 256, ['control', At('out', off), n, apart, 1, 0, 0, 'state']), Call('gather_bf16', grid, 256, [STATE, SLAB, Slice('out', 4 * apart, off), n, apart]))


@test('gather_bytes', cases=GATHERED + PEERS + [dict(n=1040, apart=5120, at=1024, lag=1), dict(n=1040, apart=5120, at=1023)])
def _(rng, n=5120, apart=None, extra=0, off=0, at=0, lag=0, peers=0, **how):
    r = received(rng, n, extra, **how); apart = apart or n; b = r.buffers(out=junk(rng, 4 * apart + 16, np.uint8)); grid = blocks(4 * n, 48)
    return r.sides(b, Call('ds41_ring_unpack_allgather_bytes_kernel', grid, 256, ['control', At('out', off), n, apart, at, lag, peers, 'state']), Call('gather_bytes', grid, 256, [STATE, SLAB, Slice('out', 4 * apart, off), n, apart, at, lag, peers]))


@test('gather_bytes_wide', cases=[dict(ks=(0, 4)), dict(ks=(0, 1), rank=2, at=1000), dict(ks=(1, 3), rank=0, lag=1), dict(ks=(3, 4), rank=3), dict(ks=(0, 3), grid=1, n=2049), dict(failed=1)])
def _(rng, n=5000, apart=6000, at=0, lag=0, ks=(0, 4), grid=2, **how):
    r = received(rng, 16 * n, **how); b = r.buffers(out=junk(rng, 4 * 16 * apart, np.uint8))
    return r.sides(b, Call('ds41_ring_unpack_allgather_bytes_wide_kernel', grid, 256, ['out', 16 * n, 16 * apart, 16 * at, lag, *ks, 'state']), Call('gather_bytes_wide', grid, 256, [STATE, SLAB, Slice('out'), n, apart, at, lag, *ks]))


@test('take_from_first', module='engine', cases=GATHERED[:3] + [dict(rank=3), dict(n=1023), dict(n=704, extra=4), dict(n=704, off=4), dict(failed=1)])
def _(rng, n=5120, extra=0, off=0, **how):
    r = received(rng, n, extra, **how); b = r.buffers(out=junk(rng, n + 40, np.uint8)); grid = blocks(n, 48)
    return r.sides(b, Call('ds41_ring_unpack_bcast_root0_bytes_kernel<4>', grid, 256, ['control', At('out', off), n, 16, 0, 'state']), Call('take_from_first', grid, 256, [STATE, SLAB, Slice('out', n, off + 16)]))


for kind, size, threads in ('bf16', 2, 512), ('bytes', 1, 32), ('bytes', 1, 256), ('bytes', 1, 512):
    @test(f'wait_and_gather_{kind}_{threads}', cases=GATHERED + (PEERS if size == 1 else []) + NOT)
    def _(rng, n=5120, apart=None, extra=0, off=0, land=None, peers=0, kind=kind, size=size, threads=threads, **how):
        r = received(rng, size * n, extra, **how); r.begin(OPS['gather' if size == 2 else 'gather_bytes']); r.land(**(land or {})); apart = apart or n; b = r.buffers(out=junk(rng, 4 * size * apart + 16, np.uint8))
        middle = [1, 0] if size == 2 else [0, peers]
        return r.sides(b, Call(f'ds41_ring_wait_and_unpack_allgather_{kind}_1cta_kernel', 1, threads, ['control', At('out', off), n, apart, *middle, 40, 0, 'state', None, 0, None, 0]),
                       Call(f'wait_and_gather_{kind}_{threads}', 1, threads, [CONTROL, STATE, SLAB, Slice('out', 4 * apart, off), n, apart, peers, 40]))


SWAPS = [dict(rank=0, last=2), dict(rank=1, peers=1), dict(rank=2, last=3, peers=1, at=1024), dict(rank=3, at=2048, n=2064), dict(n=1001), dict(n=1040, at=8, peers=1), dict(n=1040, off=4), dict(failed=1)]


@test('stage_swap', cases=SWAPS + [dict(n=2048, apart=4104)])
def _(rng, n=2048, apart=4112, at=0, peers=0, off=0, **how):
    r = Ring(rng, send=4 * n, **how); b = r.buffers(a=raw(rng, 4 * apart + 16)); grid = blocks((4 - peers) * n, 48)
    return r.sides(b, Call('ds41_ring_stage_tx_alltoall_bytes_kernel', grid, 256, ['control', At('a', off), n, apart, at, peers, 'state']), Call('stage_swap', grid, 256, [Slice('a', 4 * apart, off), SLAB, STATE, n, apart, at, peers]))


@test('take_swap', cases=SWAPS + [dict(rank=1, own=4112), dict(rank=3, own=5000, lag=1, last=3, at=16, n=2060), dict(rank=0, own=4112, peers=1), dict(rank=2, lag=1, extra=4), dict(n=2048, apart=4104)])
def _(rng, n=2048, apart=4112, at=0, lag=0, peers=0, own=0, off=0, extra=0, **how):
    r = Ring(rng, send=4 * n, receive=n + 64 - n % 16 + extra, **how); b = r.buffers(own=raw(rng, 4 * max(own, 16)), out=junk(rng, 4 * apart + 16, np.uint8)); grid = blocks((4 - peers) * n, 48)
    return r.sides(b, Call('ds41_ring_unpack_alltoall_bytes_kernel', grid, 256, ['control', At('out', off), n, apart, at, lag, peers, 'state', 'own' if own else None, own or apart]),
                   Call('take_swap', grid, 256, [STATE, SLAB, Slice('own', None if own else 0), Slice('out', 4 * apart, off), n, apart, at, lag, peers, own or apart]))


ROWS = [dict(rank=0, last=2), dict(rank=1, peers=1, at=2, rows=3), dict(rank=2, last=3, rows=1, at=4), dict(rank=3, rows=5), dict(failed=1)]
TAKEN = [dict(rank=0, last=2), dict(rank=1, given=1, at=2, rows=3), dict(rank=2, last=3, rows=1, at=4, lag=1), dict(rank=3, given=1, rows=5, lag=1), dict(failed=1)]


@test('stage_queries', cases=ROWS)
def _(rng, at=0, rows=4, peers=0, **how):
    r = Ring(rng, send=4 * 5 * 2304, **how); b = r.buffers(queries=raw(rng, 20 * 2176), weights=raw(rng, 20 * 128)); grid = blocks(4 * rows * 144)
    return r.sides(b, Call('ds41_ring_stage_tx_idx_q_a2a_kernel', grid, 256, ['control', 'queries', 'weights', at, rows, peers, 'state']), Call('stage_queries', grid, 256, [Slice('queries'), Slice('weights'), SLAB, STATE, at, rows, peers]))


@test('take_queries', cases=TAKEN)
def _(rng, at=0, rows=4, lag=0, given=0, **how):
    r = Ring(rng, send=4 * 5 * 2304, receive=5 * 2304, **how); b = r.buffers(own_q=raw(rng, 20 * 2176), own_w=raw(rng, 20 * 128), queries=junk(rng, 20 * 2176, np.uint8), weights=junk(rng, 20 * 128, np.uint8)); grid = blocks(4 * rows * 144); own = None if given else 0
    return r.sides(b, Call('ds41_ring_unpack_idx_q_a2a_kernel', grid, 256, ['control', 'queries', 'weights', 5, at, rows, lag, 'state', 'own_q' if given else None, 'own_w' if given else None]),
                   Call('take_queries', grid, 256, [STATE, SLAB, Slice('own_q', own), Slice('own_w', own), Slice('queries'), Slice('weights'), 5, at, rows, lag]))


@test('stage_found', cases=ROWS)
def _(rng, at=0, rows=4, peers=0, **how):
    r = Ring(rng, send=4 * 5 * 2064, **how); b = r.buffers(found=raw(rng, 20 * 2048), counts=rng.integers(0, 513, 20, np.int32)); grid = blocks(4 * rows * 129)
    return r.sides(b, Call('ds41_ring_stage_tx_idx_topk_a2a_kernel', grid, 256, ['control', 'found', 'counts', 5, at, rows, peers, 'state']), Call('stage_found', grid, 256, [Slice('found'), Slice('counts'), SLAB, STATE, 5, at, rows, peers]))


@test('take_found', cases=TAKEN)
def _(rng, at=0, rows=4, lag=0, given=0, **how):
    r = Ring(rng, send=4 * 5 * 2064, receive=5 * 2064, **how); b = r.buffers(own_f=raw(rng, 20 * 2048), own_n=rng.integers(0, 513, 20, np.int32), found=junk(rng, 20 * 2048, np.uint8), counts=junk(rng, 20, np.int32)); grid = blocks(4 * rows * 129); own = None if given else 0
    return r.sides(b, Call('ds41_ring_unpack_idx_topk_a2a_kernel', grid, 256, ['control', 'found', 'counts', 5, at, rows, lag, 'state', 'own_f' if given else None, 'own_n' if given else None]),
                   Call('take_found', grid, 256, [STATE, SLAB, Slice('own_f', own), Slice('own_n', own), Slice('found'), Slice('counts'), 5, at, rows, lag]))


def taken(name, theirs, waves, cases):
    @test(name, module='engine', cases=cases)
    def _(rng, op='two', rows=1, split=2560, noted=None, data=floats, grid=4, **how):
        r = Ring(rng, send=rows * 20480, receive=2 * rows * 10240 + 256, aux=rows * 5120, data=data, **how); r.begin(OPS[op], rows=rows if noted is None else noted, split=split); b = r.buffers(out=junk(rng, rows * HIDDEN, np.float32))
        return r.sides(b, Call(theirs, (grid, waves), 256, ['control', 'state', None, 'out', 0]), Call(name, (grid, waves), 256, [STATE, SLAB, Slice('out')]))


ONE = [dict(rank=0), dict(rank=1, last=2), dict(rank=2, last=3, rows=3), dict(rank=3, rows=2, grid=2), dict(failed=1), dict(noted=0)]
FOUR = [dict(op='four_sum') | it for it in ONE] + [dict(op='four_scatter', data=raw) | it for it in ONE] + [dict(op='two')]
TWO = [dict(data=raw) | it for it in ONE] + [dict(data=raw, split=4096, rows=3), dict(data=raw, split=3840, rows=2), dict(data=raw, split=1280)]
for early in False, True:
    taken('take_four_waves' + '_early' * early, f'ds41_ring_wormhole_unpack_reduce_kernel<{str(early).lower()}>', 4, FOUR)
    taken('take_two_waves' + '_early' * early, f'ds41_ring_wormhole_2wave_unpack_kernel<{str(early).lower()}, false>', 2, TWO)
taken('take_two_waves_and_add', 'ds41_ring_wormhole_2wave_unpack_kernel<false, true>', 2, [dict(split=3840) | it for it in ONE] + [dict(split=2560)])


@test('mark', cases=[dict(), dict(path=False)])
def _(rng, path=True):
    b = dict(stamp=junk(rng, 1, np.uint64), path=junk(rng, 1, np.uint64)); return b, Call('mark_kernel', 1, 1, ['stamp', 'path' if path else None, 77]), Call('mark', 1, 1, [Slice('stamp'), Slice('path', None if path else 0), 77])


NOTED = [dict(profile=1), dict(profile=1, first_seq=2 ** 64 - 3), dict(profile=1, op='sum'), dict(profile=1, ago=1), dict(), dict(profile=1, failed=1)]


def noted(rng, op='gather', ago=0, **how): r = Ring(rng, **how); r.begin(OPS[op]); r.write(r.state, 456, *rng.integers(1, 2 ** 60, 2), r.seq - ago); return r


@test('mark_norm', cases=NOTED)
def _(rng, **how):
    r = noted(rng, **how); return r.sides(r.buffers(row=junk(rng, 19, np.uint64)), Call('qkv_norm_done_kernel', 1, 1, ['row', 'state']), Call('mark_norm', 1, 1, [Slice('row'), STATE]))


@test('mark_end', cases=NOTED)
def _(rng, **how):
    r = noted(rng, **how); return r.sides(r.buffers(stamp=junk(rng, 1, np.uint64), times=junk(rng, 3, np.uint64)), Call('end_kernel', 1, 1, ['stamp', 'times', 'state']), Call('mark_end', 1, 1, [Slice('stamp'), Slice('times'), STATE]))


@test('begin_image', cases=[dict(seq=5), dict(seq=0)])
def _(rng, seq): return dict(it=junk(rng, 4, np.uint32)), Call('ds41_vision_rx_begin_kernel', 1, 1, ['it', seq]), Call('begin_image', 1, 1, [Slice('it', 1), seq])


@test('end_image', cases=[dict(), dict(seq=0), dict(fault=2), dict(failed=1)])
def _(rng, seq=5, **how):
    r = Ring(rng, **how); return r.sides(r.buffers(it=junk(rng, 4, np.uint32)), Call('ds41_vision_rx_commit_kernel', 1, 1, ['control', 'state', 'it', seq]), Call('end_image', 1, 1, [CONTROL, STATE, Slice('it', 1), seq]))


# For two, three and four ranks. What there is for four alone is compared above, and the kernels here whose names end in `_world` have to give the same for four.
def worlds(cases): return [it | dict(world=world) for world in (2, 3, 4) for it in cases if it.get('rank', 1) < world and it.get('op') != 5 and (world == 2 or it.get('balance') != 2)]


# With two cables between two ranks, `balance` 2, a peer's bytes come on four rails, and the last two raise the flags that else are the second peer's.
CABLES = [dict(balance=2, n=n) | it for n in (20480, 4096) for it in (dict(), dict(land=dict(but=(0, 1))), dict(land=dict(but=(1, 0))), dict(land=dict(but=(1, 1))), dict(flags=0, land=dict(but=(1, 0))), dict(balance_from=10 ** 6, land=dict(but=(1, 1))))]
RELEASED = 'it is the store to `rx_consumed_seq`, which our CPU side does not read'


def fewer(name, theirs, cases, waits=False, **how):
    """Marks a test for each number of ranks. The original has the number among the kernel's template arguments. `waits` is for the kernels that wait, see `RELEASED`."""
    def keep(make):
        for world in 2, 3, 4:
            test(f'{name}, {world} ranks', module='engine', order=RELEASED if waits and world < 4 else None, cases=[it for it in worlds(cases) if it['world'] == world], **how)(lambda rng, world=world, **sizes: make(rng, theirs.format(world), world=world, **sizes))
        return make
    return keep


@fewer('stage_quarters_world', 'ds41_ring_stage_prefill_rs_f32_kernel<{}>', [dict(rank=k, last=k + 2) for k in range(4)] + [dict(quarter=2047, at=1021, count=1025), dict(failed=1), dict(grid=1)])
def _(rng, theirs, world, quarter=2560, at=1024, count=1536, grid=5, **how):
    r = Ring(rng, send=48 * 1024, world=world, **how); b = r.buffers(a=floats(rng, world * quarter))
    return r.sides(b, Call(theirs, grid, 256, ['control', 'a', quarter, at, count, 'state']), Call('stage_quarters_world', grid, 256, [Slice('a'), SLAB, STATE, quarter, at, count, world]))


@fewer('add_quarters_world', 'ds41_ring_reduce_rs_f32_to_bf16_kernel<{}>', RANKS + [dict(count=1001, quarter=1024), dict(extra=4), dict(at=516, off=8), dict(failed=1)])
def _(rng, theirs, world, quarter=2048, at=512, count=1280, lag=0, extra=0, off=0, **how):
    r = received(rng, 4 * count, extra, data=floats, world=world, **how); b = r.buffers(a=floats(rng, world * quarter), out=junk(rng, quarter + 8, np.uint16)); at = 0 if count + at > quarter else at; grid = blocks(count, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', 'a', At('out', off), quarter, at, count, lag, 'state']), Call('add_quarters_world', grid, 256, [STATE, SLAB, Slice('a'), Slice('out', quarter, off), quarter, at, count, lag, world]))


@fewer('add_quarter_to_rows_world', 'ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<{}>', RANKS + STRIDED + [dict(n=1601), dict(failed=1)])
def _(rng, theirs, world, lag=0, **how):
    r, b, grid, cpp, port = strided(rng, world=world, **how); return r.sides(b, Call(theirs, grid, 256, ['control', *cpp, lag, 'state']), Call('add_quarter_to_rows_world', grid, 256, [*port, lag, world]))


@fewer('add_quarter_to_rows_of_band_world', 'ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<{}>', STRIDED + [dict(rank=0, ago=2, band=7), dict(rank=3, ago=1), dict(there=0)])
def _(rng, theirs, world, band=2, there=1, ago=0, **how):
    r, b, grid, cpp, port = strided(rng, world=world, **how); r.write(r.state, 480 + 8 * band, r.seq - ago); r.write(r.state, 576 + 4 * band, there, dtype=np.uint32)
    return r.sides(b, Call(theirs, grid, 256, [*cpp, 'state', band]), Call('add_quarter_to_rows_of_band_world', grid, 256, [*port, band, world]))


@fewer('add_floats_of_ranks_world', 'ds41_ring_reduce4_f32_vec_kernel<{}>', SUMS + [dict(rank=0, lag=1), dict(rank=2, lag=2)])
def _(rng, theirs, world, n=5120, extra=0, off=0, lag=0, **how):
    r = received(rng, 4 * n, extra, data=floats, world=world, **how); b = r.buffers(out=junk(rng, n + 4, np.float32)); grid = blocks(n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('out', off), None, n, lag, 'state', None]), Call('add_floats_of_ranks_world', grid, 256, [STATE, SLAB, Slice('out', n, off), lag, world]))


@fewer('widen_parts_world', 'ds41_ring_unpack_bf16ag_vec_kernel<{}>', SUMS + [dict(rank=0, lag=1), dict(n=5120, grid=2), dict(n=5120, extra=2), dict(n=9 * 5120, grid=1), dict(n=3), dict(n=5120, off=4)])
def _(rng, theirs, world, n=5120, extra=0, off=0, lag=0, grid=None, **how):
    r = received(rng, 2 * n, extra, world=world, **how); b = r.buffers(out=junk(rng, n + 4, np.float32)); grid = grid or blocks(n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('out', off), None, n, lag, 'state']), Call('widen_parts_world', grid, 256, [STATE, SLAB, Slice('out', n, off), lag, world]))


@fewer('gather_bf16_world', 'ds41_ring_unpack_allgather_bf16_vec_kernel<{}>', GATHERED)
def _(rng, theirs, world, n=5120, apart=None, extra=0, off=0, **how):
    r = received(rng, 2 * n, extra, world=world, **how); apart = apart or n; b = r.buffers(out=junk(rng, 4 * apart + 8, np.uint16)); grid = blocks(world * n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('out', off), n, apart, 1, 0, 0, 'state']), Call('gather_bf16_world', grid, 256, [STATE, SLAB, Slice('out', world * apart, off), n, apart, world]))


@fewer('gather_bytes_world', 'ds41_ring_unpack_allgather_bytes_kernel<{}>', GATHERED + PEERS + [dict(rank=0, n=77, peers=1), dict(n=1040, apart=5120, at=1024, lag=1), dict(n=1040, apart=5120, at=1023)])
def _(rng, theirs, world, n=5120, apart=None, extra=0, off=0, at=0, lag=0, peers=0, **how):
    r = received(rng, n, extra, world=world, **how); apart = apart or n; b = r.buffers(out=junk(rng, 4 * apart + 16, np.uint8)); grid = blocks(world * n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('out', off), n, apart, at, lag, peers, 'state']), Call('gather_bytes_world', grid, 256, [STATE, SLAB, Slice('out', world * apart, off), n, apart, at, lag, peers, world]))


@fewer('gather_bytes_wide_world', 'ds41_ring_unpack_allgather_bytes_wide_kernel<{}>', [dict(), dict(rank=0, lag=1), dict(rank=2), dict(rank=3), dict(ks=(0, 1), at=1000), dict(ks=(1, None)), dict(ks=(0, 1), rank=0, grid=1, n=2049), dict(failed=1)])
def _(rng, theirs, world, n=5000, apart=6000, at=0, lag=0, ks=(0, None), grid=2, **how):
    ks = ks[0], ks[1] or world; r = received(rng, 16 * n, world=world, **how); b = r.buffers(out=junk(rng, world * 16 * apart, np.uint8))
    return r.sides(b, Call(theirs, grid, 256, ['out', 16 * n, 16 * apart, 16 * at, lag, *ks, 'state']), Call('gather_bytes_wide_world', grid, 256, [STATE, SLAB, Slice('out'), n, apart, at, lag, *ks, world]))


@fewer('take_from_first_world', 'ds41_ring_unpack_bcast_root0_bytes_kernel<{}>', GATHERED[:3] + [dict(rank=3), dict(n=1023), dict(n=704, extra=4), dict(n=704, off=4), dict(failed=1)])
def _(rng, theirs, world, n=5120, extra=0, off=0, **how):
    r = received(rng, n, extra, world=world, **how); b = r.buffers(out=junk(rng, n + 40, np.uint8)); grid = blocks(n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('out', off), n, 16, 0, 'state']), Call('take_from_first_world', grid, 256, [STATE, SLAB, Slice('out', n, off + 16), world]))


@fewer('stage_swap_world', 'ds41_ring_stage_tx_alltoall_bytes_kernel<{}>', SWAPS + [dict(rank=0, peers=1), dict(n=2048, apart=4104)])
def _(rng, theirs, world, n=2048, apart=4112, at=0, peers=0, off=0, **how):
    r = Ring(rng, send=4 * n, world=world, **how); b = r.buffers(a=raw(rng, world * apart + 16)); grid = blocks((world - peers) * n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('a', off), n, apart, at, peers, 'state']), Call('stage_swap_world', grid, 256, [Slice('a', world * apart, off), SLAB, STATE, n, apart, at, peers, world]))


@fewer('take_swap_world', 'ds41_ring_unpack_alltoall_bytes_kernel<{}>', SWAPS + [dict(rank=1, own=4112), dict(rank=3, own=5000, lag=1, last=3, at=16, n=2060), dict(rank=0, own=4112, peers=1), dict(rank=0, own=5000), dict(rank=1, lag=1, extra=4), dict(n=2048, apart=4104)])
def _(rng, theirs, world, n=2048, apart=4112, at=0, lag=0, peers=0, own=0, off=0, extra=0, **how):
    r = Ring(rng, send=4 * n, receive=n + 64 - n % 16 + extra, world=world, **how); b = r.buffers(own=raw(rng, world * max(own, 16)), out=junk(rng, world * apart + 16, np.uint8)); grid = blocks((world - peers) * n, 48)
    return r.sides(b, Call(theirs, grid, 256, ['control', At('out', off), n, apart, at, lag, peers, 'state', 'own' if own else None, own or apart]),
                   Call('take_swap_world', grid, 256, [STATE, SLAB, Slice('own', None if own else 0), Slice('out', world * apart, off), n, apart, at, lag, peers, own or apart, world]))


# These read in the control block how many ranks there are, so one kernel does for all.
@fewer('wait_for_floats', 'ds41_ring_wait_ready_1thread_kernel<{}>', LANDED + [dict(land=dict(but=(0, 0))), dict(land=dict(but=(0, 1)))] + [dict(op=op) for op in OPS.values() if op < 9 and op != 3] + CABLES, waits=True)
def _(rng, theirs, world, op='sum', n=5120, lag=0, flags=1, rows=0, split=0, **how):
    r = waiting(rng, op, lag, dict(flags=flags, rows=rows, split=split), world=world, **how); return r.sides(r.buffers(), Call(theirs, 1, 32, ['control', n, 40, lag, 'state']), Call('wait_for_floats', 1, 32, [CONTROL, STATE, n, lag, 40]))


@fewer('wait_for_band', 'ds41_ring_wait_ready_band_kernel<{}>', [dict(sent=0), dict(band=7, ago=2), dict(land=dict(but=(0, 1)))] + [it for it in LANDED if 'lag' not in it and 'failed' not in it] + CABLES, waits=True)
def _(rng, theirs, world, op='prefill', n=5120, flags=1, band=3, sent=1, ago=0, **how):
    r = waiting(rng, op, ago, dict(flags=flags), world=world, **how); r.write(r.state, 480 + 8 * band, r.seq - ago); r.write(r.state, 544 + 4 * band, sent, dtype=np.uint32); r.write(r.state, 576 + 4 * band, 9, dtype=np.uint32)
    return r.sides(r.buffers(), Call(theirs, 1, 32, ['control', n, band, 40, 'state']), Call('wait_for_band', 1, 32, [CONTROL, STATE, n, band, 40]))


@fewer('wait_for_peer', 'ds41_ring_wait_one_peer_kernel<{}>', [dict(at=k) for k in range(3)] + [dict(land=dict(but=(0, 0))), dict(at=1, land=dict(but=(1, 1)))] + LANDED + CABLES, waits=True)
def _(rng, theirs, world, op='prefill', n=5120, lag=0, flags=1, at=0, **how):
    r = waiting(rng, op, lag, dict(flags=flags), world=world, **how); at = min(at, world - 2)
    return r.sides(r.buffers(), Call(theirs, 1, 32, ['control', n, at, 40, lag, 'state']), Call('wait_for_peer', 1, 32, [CONTROL, STATE, n, at, lag, 40]))


FIRST = [dict(land=dict(but=(0, 0))), dict(land=dict(but=(0, 1)))]  # What the only peer of two ranks sends isn't there.
for ours, theirs, op, n in ('wait_for_peers', 'ds41_ring_wait_peer_flags_1thread_kernel<{}>', 'sum', 20480), ('wait_for_quarters', 'ds41_ring_wait_bf16ag_1thread_kernel<{}, false>', 'scatter', 5120):
    for block, hints, cases in ('', False, DECODE + [OWN, ODD] + FIRST + CABLES), ('_and_fetch', False, FETCH + [it | dict(sizes=(0, 300)) for it in (OWN, ODD, *FIRST)]), ('_and_fetch, hints', True, [it | FIRST[0] for it in HINTS]):
        @fewer(ours + block, theirs, cases, hints=hints, waits=True)
        def _(rng, theirs, world, op=op, n=n, ours=ours, spins=2000 if hints else 40, **how): return fetching(rng, ours, theirs, op, n, spins=spins, world=world, **how)


@fewer('wait_and_add_floats', 'ds41_ring_wait_and_reduce4_f32_1cta_kernel<{}>', SUMS + NOT + FIRST + CABLES + [dict(n=700, sizes=(300, 5000)), dict(n=700, sizes=(0, 5000), land=dict(but=(0, 0)))], waits=True)
def _(rng, theirs, world, n=5120, extra=0, off=0, sizes=(0, 0), land=None, spins=40, flags=1, **how):
    r = received(rng, 4 * n, extra, data=floats, world=world, **how); r.begin(OPS['sum'], flags=flags); r.land(**(land or {})); b = r.buffers(out=junk(rng, n + 4, np.float32), first=raw(rng, max(sizes[0], 1)), second=raw(rng, max(sizes[1], 1)))
    return r.sides(b, Call(theirs, 1, 512, ['control', At('out', off), None, n, spins, 0, 'state', None, 'first' if sizes[0] else None, sizes[0], 'second' if sizes[1] else None, sizes[1]]),
                   Call('wait_and_add_floats', 1, 512, [CONTROL, STATE, SLAB, Slice('out', n, off), Slice('first', sizes[0]), Slice('second', sizes[1]), spins]))


for kind, size, threads in ('bf16', 2, 512), ('bytes', 1, 32), ('bytes', 1, 256), ('bytes', 1, 512):
    @fewer(f'wait_and_gather_{kind}_{threads}', f'ds41_ring_wait_and_unpack_allgather_{kind}_1cta_kernel<{{}}>', GATHERED + ([*PEERS, dict(rank=0, n=77, peers=1)] if size == 1 else []) + NOT + FIRST + CABLES, waits=True)
    def _(rng, theirs, world, n=5120, apart=None, extra=0, off=0, land=None, peers=0, kind=kind, size=size, threads=threads, flags=1, **how):
        r = received(rng, size * n, extra, world=world, **how); r.begin(OPS['gather' if size == 2 else 'gather_bytes'], flags=flags); r.land(**(land or {})); apart = apart or n; b = r.buffers(out=junk(rng, world * size * apart + 16, np.uint8))
        middle = [1, 0] if size == 2 else [0, peers]
        return r.sides(b, Call(theirs, 1, threads, ['control', At('out', off), n, apart, *middle, 40, 0, 'state', None, 0, None, 0]),
                       Call(f'wait_and_gather_{kind}_{threads}', 1, threads, [CONTROL, STATE, SLAB, Slice('out', world * apart, off), n, apart, peers, 40]))


# The original has no kernel that does all of this. But it has one for each step: the sum, the residual, the norm and bf16. It adds up the squares, which are f64, in another
# order. That can only show if 1 / rms is so near to the middle between two f32 that the last bits of the f64 decide, about once in 10^7 rows.
NORMED = [dict(rank=0), dict(settled=False), dict(rank=0, land=dict(but=(0, 0)), stops=True), dict(settled=False, land=dict(but=(0, 1)), balance_from=0, stops=True), dict(fault=2, land=dict(but=(0, 0)), stops=True), dict(failed=1, stops=True),
          dict(direct=0, land=dict(done=0)), dict(direct=0, land=dict(done=3), stops=True), dict(balance=2), dict(balance=2, land=dict(but=(1, 1)), stops=True)]
for name, cases in ('wait_and_add_residual_rmsnorm_tp2', NORMED + [dict(sizes=(300, 5000)), dict(sizes=(0, 5000), settled=False)]), ('wait_and_add_residual_rmsnorm_tp2_rows', [dict(it, m=m) for it, m in zip(NORMED, (3, 8, 2, 2, 3, 2, 3, 2, 2, 2))] + [dict(m=1), dict(m=2, sizes=(300, 5000), settled=False)]):
    @test(name, module='engine', cases=cases, order=RELEASED, early='the kernels of the original start after the one before, and ours waits for it', seeds=1, flips=8)
    def _(rng, m=1, sizes=(0, 0), land=None, spins=40, stops=False, name=name, **how):
        n = m * HIDDEN; r = received(rng, 4 * n, data=floats, world=2, **how); r.begin(OPS['sum']); r.land(**(land or {})); hints = [Slice('first', sizes[0]), Slice('second', sizes[1])]
        b = r.buffers(residual=floats(rng, (m, HIDDEN)), gamma=bf16(rng, HIDDEN), normed=junk(rng, n, np.uint16), sum=junk(rng, n, np.float32), wide=junk(rng, n, np.float32), first=raw(rng, max(sizes[0], 1)), second=raw(rng, max(sizes[1], 1)))
        cpp = [Call('ds41_ring_wait_and_reduce4_f32_1cta_kernel<2>', 1, 512, ['control', 'sum', None, n, spins, 0, 'state', None, 'first' if sizes[0] else None, sizes[0], 'second' if sizes[1] else None, sizes[1]]),
               Call('ds41_ar_add_mapped_f32_kernel', blocks(n), 256, ['residual', 'residual', 'sum', n]), Call('ds41_rmsnorm_bf16_kernel', m, 256, ['residual', 'gamma', 'wide', HIDDEN, 1e-20]), Call('ds41_ar_f32_to_bf16_kernel', blocks(n), 256, ['normed', 'wide', n])]
        return r.sides(b, cpp[:1] if stops else cpp, Call(name, m, 512, [CONTROL, STATE, SLAB, Slice('residual'), Slice('gamma'), Slice('normed'), *hints, 1e-20, spins]), ('sum', 'wide'))


if __name__ == '__main__': main('ring')
