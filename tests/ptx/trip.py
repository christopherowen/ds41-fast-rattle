"""Floats on their way from rank to rank as codes of 16 bits: trip.py [FOLDER WITH ds41_prefill.ptx]

`down_mapped` of kernels/moe makes the codes, and `sum_band` and `sum_unsure_of_band` of kernels/prefill read them. Each is
compared with ds41-fast by its own test. Here all four ranks encode, and what the last kernel leaves has to be the sum of the
floats that they had, also of infinities, of what is no number, and of floats that are too small for their exponent's bits."""
import moe, os, sys
MAPPED = moe.TESTS['down_mapped'][1]  # The next line forgets the tests of the experts.
import prefill
from inputs import *
from ptx import Call, Module, Slice, fresh, linked
from ring import SLAB, STATE, Ring

INF, NAN, SMALL = 0x7F800000, 0x7F800001, 0x00800000
KINDS = [np.inf, np.nan, 1e-30, 1e-42, 0.0, -np.inf, 1e-9, -1e-41]


def launch(module, call, buffers, links={}):
    """Runs a kernel, and returns the buffers as it leaves them."""
    mine = linked({n: fresh(b) for n, b in buffers.items()}, links)
    for a in call.args:
        if isinstance(a, Slice): a.size = buffers[a.name].itemsize
    module.run(call.name, call.grid, call.block, call.args, mine, call.shared)
    return {n: it.view(buffers[n].dtype).reshape(buffers[n].shape) for n, it in mine.items()}


def encode(kernels, rank):
    """What a rank sends: the codes with their exponents, the lost bits, its own floats, and all floats that it had."""
    how = dict(m=ROWS, shared='outside', drop=True, rank=rank); out = []
    make = lambda mode: MAPPED(np.random.default_rng(rank), mode=mode, **how)
    b = make(2)[0]
    # Nothing in the second row is large, so that floats without a leading bit have no larger ones beside them. Its experts add zeros.
    b['x'][b['rows'] == 1] = 0; b['outside'][1] = floats(np.random.default_rng(rank), b['outside'].shape[1], -3, 3) * np.float32(2.0 ** -126)
    b['outside'][:, ::37] = np.roll(np.resize(KINDS, b['outside'][:, ::37].shape), rank * 3 + 1, 1)
    for mode in 2, 1:
        its, _, call, _, links = make(mode)
        its |= {n: b[n] for n in ('outside', 'x')}; out.append(launch(kernels, call, its, links))
    return out


def to_peers(slab):
    """What a rank sends to the others. Band 4 goes into the second of the three places for it."""
    return slab.reshape(3, 3, -1)[4 % 3]


ROWS = 26
def have(rank, each): return min(each, ROWS - rank * each)


def trip():
    folder = os.environ['RUST']; moes = Module(f'{folder}/moe/ds41_moe.ptx')
    prefills = Module(f'{sys.argv[1] if len(sys.argv) > 1 else folder + "/prefill"}/ds41_prefill.ptx')
    sent = [encode(moes, rank) for rank in range(4)]; n = sent[0][0]['own'].size; each = len(sent[0][0]['own']); at, part = prefill.payload_of(n); part += 128; bad = 0
    # The ranks have their own rows in `own`, and those of the others in the slab, three times as many.
    floats_to = lambda a, b: sent[a][1]['own'].reshape(-1) if a == b else to_peers(sent[a][1]['slab'])[(a ^ b) - 1][128:].view(np.float32)
    # The last rank has fewer rows, and nobody writes what is behind them.
    written = {rank: have(rank, each) * (n // each) for rank in range(4)}; ways = [(a, a ^ k) for a in range(4) for k in (1, 2, 3)]
    codes = np.concatenate([to_peers(sent[a][0]['slab'])[(a ^ b) - 1][128:128 + 2 * written[b]].view(np.uint16) for a, b in ways])
    bits = np.concatenate([floats_to(a, b)[:written[b]].view(np.uint32) for a, b in ways]) & 0x7FFFFFFF
    for what, which in ('infinite', bits == INF), ('no number', bits >= NAN), ('without a leading bit', (bits < SMALL) & (bits > 0)):
        its = {f'{x:#x}': int(((codes & 0x7FFF)[which] == x).sum()) for x in np.unique(codes[which] & 0x7FFF)}; print(f'{which.sum()} floats are {what}: codes {its}')
        if not which.any(): bad += 1; print('FAIL: there is none')
    for rank in range(4):
        x = np.stack([floats_to(a, rank) for a in range(4)]); m = written[rank]; r = Ring(np.random.default_rng(9), receive=max(part, 128 + 6 * n), rank=rank); others = [rank ^ k for k in (1, 2, 3)]
        parts = [(to_peers(it['slab'])[(a ^ rank) - 1], it['rest'].reshape(3, -1)[(a ^ rank) - 1], it['more'].reshape(3, -1)[(a ^ rank) - 1]) for a in others for it in (sent[a][0],)]
        place = lambda k: r.place(r.slot(r.seq), 'receive', k); links = dict(state=r.links)
        for k, (its, _, _) in enumerate(parts): prefill.put_in(r, place(k), its)
        b = r.buffers(own=x[rank].copy(), out=np.zeros(n, np.uint16), unsure=np.zeros(n // 32, np.uint32), codes=np.zeros(3 * n, np.uint16), largest=np.zeros(3 * n // 32, np.uint8)); rows = i32(0, 0, 0, 0).tobytes()
        b |= launch(prefills, Call('sum_band', 2, 256, [STATE, SLAB, Slice('own'), Slice('out', n), None, 0, Slice('unsure', n // 32), Slice('codes', 3 * n), Slice('largest', 3 * n // 32), 4, at, part, 0, 0, rows]), b, links)
        unsure = prefill.set_in(b['unsure']); count = len(unsure); sure = np.setdiff1d(np.arange(n), unsure)
        for k, (_, rest, more) in enumerate(parts): prefill.put_in(r, place(k) + 128, rest[unsure]); prefill.put_in(r, place(k) + 128 + prefill.up(2 * count), more[unsure])
        b['slab'] = r.slab; b['list'] = unsure; b['none'] = np.zeros(count, np.uint16); b['numbers'] = it = np.zeros((3, 16), np.uint32); it[0, :13] = [count, 0, 0, 1, 1, 1, 128, 128, 128, count, count, count, 1]
        b |= launch(prefills, Call('sum_unsure_of_band', 2, 256, [STATE, SLAB, Slice('own'), Slice('codes'), Slice('largest'), Slice('list'), *[Slice('none')] * 3, Slice('numbers', 3), Slice('out', n), None, 0, rows]), b, links)
        with np.errstate(all='ignore'): total = (x[0] + x[1]) + (x[2] + x[3])
        bits = total.view(np.uint32).astype(np.uint64); right = ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16).astype(np.uint16); no = np.isnan(total)[:m]; got = b['out'][:m]
        wrong = np.flatnonzero(np.where(no, (got & 0x7FFF) <= 0x7F80, got != right[:m])); bad += len(wrong) > 0
        print(f'{"FAIL" if len(wrong) else "ok  "} rank {rank}: {(sure < m).sum()} sums from the codes, {(unsure < m).sum()} with the lost bits, {no.sum()} are no number, {np.isinf(total[:m]).sum()} infinite, {len(wrong)} wrong' + (f', the first at {wrong[0]}: {got[wrong[0]]:#x} for {x[:, wrong[0]]}' if len(wrong) else ''))
    print('FAIL' if bad else 'PASS'); sys.exit(bool(bad))


if __name__ == '__main__': trip()
