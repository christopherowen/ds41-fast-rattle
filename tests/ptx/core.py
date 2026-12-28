"""The first kernels, kernels/core."""
from inputs import *
from ptx import Call, Slice, main, paged, test

# ---------------------------------------------------------------- small.rs
@test('embed_tokens', cases=[dict(wide=True), dict(wide=False), dict(wide=False, counts=False)])
def _(rng, wide, counts=True):
    n = 7; b = dict(tokens=np.array([3, 10, 11, 0, 2**32 - 1, 7, 3], np.uint32), wide=floats(rng, (11, HIDDEN)), narrow=bf16(rng, (11, HIDDEN)), streams=junk(rng, (n * 4, HIDDEN), np.uint16), mix=junk(rng, n * 4, np.float32), chosen=junk(rng, n, np.int32), candidates=junk(rng, n, np.int32))
    F32, BF16 = 0, 1
    return b, Call('rt_embed_mhc_init_kernel', (20, n), 256, ['tokens', 'wide' if wide else 'narrow', DTYPE['F32' if wide else 'BF16'], 'streams', 'mix', n, HIDDEN, 11, *(('chosen', 'candidates') if counts else (None, None))]), \
        Call('embed_tokens', (80, n), 256, [Slice('tokens'), Slice('wide', None if wide else 0), Slice('narrow', 0 if wide else None), Slice('streams'), Slice('mix'), *(Slice(name, None if counts else 0) for name in ('chosen', 'candidates')), 11])


@test('inverse_rms')
def _(rng, n=3):
    return dict(streams=bf16(rng, (n, 4 * HIDDEN), -60, 2), scales=junk(rng, n, np.float32)), Call('rt_mhc_rsqrt_kernel', n, 256, ['streams', 'scales', n, 4 * HIDDEN, 1e-6]), Call('inverse_rms', n, 256, [Slice('streams'), Slice('scales'), 1e-6])


@test('last_scale')
def _(rng, n=300):
    return dict(sums=np.abs(floats(rng, n * 8, 0, 14)).astype(np.float64), scales=junk(rng, n, np.float32)), Call('rt_glp_rsqrt_final_kernel', 2, 256, ['sums', 'scales', n, 1e-6]), Call('last_scale', 2, 256, [Slice('sums'), Slice('scales'), 1e-6])


@test('project', flips=12)
def _(rng, n=2):
    return dict(streams=bf16(rng, (n, 4 * HIDDEN), -20, 2), weights=floats(rng, (24, 4 * HIDDEN), -32, 1), mixes=junk(rng, (n, 24), np.float32)), \
        Call('rt_mhc_project_kernel', (1, n), 256, ['streams', 'weights', DTYPE['F32'], 'mixes', n, 4 * HIDDEN, 1e-6]), Call('project', n, 256, [Slice('streams'), Slice('weights'), Slice('mixes'), n, 1e-6])


@test('place_image', cases=[dict(record=r) for r in (None, (9, 9, 1, 0), (9, 8, 1, 0), (9, 9, 2, 0))])
def _(rng, record):
    b = dict(image=junk(rng, (3, HIDDEN), np.uint16), sources=np.array([2, 2**32 - 1, 0, 1, 3, 2], np.uint32), rows=np.array([0, 2, 3, 5], np.uint32), of=np.array([2, 0, 1, 2], np.uint32),
             record=np.array(record or (0, 0, 0, 0), np.uint32), streams=junk(rng, (6 * 4, HIDDEN), np.uint16), mark=i32(0))
    return b, [Call('rt_vision_inject_mhc_kernel', (20, 4), 256, ['image', 'rows', 'of', 'streams', 4, HIDDEN, 'record' if record else None, 9])], \
        [Call('place_image', (20, 24), 256, [Slice('sources'), Slice('image'), Slice('record'), Slice('streams'), int(record is not None), 9])]


def groups(rng, n):
    it = np.concatenate([bf16(rng, 32, k, k + 6) for k in rng.integers(-120, 110, n)]); it[5 * 32:6 * 32] = 0x8000; it[7] = 0x8000; return dict(values=it)


@test('round_to_fp4')
def _(rng, n=37): return groups(rng, n), Call('rt_fp4_quant_dequant_ue8m0_inplace_kernel', 10, 128, ['values', n, 32]), Call('round_to_fp4', 10, 128, [Slice('values'), n])


def pairs(rng, n): return (rng.integers(0, 390, n) - 3).astype(np.int32)


@test('pack_expert_ids')
def _(rng, n=5000): return dict(experts=pairs(rng, n), packed=junk(rng, n, np.uint16)), Call('rt_tetris_pack_eids_kernel', 40, 128, ['experts', 'packed', n]), Call('pack_expert_ids', 40, 128, [Slice('experts'), Slice('packed')])


@test('count_experts', cases=[dict(n=5000), dict(n=4), dict(n=48)])
def _(rng, n): return dict(experts=pairs(rng, n), counts=junk(rng, (48, 384), np.uint32)), Call('rt_moe_pack_csr_hist_kernel', 48, 256, ['experts', n, 'counts']), Call('count_experts', 48, 256, [Slice('experts'), Slice('counts'), -(-n // 48)])


@test('place_experts', cases=[dict(), dict(tile=0)])
def _(rng, n=5000, tile=5):
    counts = np.zeros((48, 384), np.uint32); e = pairs(rng, n); ok = (e >= 0) & (e < 384); np.add.at(counts, (np.arange(n)[ok] // 105, e[ok]), 1); counts[:, 40:50] = 0
    b = dict(counts=counts, active=junk(rng, 384, np.uint32), starts=junk(rng, 385, np.uint32), actives=junk(rng, 1, np.uint32), tile_expert=junk(rng, 2048, np.uint32), tile_first=junk(rng, 2048, np.uint32), tiles=junk(rng, 1, np.uint32))
    return b, Call('rt_moe_pack_csr_scan_kernel', 1, 384, ['counts', 'active', 'starts', 'actives', tile, 'tile_expert', 'tile_first', 'tiles']), \
        Call('place_experts', 1, 384, [Slice(k) for k in ('counts', 'active', 'starts', 'actives', 'tile_expert', 'tile_first', 'tiles')] + [tile])


# ---------------------------------------------------------------- mhc.rs
@test('mix_norm_quantize')
def _(rng, n=3):
    b = dict(streams=bf16(rng, (n, 4 * HIDDEN), -8, 3), mix=np.abs(floats(rng, (n, 4), -2, 0)), norm=bf16(rng, HIDDEN, -2, 2), out=junk(rng, (n, HIDDEN), np.uint16), codes=junk(rng, (n, HIDDEN), np.uint8), scales=junk(rng, (n, HIDDEN // 32), np.uint8))
    return b, Call('rt_mhc_pre_mix_rmsnorm_kernel<false>', n, 256, ['streams', 'mix', 'norm', DTYPE['BF16'], 'out', n, HIDDEN, 1e-6, 'codes', 'scales', None]), \
        Call('mix_norm_quantize', n, 256, [Slice(k) for k in ('streams', 'mix', 'norm', 'out', 'codes', 'scales')] + [1e-6])


def mix_and_norm(rng, early, norm, n=3):
    b = dict(streams=bf16(rng, (n, 4 * HIDDEN), -8, 3), mix=np.abs(floats(rng, (n, 4), -2, 0)), norm=bf16(rng, HIDDEN, -2, 2), out=junk(rng, (n, HIDDEN), np.uint16), before=junk(rng, (n, HIDDEN), np.uint16))
    return b, Call(f'rt_mhc_pre_mix_rmsnorm_kernel<{str(early).lower()}>', n, 256, ['streams', 'mix', 'norm' if norm else None, DTYPE['BF16'], 'out', n, HIDDEN, 1e-6, None, None, 'before' if norm else None]), \
        Call('mix_and_norm_early' if early else 'mix_and_norm', n, 256, [Slice('streams'), Slice('mix'), Slice('norm', None if norm else 0), Slice('out'), Slice('before', None if norm else 0), 1e-6])


@test('mix_and_norm', cases=[dict(norm=True), dict(norm=False)])
def _(rng, norm): return mix_and_norm(rng, False, norm)
@test('mix_and_norm_early', cases=[dict(norm=True), dict(norm=False)])
def _(rng, norm): return mix_and_norm(rng, True, norm)


@test('update_streams', cases=[dict(bands=1), dict(bands=4)])
def _(rng, bands, n=3):
    band = HIDDEN // bands; whole = bf16(rng, (bands, n, band))
    b = dict(streams=bf16(rng, (n, 4 * HIDDEN)), narrow=whole, wide=floats(rng, (n, HIDDEN)), post=floats(rng, (n, 4), -3, 1), mix=floats(rng, (n, 16), -3, 0), out=junk(rng, (n, 4 * HIDDEN), np.uint16))
    cpp = Call('rt_mhc_post_update_kernel<true>', (3, n), 256, ['streams', 'narrow', 'post', 'mix', 'out', n, HIDDEN, band]) if bands > 1 else Call('rt_mhc_post_update_kernel<false>', (3, n), 256, ['streams', 'wide', 'post', 'mix', 'out', n, HIDDEN, 0])
    return b, cpp, Call('update_streams', (10, n), 256, [Slice('streams'), Slice('narrow', None if bands > 1 else 0), Slice('wide', 0 if bands > 1 else None), Slice('post'), Slice('mix'), Slice('out'), bands, band // 8])


@test('balance_mixes', cases=[dict(parts=k) for k in (0, 4, 8, 16, 40)])
def _(rng, parts, n=5):
    b = dict(mixes=floats(rng, (n, 24), -6, 2), split=floats(rng, (max(parts, 1), n, 24), -6, 2), scales=np.abs(floats(rng, n, -3, 1, 0)), factors=floats(rng, 3, -3, 1), offsets=floats(rng, 24, -3, 1),
             before=junk(rng, (n, 4), np.float32), after=junk(rng, (n, 4), np.float32), matrix=junk(rng, (n, 16), np.float32))
    return b, Call('rt_mhc_split_sinkhorn_kernel', n, 16, ['mixes', 'factors', DTYPE['F32'], 'offsets', DTYPE['F32'], 'before', 'after', 'matrix', n, 'split' if parts else None, 'scales' if parts else None, parts or 4]), \
        Call('balance_mixes', n, 16, [Slice('mixes', 0 if parts else None), Slice('split', None if parts else 0), Slice('scales', None if parts else 0), Slice('factors'), Slice('offsets'), Slice('before'), Slice('after'), Slice('matrix'), parts])


# ---------------------------------------------------------------- head.rs
def logits(rng, n, width):
    it = floats(rng, (n, width))
    for row in range(0, n, 3): it.view(np.uint32)[row, rng.integers(0, width)] = rng.choice([0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF])
    return it


@test('find_bad_logits', cases=[dict(keep=0), dict(keep=1)])
def _(rng, keep, n=40, width=1000):
    return dict(logits=logits(rng, n, width), faults=junk(rng, n, np.uint32)), Call(('rt_logits_nonfinite_kernel', 'rt_logits_fault_or_kernel')[keep], n, 256, ['logits', 'faults', n, width]), Call('find_bad_logits', n, 256, [Slice('logits'), Slice('faults'), width, keep])


@test('mark_bad_drafts')
def _(rng, width=1000):
    return dict(logits=logits(rng, 40, width), faults=junk(rng, 40, np.uint32)), Call('rt_logits_fault_or_slot_kernel', 8, 256, ['logits', 'faults', 2, 11, 8, 0x77, width]), Call('mark_bad_drafts', 8, 256, [Slice('logits'), Slice('faults'), width, 2, 11, 0x77])


@test('best_of_ranks')
def _(rng, n=50):
    it = np.zeros((4, n), np.dtype([('score', '<f8'), ('id', '<i4'), ('more', '<u4')])); it['score'] = rng.integers(-3, 3, (4, n)); it['id'] = rng.integers(0, 9, (4, n)); it['more'] = rng.integers(0, 3, (4, n)); it['score'][0, 3] = np.nan
    return dict(gathered=it, out=junk(rng, (n, 4), np.uint32)), Call('rt_lm_head_reduce4_argmax_kernel<4>', 2, 32, ['gathered', 'out', n]), Call('best_of_ranks', 2, 32, [Slice('gathered'), Slice('out')])


@test('choose_tokens', cases=[dict(masked=True, hot=False), dict(masked=True, hot=True), dict(masked=False, hot=True)])
def _(rng, masked, hot, n=10, width=3000):
    words = 2 * width // 32 + 1
    b = dict(logits=floats(rng, (n, width), -3, 5), seeds=raw(rng, n, np.uint64), positions=raw(rng, n, np.uint64), temperatures=np.where(rng.random(n) < (0.8 if hot else 0), rng.uniform(0.2, 2, n), 0).astype(np.float32),
             limited=(rng.random(n) < 0.5).astype(np.uint8), allowed=raw(rng, (n, words), np.uint32), scores=junk(rng, n, np.float64), ids=junk(rng, n, np.int32))
    b['logits'][1] = 1.0; b['hidden'] = np.zeros((n, HIDDEN), np.uint16); b['hidden'][:, ::777] = 0x8000; b['hidden'][np.arange(n), rng.integers(0, HIDDEN, n)] = rng.integers(1, 0x7F80, n); b['hidden'][5, b['hidden'][5] != 0] = 0x8000
    if hot: b['logits'][5] = 1.0  # all lanes have a fault, and which tokens each skips depends on their timing
    return b, Call(f'rt_lm_head_local_argmax_kernel<{"true" if masked else "false"}>', n, 256, ['logits', 'seeds', 'positions', 'temperatures', 'scores', 'ids', n, width, width, 'hidden', 'allowed' if masked else None, 'limited' if masked else None, words]), \
        Call('choose_tokens', n, 256, [Slice('logits'), Slice('hidden'), Slice('seeds'), Slice('positions'), Slice('temperatures'), Slice('limited', None if masked else 0), Slice('allowed', None if masked else 0), Slice('scores'), Slice('ids'), Slice('ids', 0), width, width, words])


# ---------------------------------------------------------------- pages.rs
@test('read_sets', module='kinds', cases=[dict(tests=3, per_set=2), dict(tests=1, per_set=8, blocks=1), dict(tests=5, per_set=1, blocks=3), dict(tests=2, per_set=2, rare=True)], by_grid=('next', 'clocks'))
def _(rng, tests, per_set, blocks=2, rare=False, pages=5):
    memory = np.zeros((pages, 1024, 32, 4, 4), np.uint32) if rare else rng.integers(0, 1 << 32, (pages, 1024, 32, 4, 4), np.uint32); which = rng.integers(0, pages, tests * per_set).astype(np.uint32)
    # The warp that reads this row has the number in the end that makes it write to `sink`.
    if rare: which = np.array([2, 0, 1, 4], np.uint32); memory[1, 77, ::3, 1, 2] = 0x9E3779B9
    # The clocks, then the counter and the sink as they are in one buffer of the C++. The C++ finds a page by its address.
    b = dict(memory=paged(memory.reshape(-1, 4)), pages=which, numbers=junk(rng, tests * per_set, np.uint32), next=np.zeros(1, np.uint32), clocks=junk(rng, tests + 2, np.uint64), sink=junk(rng, 33, np.uint32))
    log = per_set.bit_length() - 1
    return b, Call('read_tests_kernel', blocks, 128, ['numbers', tests, log, 10, 511, 0, 'next', 'clocks', 'sink'], ticks=True), \
        Call('read_sets', blocks, 128, [Slice(k) for k in ('memory', 'pages', 'next', 'clocks', 'sink')] + [tests, per_set], ticks=True), ('numbers',), dict(numbers={4 * k: ('memory', int(page) << 21, True) for k, page in enumerate(which)})


# ---------------------------------------------------------------- slots.rs
@test('commit_win_ring')
def _(rng): return dict(ring=junk(rng, 2 * 2621440, np.uint16)), Call('rt_fork_commit_win_ring_kernel', 40, 256, ['ring', 1, 0, 4094, 40, 4]), Call('commit_win_ring', 1600 // 40, 256, [Slice('ring'), 1, 0, 4094, 4])


@test('unpack_window')
def _(rng, n=13):
    return dict(packed=np.concatenate([fp8(rng, (n, 512)), scales(rng, (n, 16))], 1), values=junk(rng, (n, 512), np.uint16)), Call('rt_kv_win_mxfp8_dequant_to_bf16_kernel', 2, 256, ['packed', 'values', n]), Call('unpack_window', 4, 256, [Slice('packed'), Slice('values'), n])


@test('find_faults')
def _(rng, n=6):
    it = bf16_any(rng, (n, HIDDEN)); it[1, 77] = 0x7F80; it[4, 5119] = 0xFFC1
    return dict(hidden=it, faults=junk(rng, n, np.uint32)), Call('rt_row_fault_kernel', n, 256, ['hidden', 'faults', n, HIDDEN]), Call('find_faults', n, 256, [Slice('hidden'), Slice('faults')])


@test('gather_hidden')
def _(rng, n=3, rows=4):
    b = dict(hidden=junk(rng, (rows, HIDDEN), np.uint16), slots=np.array([2, 0, 3], np.uint32), streams=junk(rng, (n, 4 * HIDDEN), np.uint16), mix=junk(rng, (n, 4), np.float32))
    return b, Call('rt_gather_slots_last_hidden_h4_kernel', n, 256, ['hidden', 'slots', 'streams', 'mix', n, rows]), Call('gather_hidden', 1 + (5120 * n - 1) // 256, 256, [Slice('hidden'), Slice('slots'), Slice('streams'), Slice('mix'), rows, n])


# ---------------------------------------------------------------- main.rs
@test('act_quant_mxfp8', module='engine')
def _(rng, n=3):
    it = np.stack([floats(rng, 32, k, k + 6) for k in rng.integers(-60, 60, n * HIDDEN // 32)]).reshape(n, HIDDEN)
    return dict(input=it, fp8=junk(rng, (n, HIDDEN), np.uint8), scales=junk(rng, (n, HIDDEN // 32), np.uint8)), Call('ds41_act_quant_mxfp8_kernel', n * 40, 128, ['input', 'fp8', 'scales', n, HIDDEN]), Call('act_quant_mxfp8', n * 40, 128, [Slice('input'), Slice('fp8'), Slice('scales')])




# ---------------------------------------------------------------- the state of a slot
SLOTS = 2


@test('snapshot_win_ring', flips=12, cases=[dict(base=125, rows=16), dict(base=-1, rows=3)])
def _(rng, base, rows):
    b = dict(ring=junk(rng, (SLOTS, 40, 128, 512), np.uint16), saved=junk(rng, (SLOTS, 40, 16, 512), np.uint16))
    return b, Call('rt_kv_win_ring_snapshot_kernel', (2, 40, rows), 256, ['ring', 'saved', 1, base, rows, 40]), Call('snapshot_win_ring', 40 * rows, 256, [Slice('ring'), Slice('saved'), 1, base, rows])


@test('restore_win_ring', flips=12, cases=[dict(base=125, length=127, rows=14), dict(base=40, length=46, rows=5), dict(base=40, length=38, rows=4)])
def _(rng, base, length, rows):
    b = dict(ring=junk(rng, (SLOTS, 40, 128, 512), np.uint16), saved=junk(rng, (SLOTS, 40, 16, 512), np.uint16))
    return b, Call('rt_kv_win_ring_restore_kernel', (2, 40, rows), 256, ['saved', 'ring', 1, base, length, rows, 40]), \
        Call('restore_win_ring', 40 * rows, 256, [Slice('saved'), Slice('ring'), 1, base, length, rows])


@test('snapshot_slots', flips=12)
def _(rng, slots=3):
    """The C++ gets a list of slots, and the port has a place for each slot."""
    base, rows = np.array([125, 7, 300], np.uint32), np.array([16, 0, 4], np.uint32)
    b = dict(ring=junk(rng, (slots, 40, 128, 512), np.uint16), saved=junk(rng, (slots, 40, 16, 512), np.uint16), key=junk(rng, (slots, 3, 512), np.uint32), score=junk(rng, (slots, 3, 512), np.uint32),
             at=junk(rng, (slots, 3), np.uint32), saved_key=junk(rng, (slots, 3, 512), np.uint32), saved_score=junk(rng, (slots, 3, 512), np.uint32), saved_at=junk(rng, (slots, 3), np.uint32),
             base_of=junk(rng, slots, np.uint32), even_at=junk(rng, (slots, 24), np.uint32), bases=base, rows=rows)
    items = np.full((64, 3), (-1, 0, 0), np.int32); items[:slots] = [(s, base[s], rows[s]) for s in range(slots)]
    return b, Call('rt_kv_spec_snapshot_batch_kernel', (41, slots), 256, ['ring', 'saved', 'key', 'score', 'at', 'saved_key', 'saved_score', 'saved_at', 'base_of', 'even_at', np.int32(slots).tobytes() + items.tobytes(), 40]), \
        Call('snapshot_slots', (41, slots), 1024, [Slice('bases'), Slice('rows'), Slice('ring'), Slice('key'), Slice('score'), Slice('at'), Slice('saved'), Slice('saved_key'), Slice('saved_score'), Slice('saved_at'), Slice('base_of'), Slice('even_at'), slots])


def carries(rng, slots=3):
    return {**{k: junk(rng, (slots, 3, 512), np.uint32) for k in ('saved_key', 'saved_score', 'key', 'score')}, **{k: junk(rng, (slots, 3, 8, 512), np.uint32) for k in ('even_key', 'even_score')},
            **{k: np.full((slots, 3), 7, np.uint32) for k in ('saved_at', 'at')}, 'even_at': np.full((slots, 3, 8), 2**32 - 1, np.uint32)}


@test('restore_carry', cases=[dict(length=n) for n in (100, 101, 1)])
def _(rng, length):
    b = carries(rng); b['at'][1, 0] = b['saved_at'][1, 1] = b['even_at'][1, 2, 5] = b['even_at'][1, 2, 7] = b['even_at'][1, 1, 2] = 100
    names = ['saved_key', 'saved_score', 'saved_at', 'even_key', 'even_score', 'even_at', 'key', 'score', 'at']
    return b, Call('rt_kv_restore_carry_kernel', 3, 256, [*names, 1, length]), Call('restore_carry', 3, 256, [*map(Slice, names), 3, 1, length])


@test('commit_carry')
def _(rng):
    b = carries(rng); b['at'][2, 0] = b['even_at'][2, 1, 3] = b['at'][2, 1] = 100; names = ['even_key', 'even_score', 'even_at', 'key', 'score', 'at']
    return b, Call('rt_fork_commit_carry_from_spec_even_kernel', 3, 256, [*names, 2, 0, 100]), Call('commit_carry', 3, 256, [*map(Slice, names), 3, 2, 0, 100])


@test('copy_entry', cases=[dict(entry=e, wide=w, source=s) for e, w, s in ((130, True, 0), (63, False, 3), (64, True, 2))])
def _(rng, entry, wide, source, most=4, pages=6):
    """Without a wide pool the C++ gets null pointers, and the port empty slices."""
    b = dict(key=junk(rng, (pages, 64, 512), np.uint16), fp4=junk(rng, (pages, 64, 288), np.uint8), wide=junk(rng, (pages, 64, 128), np.uint16), index=junk(rng, (pages, 4352), np.uint8), table=np.full((3, 4, most), -1, np.int32))
    b['table'][1, :, :3] = [[0, 1, 2]] * 4; b['table'][2, :, :3] = [[3, 4, 5]] * 4; b['table'][2, 3, 0] = -1; page = entry // 64
    big = (lambda name: name if wide else None); some = (lambda name: Slice(name) if wide else Slice(name, 0))
    return b, Call('rt_fork_copy_single_comp_entry_kernel', 1, 256, ['table', big('key'), 'fp4', big('wide'), 'index', 1, 2, entry, source, most]), \
        Call('copy_entry', 1, 256, [Slice('table'), some('key'), Slice('fp4'), some('wide'), Slice('index'), (4 + source) * most + page, (8 + source) * most + page, entry % 64])


def pack_candidates(rng, early, mode, n=40):
    b = dict(scores=rng.normal(size=n), ids=rng.integers(0, 129280, n).astype(np.int32), out=junk(rng, (n, 4), np.uint32), fault=np.array([5], np.uint32), faults=rng.integers(0, 3, 64).astype(np.uint32),
             fault_at=rng.integers(0, 20, 64).astype(np.uint32), cleared_at=rng.integers(0, 3, 64).astype(np.uint32), slots=rng.integers(-1, 65, n).astype(np.int32), positions=(rng.integers(0, 21, n) - 1).astype(np.int32))
    many = mode not in ('plain', 'fault')
    of = dict(fault=mode == 'fault', faults=many, fault_at=mode in ('slots', 'no positions'), cleared_at=many, slots=many, positions=mode in ('slots', 'no places'))
    c = {k: k if on else None for k, on in of.items()}; r = {k: Slice(k) if on else Slice(k, 0) for k, on in of.items()}
    return b, Call(f'rt_lm_head_pack_arg_cands_kernel<{str(early).lower()}>', 2, 32, ['scores', 'ids', 'out', n, c['fault'], 4, c['faults'], c['fault_at'], c['cleared_at'], c['slots'], c['positions']]), \
        Call('pack_candidates_early' if early else 'pack_candidates', 2, 32, [Slice('scores'), Slice('ids'), Slice('out', n), r['fault'], 4, r['faults'], r['fault_at'], r['cleared_at'], r['slots'], r['positions']])


MODES = [dict(mode=m) for m in ('plain', 'fault', 'slots', 'no places', 'no positions')]
@test('pack_candidates', cases=MODES)
def _(rng, mode): return pack_candidates(rng, False, mode)
@test('pack_candidates_early', cases=MODES)
def _(rng, mode): return pack_candidates(rng, True, mode)


DTYPE = dict(F32=0, BF16=1)
if __name__ == '__main__': main('core')
