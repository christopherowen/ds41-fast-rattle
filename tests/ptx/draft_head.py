"""The heads of the drafter, kernels/draft_head."""
import struct
from inputs import *
from ptx import At, Call, Slice, Struct, main, test


# ---------------------------------------------------------------- learned.rs
def bank(slots, vocabulary, rank, first=0): return Struct('QQQQQiiii', 'weights', 'biases', None, None, None, slots, vocabulary, first, rank)


@test('forget')
def _(rng, vocabulary=1000):
    return dict(weights=junk(rng, vocabulary * 32, np.uint16), biases=junk(rng, vocabulary, np.uint16)), \
        Call('rt_hfd_reset_slot_kernel', 96, 256, ['weights', 'biases', vocabulary * 32, vocabulary]), Call('forget', 16, 256, [Slice('weights'), Slice('biases')])


# Which token is where on the list depends on the threads' timing. So the kernel that empties the list runs too.
@test('count_prompt', cases=[dict(n=5000, first=300), dict(n=100, first=0)])
def _(rng, n, first, vocabulary=700):
    grid = -(-n // 256); apply = [5000, 129280, 0.35, -0.6, 1.4, 2.0]
    b = dict(tokens=rng.integers(0, 1500, n).astype(np.int32), counts=np.zeros(vocabulary, np.int32), touched=junk(rng, vocabulary, np.int32), listed=i32(0), biases=bf16(rng, vocabulary, -8, 1))
    return b, [Call('rt_hfd_prime_count_kernel', grid, 256, ['tokens', n, first, vocabulary, 'counts', 'touched', 'listed'])] * 2 + \
        [Call('rt_hfd_prime_apply_kernel', 1, 512, ['biases', 'counts', 'touched', 'listed', 5000, vocabulary] + apply[1:])], \
        [Call('count_prompt', grid, 256, [Slice('tokens'), Slice('counts'), Slice('touched'), Slice('listed'), first])] * 2 + \
        [Call('lift_prompt', 1, 512, [Slice(k) for k in ('biases', 'counts', 'touched', 'listed')] + apply)], ('touched',)


@test('lift_prompt', cases=[dict(n=900), dict(n=0), dict(n=-1), dict(n=2000)])
def _(rng, n, vocabulary=1100):
    counts = rng.integers(0, 3, vocabulary) ** 4; counts[counts == 1] = -1
    b = dict(biases=bf16(rng, vocabulary, -8, 1), counts=counts.astype(np.int32), touched=rng.permutation(vocabulary).astype(np.int32), listed=i32(n))
    b['biases'][:4] = 0x7F80, 0xFFC0, 0x8000, 0x4100
    return b, Call('rt_hfd_prime_apply_kernel', 1, 512, ['biases', 'counts', 'touched', 'listed', 5000, vocabulary, 129280, 0.35, -0.6, 1.4, 2.0]), \
        Call('lift_prompt', 1, 512, [Slice(k) for k in ('biases', 'counts', 'touched', 'listed')] + [5000, 129280, 0.35, -0.6, 1.4, 2.0])


def learned(rng, slots, vocabulary, rank):
    it = dict(weights=bf16(rng, (slots, vocabulary, rank), -10, 0), biases=bf16(rng, (slots, vocabulary), -8, 1))
    for k in it.values(): k.reshape(-1)[rng.integers(0, k.size, 9)] = 0x7FC0
    return it


for rank in (16, 32):
    @test(f'recall{rank}')
    def _(rng, rank=rank, vocabulary=1000, depths=3, depth=1):
        b = learned(rng, 4, vocabulary, rank) | dict(slots=np.array([2, 0, 3, 99, -1], np.int32), keys=floats(rng, (5, rank), -4, 2), logits=floats(rng, (5 * depths, vocabulary), -4, 5))
        b['keys'][0, 3] = np.nan; b['logits'][1, 7] = np.inf
        grid = (-(-vocabulary * rank // 2048), 5)
        return b, Call(f'rt_hfd_add_logits_batched_kernel<{rank}>', grid, 256, [bank(4, vocabulary, rank), 'slots', 'keys', 'logits', 5, depths, depth, 2.5]), \
            Call(f'recall{rank}', grid, 256, [Slice(k) for k in ('weights', 'biases', 'slots', 'keys', 'logits')] + [vocabulary, depths, depth, 2.5])

    @test(f'learn{rank}', cases=[dict(limited=False), dict(limited=True)])
    def _(rng, limited, rank=rank, vocabulary=700, n=6):
        found = np.zeros(n, np.dtype([('z_p', '<f8', 8), ('z_q', '<f8', 8), ('p', '<f8', 8), ('q', '<f8', 8), ('rest', '<f8', 28)]))
        for k in ('z_p', 'z_q'): found[k] = rng.uniform(3, 6, (n, 8))
        for k in ('p', 'q'): found[k] = -rng.exponential(2, (n, 8))
        found['z_p'][1, 1] = np.inf; found['p'][0, 0] = -np.inf; found['z_q'][5] = np.nan
        verdicts = np.zeros(n, np.dtype([('accepted', '<i4'), ('token', '<i4'), ('proposed', '<i4'), ('more', '<i4', 3), ('w', '<f8', 18), ('mass', '<f8', 9)]))
        verdicts['accepted'] = [2, 5, 0, 7, 1, 2]; verdicts['proposed'] = [5, 5, 3, 7, 0, 4]; verdicts['mass'] = rng.uniform(-0.2, 1.3, (n, 9))
        b = learned(rng, 6, vocabulary, rank) | dict(
            slots=np.array([2, 0, 3, 5, 1, 4], np.int32), target_rows=(np.arange(n) * 8).astype(np.int32), draft_rows=(np.arange(n)[::-1] * 8).astype(np.int32),
            target_heat=np.array([1, 1.4, 0.8, 1, 1, 1.0]), draft_heat=np.array([1, 1, 1.2, 0.9, 1, 1.0]), target=floats(rng, (n * 8, vocabulary), -3, 4), draft=floats(rng, (n * 8, vocabulary), -3, 4),
            found=found, verdicts=verdicts, keys=floats(rng, (n * 8, rank), -5, 1), limits=np.array([5, 3, 9, 7, 1, 2], np.int32))
        b['target'][3, 5] = np.inf
        grid = (3, n); by = [1.0, 2.0, 0.99, 0.985, 2.0, 1.5, 0.25, 2.0]; names = 'slots target_rows draft_rows target_heat draft_heat target draft found verdicts keys'.split()
        return b, Call(f'rt_hfd_update_from_bv_device_kernel<{rank}>', grid, 256, [bank(6, vocabulary, rank)] + names + [n] + by + ['limits' if limited else None]), \
            Call(f'learn{rank}', grid, 256, [Slice('weights'), Slice('biases')] + [Slice(k) for k in names] + [Slice('limits', None if limited else 0), vocabulary] + by)


# ---------------------------------------------------------------- choose.rs
CHOICE = np.dtype([('score', '<f8'), ('token', '<i4'), ('sure', '<f4')])


def choices(rng, n):
    """Choices with many equal scores, for which the lower token counts."""
    it = np.zeros(n, CHOICE); it['score'] = rng.integers(-3, 3, n) / 4; it['token'] = rng.integers(0, 129280, n); it['sure'] = rng.uniform(0, 1, n)
    return it


@test('best_of_blocks', cases=[dict(parts=64), dict(parts=37), dict(parts=5, more=False)])
def _(rng, parts, more=True, drafts=5, first=3):
    b = dict(scores=rng.integers(-9, 9, (drafts, parts)) / 8, tokens=rng.integers(0, 129280, (drafts, parts)).astype(np.int32), sure=floats(rng, drafts), out=junk(rng, (12, 4), np.uint32), previous=junk(rng, drafts, np.int32))
    b['scores'][1] = -1e300
    return b, Call('dspark_argmax_final_pack_kernel<0>', drafts, 64, ['scores', 'tokens', 'sure' if more else None, 'out', 'previous' if more else None, drafts, parts, first]), \
        Call('best_of_blocks', drafts, 64, [Slice('scores'), Slice('tokens'), Slice('sure', None if more else 0), Slice('out', 12), Slice('previous', None if more else 0), drafts, parts, first])


@test('best_draft_of_ranks', cases=[dict(drafts=5), dict(drafts=1), dict(drafts=1, mailed=False), dict(drafts=3, rank=7)])
def _(rng, drafts, rank=2, mailed=True, first=3):
    b = dict(gathered=choices(rng, 4 * drafts), out=junk(rng, (12, 4), np.uint32), previous=junk(rng, drafts, np.int32), mail=junk(rng, 16 + 3 * 512, np.uint32))
    return b, Call('dspark_reduce4_argmax_pack_kernel<0>', drafts, 1, ['gathered', 'out', 'previous', drafts, rank, first, 'mail' if mailed and drafts == 1 else None]), \
        Call('best_draft_of_ranks', drafts, 1, [Slice('gathered', 4 * drafts), Slice('out', 12), Slice('previous'), At('mail'), int(mailed), drafts, rank, first])


@test('best_of_rows', cases=[dict(noise=1.0), dict(noise=0.3, vocabulary=700), dict(noise=0.0), dict(noise=1.0, more=False)])
def _(rng, noise, vocabulary=3000, more=True, drafts=5, depths=3, depth=1, first_token=64640, first=2):
    b = dict(logits=floats(rng, (drafts * depths, vocabulary), -2, 4), seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), temperatures=np.array([0.7, 0, 1.3, np.inf, 0.05], np.float32),
             sure=floats(rng, drafts), out=junk(rng, (12, 4), np.uint32), previous=junk(rng, drafts, np.int32))
    b['logits'][:, 5] = np.nan; b['logits'][4, 9] = np.inf; b['logits'][10, 20:300] = 7.5
    names = ('seeds', 'positions', 'temperatures')
    return b, Call('dspark_local_argmax_strided_pack_kernel<0>', drafts, 256, ['logits', *(k if more else None for k in names), noise, 'sure' if more else None, 'out', 'previous' if more else None, drafts, depths, depth, vocabulary, first_token, first]), \
        Call('best_of_rows', drafts, 256, [Slice('logits'), *(Slice(k, None if more else 0) for k in (*names, 'sure')), Slice('out', 12), Slice('previous', None if more else 0), noise, drafts, depths, depth, vocabulary, first_token, first])


# ---------------------------------------------------------------- calibrate.rs
SPREAD = np.dtype([('most', '<f8'), ('sum', '<f8'), ('moment', '<f8')])
FOLLOWED = np.dtype([('hash', '<u8'), ('token', '<i4'), ('sure', '<f4')])
SUFFIXES = np.dtype([('active', '<u4'), ('longest', '<u4'), ('last', '<i4', 5), ('known', '<i4'), ('most', '<f4'), ('least', '<f4'), ('pad', '<i4'),
                     ('chain_after', '<i4', 8), ('chain_token', '<i4', 8), ('chain_sure', '<f4', 8), ('chain_order', '<i4', 8), ('table', FOLLOWED, 128)], align=True)
PART = np.dtype([('score', '<f8'), ('most', '<f8'), ('sum', '<f8'), ('logit', '<f8'), ('token', '<i4'), ('found', '<i4'), ('suffix', '<i4'), ('order', '<i4'), ('suffix_sure', '<f4'), ('sure', '<f4')])
ALL = 2**64 - 1


def stir(x):
    x = x + 0x9E3779B97F4A7C15 & ALL; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9 & ALL; x = (x ^ x >> 27) * 0x94D049BB133111EB & ALL
    return x ^ x >> 31


def hash_of(tokens):
    h = stir(len(tokens) * 0x517CC1B727220A95 & ALL)
    for t in tokens: h = stir(h ^ (int(t) + 0x9E3779B97F4A7C15 + (h << 6) + (h >> 2) & ALL))
    return h or 1


def suffixes(rng, n, last=None):
    """Tables of `n` slots. Each has other tokens in most places, and matches for the last 5, 4, 3 or none of `last`."""
    it = np.zeros(n, SUFFIXES); it['active'] = 1; it['longest'] = 5; it['known'] = 5; it['most'] = 0.85; it['least'] = 0.02
    it['last'] = rng.integers(0, 129280, (n, 5)) if last is None else last
    for k in ('chain_token', 'chain_after'): it[k] = rng.integers(0, 129280, (n, 8))
    it['chain_sure'] = rng.uniform(0, 1, (n, 8)); it['chain_order'] = rng.integers(3, 9, (n, 8)); it['chain_after'][:, 1] = it['last'][:, 4]
    for slot in range(n):
        table = it[slot]['table']; full = rng.random(128) < 0.6
        table['hash'][full] = rng.integers(1, 2**64, full.sum(), np.uint64); table['token'] = rng.integers(0, 129280, 128); table['sure'] = rng.uniform(0.1, 1, 128)
        for order in {0: (5, 3), 1: (4,), 2: (3,), 3: ()}[slot % 4]:
            h = hash_of(it['last'][slot][5 - order:]); at = h & 127
            for step in range(slot % 7): table['hash'][(at + step) & 127] = 12345 + step
            table['hash'][(at + slot % 7) & 127] = h
    return it


@test('measure_spread', cases=[dict(kept=True), dict(kept=False), dict(kept=False, noise=0.0), dict(kept=True, warm=False)])
def _(rng, kept, noise=0.9, warm=True, drafts=3, depths=3, vocabulary=1500):
    b = dict(logits=floats(rng, (drafts * depths, vocabulary), -2, 4), temperatures=np.array([0.7, 1.4, 0.004], np.float32), spreads=junk(rng, (drafts * depths, 3), np.float64), kept=junk(rng, (drafts * depths, vocabulary), np.uint16))
    b['logits'][:, 7] = np.nan, *[np.inf] * 8; b['logits'][5] = -np.inf; b['logits'][8, :900] = np.nan
    return b, Call('dspark_p19c_base_entropy_kernel<0>', drafts * depths, 256, ['logits', 'temperatures' if warm else None, noise, 'spreads', 'kept' if kept else None, drafts, depths, vocabulary]), \
        Call('measure_spread', drafts * depths, 256, [Slice('logits'), Slice('temperatures', None if warm else 0), Slice('spreads', drafts * depths), Slice('kept', None if kept else 0), noise, drafts, depths, vocabulary])


@test('choose_scales', cases=[dict(ranks=4), dict(ranks=1), dict(ranks=9, depths=7), dict(ranks=3, more=False)])
def _(rng, ranks, depths=5, more=True, drafts=6):
    rows = drafts * depths; it = np.zeros((4, rows), SPREAD); near = rng.uniform(0, 30, rows)
    it['most'] = near + rng.normal(0, 1, (4, rows)); it['sum'] = 1 + rng.exponential(3, (4, rows)) * rng.integers(0, 9, rows); it['moment'] = -it['sum'] * rng.uniform(0, 1, (4, rows))
    it[1, 3] = it[3, 4] = (-1e300, 0, 0); it['most'][2, 5] = -900; it['sum'][:, 6] = 0; it['sum'][:, 7] = np.inf; it['moment'][:, 8] = 9
    b = dict(spreads=it, tables=rng.uniform(0.6, 1.5, (drafts, 40)).astype(np.float32), temperatures=np.array([0.7, 1, 0, 0.3, np.nan, 2], np.float32),
             ranges=junk(rng, rows, np.uint8), base=junk(rng, rows, np.float32), markov=junk(rng, rows, np.float32))
    names = ('ranges', 'base', 'markov')
    return b, Call('dspark_p19c_entropy_merge_and_scales_kernel<0>', rows, 1, ['spreads', 'tables' if more else None, 'temperatures' if more else None, *(k if more or k == 'base' else None for k in names), drafts, depths, ranks]), \
        Call('choose_scales', rows, 1, [Slice('spreads', 4 * rows), Slice('tables', drafts if more else 0), Slice('temperatures', None if more else 0), *(Slice(k, None if more or k == 'base' else 0) for k in names), drafts, depths, ranks])


@test('scale_rows')
def _(rng, drafts=4, depths=3, depth=1, vocabulary=1200):
    b = dict(logits=floats(rng, (drafts * depths, vocabulary), -2, 4), scales=np.array([0.8, 1, 1.3, np.float32(1.1)], np.float32)); grid = (3, drafts)
    return b, Call('dspark_p19c_scale_base_row_inplace_kernel<0>', grid, 256, ['logits', 'scales', drafts, depths, depth, vocabulary]), \
        Call('scale_rows', grid, 256, [Slice('logits'), Slice('scales'), drafts, depths, depth, vocabulary])


@test('start_suffix')
def _(rng, drafts=7):
    b = dict(tables=suffixes(rng, drafts), last=junk(rng, drafts * 5, np.int32), known=junk(rng, drafts, np.int32)); b['tables']['known'] = [5, 0, 3, -2, 9, 1, 4]
    return b, Call('dspark_p19c_init_ctx_kernel<0>', 1, drafts, ['tables', 'last', 'known', drafts]), Call('start_suffix', 1, 32, [Slice('tables', drafts), Slice('last'), Slice('known'), drafts])


@test('look_up_suffix', cases=[dict(depth=1), dict(depth=2), dict(depth=9)])
def _(rng, depth, drafts=24):
    last = rng.integers(0, 129280, (drafts, 5)).astype(np.int32); b = dict(tables=suffixes(rng, drafts, last), last=last, known=np.full(drafts, 5, np.int32), tokens=junk(rng, drafts, np.int32), sure=junk(rng, drafts, np.float32), orders=junk(rng, drafts, np.int32))
    b['tables']['active'][8] = 0; b['tables']['longest'][12] = 4; b['tables']['longest'][16] = 9; b['known'][9:12] = 2, 4, 3; b['tables']['chain_sure'][15] = 0; b['tables']['chain_token'][19] = -1; b['tables']['table']['sure'][20] = 0
    names = ('tokens', 'sure', 'orders')
    return b, Call('dspark_p19c_lookup_suffix_kernel<0>', 1, drafts, ['tables', 'last', 'known', *names, drafts, depth]), \
        Call('look_up_suffix', 1, 32, [Slice('tables', drafts), Slice('last'), Slice('known'), *map(Slice, names), drafts, depth])


@test('pack_parts', cases=[dict(parts=64), dict(parts=21), dict(parts=8, noise=0.0), dict(parts=8, more=False)])
def _(rng, parts, noise=0.9, more=True, drafts=7, depths=3, depth=2, vocabulary=1500, first_token=64640, first=2):
    b = dict(scores=rng.integers(-9, 9, (drafts, parts)) / 8, ids=rng.integers(0, 129280, (drafts, parts)).astype(np.int32), sure=floats(rng, drafts), logits=floats(rng, (drafts * depths, vocabulary), -2, 4),
             temperatures=np.array([0.7, 1.4, 0.004, 1, 0, 1, 1], np.float32), suffixes=(first_token + np.array([5, 1499, 700, -9, 6, 1500, 3])).astype(np.int32), suffix_sure=np.array([0.5, 0.9, 0.2, 0.3, 0.3, 0.6, 0.4], np.float32),
             orders=rng.integers(3, 6, drafts).astype(np.int32), out=junk(rng, (12, 14), np.uint32))
    b['logits'][2, 9] = np.nan; b['logits'][5, 1499] = np.inf; b['logits'][20] = -np.inf
    if parts == 21: b['suffixes'][3] = -1; b['suffix_sure'][6] = 0
    names = ('sure', 'logits', 'temperatures')
    return b, Call('dspark_p19c_pack_qmix_kernel<0>', drafts, 256, ['scores', 'ids', *(k if more else None for k in names), noise, *(k if more else None for k in ('suffixes', 'suffix_sure', 'orders')), 'out', drafts, depths, depth, vocabulary, first_token, parts, first]), \
        Call('pack_parts', drafts, 256, [Slice('scores'), Slice('ids'), *(Slice(k, None if more else 0) for k in (*names, 'suffixes', 'suffix_sure', 'orders')), Slice('out', 12), noise, drafts, depths, depth, vocabulary, first_token, parts, first])


@test('mix_suffix', cases=[dict(ranks=4), dict(ranks=4, depth=5), dict(ranks=1), dict(ranks=3, rank=7), dict(ranks=4, drafts=1), dict(ranks=4, noise=0.0), dict(ranks=2, more=False)])
def _(rng, ranks, rank=1, drafts=24, noise=0.9, more=True, depth=2, first=3):
    it = np.zeros((4, drafts), PART); it['score'] = rng.integers(-9, 9, (4, drafts)) / 8; it['token'] = rng.integers(0, 129280, (4, drafts)); it['sure'] = rng.uniform(0, 1, (4, drafts))
    it['most'] = rng.uniform(18, 22, drafts) + rng.normal(0, 1, (4, drafts)); it['sum'] = 1 + rng.exponential(1, (4, drafts)); it['logit'] = -np.inf
    owner = rng.integers(0, ranks if ranks < 4 else 4, drafts); it['found'][owner, range(drafts)] = 1; it['logit'][owner, range(drafts)] = rng.uniform(12, 19, drafts)
    it['suffix'] = rng.integers(0, 129280, drafts); it['order'] = rng.integers(3, 6, drafts); it['suffix_sure'] = rng.uniform(0.2, 1, drafts)
    if drafts > 20: it['suffix'][:, 3] = -1; it['suffix_sure'][:, 4] = 0; it['suffix_sure'][:, 5] = 1; it['logit'][:, 5:7] = -300; it[1, 7]['sum'] = it[3, 8]['sum'] = 0; it['sum'][:, 9] = 0; it['found'][:, 10] = 0; it['logit'][:, 11] = 60; it['suffix_sure'][:, 12] = 0.0001; it['sum'][:2, 13] = 0; it['suffix_sure'][:, 14] = np.inf
    tables = suffixes(rng, drafts); tables['most'][5 % drafts] = 1; tables['most'][6 % drafts] = 7; tables['least'][12 % drafts] = 0
    b = dict(gathered=it, tables=tables, seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), temperatures=np.full(drafts, 1.1, np.float32), ranges=rng.integers(0, 4, drafts).astype(np.uint8),
             out=junk(rng, (drafts + 5, 4), np.uint32), mixed=junk(rng, (drafts + 5, 10), np.uint32), previous=junk(rng, drafts, np.int32), last=rng.integers(0, 129280, (drafts, 5)).astype(np.int32), known=rng.integers(0, 6, drafts).astype(np.int32), mail=junk(rng, 16 + 3 * 512, np.uint32))
    b['temperatures'][15 % drafts] = 0 if drafts > 1 else 1.1
    names = ('tables', 'seeds', 'positions', 'temperatures', 'ranges', 'out', 'mixed', 'previous', 'last', 'known'); mailed = drafts == 1
    if not more: b['temperatures'][:] = 0.8
    absent = () if more else ('tables', 'seeds', 'positions', 'ranges', 'previous', 'known', 'last')
    cpp = {k: None if k in absent else k for k in names}
    return b, Call('dspark_p19c_reduce_qmix_kernel<0>', drafts, 1, ['gathered', cpp['tables'], cpp['seeds'], cpp['positions'], 'temperatures', noise, cpp['ranges'], 'out', 'mixed', cpp['previous'], cpp['last'], cpp['known'], drafts, depth, ranks, rank, first, 'mail' if mailed else None]), \
        Call('mix_suffix', drafts, 1, [Slice('gathered', 4 * drafts), *(Slice(k, 0 if k in absent else {'tables': drafts, 'out': drafts + 5, 'mixed': drafts + 5}.get(k)) for k in names), At('mail'), int(mailed), noise, drafts, depth, ranks, rank, first])


# ---------------------------------------------------------------- heads.rs
DRAFT5 = np.dtype([('codes', '<u4', (32, 2)), ('meta', '<u2', 32)])
TILE = np.dtype([('mask', '<u4'), ('offset', '<u4')])


def matrix(rng, n):
    """An int8 matrix. Most of its values are small, as those of the head are."""
    return np.clip(np.rint(rng.normal(0, 22, (n, 5120)) * rng.choice([1, 1, 1, 3], (n, 5120))), -128, 127).astype(np.int8)


def draft5(rng, n):
    """Tiles of random codes. The steps, places and exact values are random too, which is all that the kernel reads."""
    it = np.zeros((n, 10), DRAFT5); it['codes'] = rng.integers(0, 2**32, it['codes'].shape, np.uint64); it['meta'] = rng.integers(0, 2**16, it['meta'].shape)
    return it


def packed7(w):
    """`pack_head` for seven bits (include/ds41_dspark_packed_head.hpp). A lane has sixteen values, four to a word."""
    n = len(w); it = w.astype(np.uint8).reshape(n * 10, 32, 4, 4).astype(np.uint32); words = lambda x: (x << np.arange(4, dtype=np.uint32) * 8).sum(-1, dtype=np.uint32)
    low = np.stack([words(it[:, :, k] & 63 | (it[:, :, 3] >> 2 * k & 3) << 6) for k in range(3)], 1)
    bits = lambda of: ((it >> of & 1) << np.arange(4)[:, None] + 4 * np.arange(4)).sum((-1, -2)).astype(np.uint16)
    wrong = ((it >> 7 & 1 ^ it >> 6 & 1) << np.arange(4)[:, None] + 4 * np.arange(4)).sum((-1, -2)).astype(np.uint16)
    tiles = np.zeros(n * 10, TILE); tiles['mask'] = ((wrong != 0).astype(np.uint32) << np.arange(32, dtype=np.uint32)).sum(1, dtype=np.uint32)
    count = (wrong != 0).sum(1); tiles['offset'] = np.cumsum(count) - count
    return dict(tiles=tiles, low=low, seventh=bits(6), patches=wrong[wrong != 0])


def head_view(n, draft=None, tiles='tiles'): return Struct('QQQQiiiiQ', tiles, 'low', 'seventh', 'patches', n, 5120, 7, 0, draft)


def full_states(rng, m, n): return dict(x=bf16(rng, (m, 5120), -6, 2), scales=np.abs(floats(rng, n, -12, -6, 0)), y=junk(rng, (m, n), np.float32))


ADAPTER = ('u', 'h', 'by')


def adapter(rng, m, n):
    it = dict(u=bf16(rng, (n, 16), -4, 0), h=floats(rng, (m, 16), -4, 0), by=floats(rng, m, -2, 1, 0.3)); return it


for split in (False, True):
    @test('build_int4_split' if split else 'build_int4')
    def _(rng, split=split, n=3):
        w = matrix(rng, n); w[1, 64:96] = 0; w[2, 7] = -128; b = dict(to=junk(rng, (n, 2560), np.uint8), scales=junk(rng, (n, 160), np.uint8), low=np.zeros(1, np.uint8)); tail = ['to', 'scales', n, 5120]
        if not split: return b | dict(w=w), Call('dspark_int4_build_from_int8_kernel<0>', n, 256, ['w', *tail]), Call('build_int4', n, 256, [Slice('w'), Slice('low', 0), Slice('to'), Slice('scales'), n])
        v = w.view(np.uint8) ^ 0x80; pair = lambda x: x[:, ::2] | x[:, 1::2] << 4
        return b | dict(w=pair(v >> 4), low=pair(v & 15)), Call('dspark_int4_build_from_split_nibble_kernel<0>', n, 256, ['w', 'low', *tail]), Call('build_int4_split', n, 256, [Slice('w'), Slice('low'), Slice('to'), Slice('scales'), n])


for rows, exact in ((1, True), (4, False), (5, True), (6, True), (7, True), (8, False)):
    @test(f'int8_rows{rows}', cases=[dict(adapted=False), dict(adapted=True)] + [dict(adapted=True, m=rows - 1)] * (not exact))
    def _(rng, adapted, rows=rows, exact=exact, m=None, n=6):
        m = m or rows; b = full_states(rng, m, n) | dict(w=matrix(rng, n)) | adapter(rng, m, n); by = [k if adapted else None for k in ADAPTER]
        return b, Call(f'dspark_int8_head_gemv_kernel<{rows}, {str(exact).lower()}, 0, false>', 2, (32, 4), ['x', 'w', 'scales', 'y', m, n, 5120, *by, Struct('QQQQiiiiQ', None, None, None, None, 0, 0, 0, 0, None)]), \
            Call(f'int8_rows{rows}', (2, 1), (32, 4), [Slice(k) for k in ('x', 'w', 'scales', 'y')] + [Slice(k, None if adapted else 0) for k in ADAPTER] + [m, n])

for rows in range(1, 9):
    @test(f'draft_rows{rows}')
    def _(rng, rows=rows, n=6):
        b = full_states(rng, rows, n) | dict(draft=draft5(rng, n)) | packed7(matrix(rng, n))
        return b, Call(f'dspark_int8_head_gemv_kernel<{rows}, true, 5, false>', 2, (32, 4), ['x', None, 'scales', 'y', rows, n, 5120, None, None, None, head_view(n, 'draft')]), \
            Call(f'draft_rows{rows}', (2, 1), (32, 4), [Slice('x'), Slice('draft', 10 * n), Slice('scales'), Slice('y'), n])

    @test(f'packed_rows{rows}')
    def _(rng, rows=rows, n=6):
        b = full_states(rng, rows, n) | packed7(matrix(rng, n))
        return b, Call(f'dspark_int8_head_gemv_kernel<{rows}, true, 7, false>', 2, (32, 4), ['x', None, 'scales', 'y', rows, n, 5120, None, None, None, head_view(n)]), \
            Call(f'packed_rows{rows}', (2, 1), (32, 4), [Slice('x'), Slice('tiles', 10 * n), *map(Slice, ('low', 'seventh', 'patches', 'scales', 'y')), n])


@test('refine_best')
def _(rng, m=3, n=600):
    b = full_states(rng, m, n) | packed7(matrix(rng, n)); b['y'][:] = floats(rng, (m, n), -3, 3, 0.1); b['y'][0, 100:130] = 99; b['y'][1, 512:] = -np.inf; b['y'][2, 256:512] = -np.abs(b['y'][2, 256:512]); b['y'][2, 300] = -0.0; b['y'][2, 290] = 0
    return b, Call('dspark_int8_head_gemv_kernel<1, true, 7, true>', (3, m), (32, 4), ['x', None, 'scales', 'y', 1, n, 5120, None, None, None, head_view(n)]), \
        Call('refine_best', (3, m), (32, 4), [Slice('x'), Slice('tiles', 10 * n), *map(Slice, ('low', 'seventh', 'patches', 'scales', 'y')), m, n])


def int4(rng, n): return dict(w=junk(rng, (n, 2560), np.uint8), groups=rng.integers(0, 129, (n, 160)).astype(np.uint8))


@test('int4_rows1')
def _(rng, n=6):
    b = full_states(rng, 1, n) | int4(rng, n)
    return b, Call('dspark_int4_head_gemv_kernel<1, true>', 2, (32, 4), ['x', 'w', 'groups', 'scales', 'y', 1, n, 5120]), Call('int4_rows1', (2, 1), (32, 4), [Slice(k) for k in ('x', 'w', 'groups', 'scales', 'y')] + [n])


@test('int4_small', cases=[dict(m=8), dict(m=3)])
def _(rng, m, n=45):
    b = full_states(rng, m, n) | int4(rng, n)
    return b, Call('dspark_int4_head_mma_kernel<0>', 2, 128, ['x', 'w', 'groups', 'scales', 'y', m, n, 5120]), Call('int4_small', 2, 128, [Slice(k) for k in ('x', 'w', 'groups', 'scales', 'y')] + [m, n])


for rows, columns, up, across, stages in ((16, 64, 1, 8, 2), (32, 64, 2, 4, 2), (48, 64, 3, 4, 2), (64, 64, 4, 2, 2), (80, 32, 5, 2, 2), (96, 64, 6, 2, 1), (112, 64, 7, 2, 1), (128, 64, 4, 2, 1)):
    @test(f'int8_tiles{rows}', cases=[dict(adapted=False), dict(adapted=True)], flips=12)
    def _(rng, adapted, rows=rows, columns=columns, up=up, across=across, stages=stages):
        m, n = rows - 5 if rows < 128 else 150, columns + 13; grid = (2, 1 + (m > rows)); block = up * across * 32
        b = full_states(rng, m, n) | dict(w=matrix(rng, n), groups=np.zeros(1, np.uint8)) | adapter(rng, m, n); by = [k if adapted else None for k in ADAPTER]
        return b, Call(f'dspark_int8_head_mma_kernel<{rows}, {columns}, {up}, {across}, {stages}>', grid, block, ['x', 'w', 'scales', 'y', m, n, 5120, *by]), \
            Call(f'int8_tiles{rows}', grid, block, [Slice('x'), Slice('w'), Slice('groups', 0), Slice('scales'), Slice('y')] + [Slice(k, None if adapted else 0) for k in ADAPTER] + [m, n])

    @test(f'int4_tiles{rows}', flips=12)
    def _(rng, rows=rows, columns=columns, up=up, across=across):
        m, n = rows - 5 if rows < 128 else 150, columns + 13; grid = (2, 1 + (m > rows)); block = up * across * 32
        b = full_states(rng, m, n) | int4(rng, n) | dict(none=np.zeros(4, np.float32))
        return b, Call(f'dspark_int4_head_mma_batched_kernel<{rows}, {columns}, {up}, {across}>', grid, block, ['x', 'w', 'groups', 'scales', 'y', m, n, 5120]), \
            Call(f'int4_tiles{rows}', grid, block, [Slice(k) for k in ('x', 'w', 'groups', 'scales', 'y')] + [Slice('none', 0)] * 3 + [m, n])


# ---------------------------------------------------------------- markov.rs
def flag(x): return str(x).lower()


def markov(rng, drafts, wide, int8, vocabulary, first, depths, adapted=False, short=False, scaled=False, rows=70):
    """The logits and the Markov head's two matrices, with a head for the whole vocabulary or for this rank's part."""
    b = dict(logits=floats(rng, (drafts * depths, vocabulary), -2, 4), previous=rng.integers(0, rows, drafts).astype(np.int32), embedding=bf16(rng, (rows, wide), -5, -1), head=bf16(rng, (vocabulary, wide), -5, 0))
    if short: b['head'] = b['head'][:vocabulary - 45]
    if drafts > 2: b['previous'][1:3] = -1, rows
    b['logits'][:, 5] = np.nan; b['logits'][:, 77] = np.inf; b['logits'][-1, 20:300] = 7.5
    if int8: b |= dict(int8=np.clip(np.rint(rng.normal(0, 22, (vocabulary, wide))), -128, 127).astype(np.int8), int8_scales=np.abs(floats(rng, vocabulary, -9, -5, 0)))
    # Tokens that the head doesn't change, many of them with the same logit.
    b['logits'][:, 300:600] = np.round(b['logits'][:, 300:600] * 2) / 2; b['head'][300:600] = 0
    if int8: b['int8'][300:600] = 0
    if adapted: b |= dict(u=bf16(rng, (vocabulary, 16), -4, 0), h=floats(rng, (drafts, 16), -4, 0), by=np.where(np.arange(drafts) % 3 == 1, 0, floats(rng, drafts, -1, 1)).astype(np.float32))
    if adapted: b['u'][300:600] = 0
    if scaled: b |= dict(base_scales=floats(rng, drafts, -1, 1, 0), scales=floats(rng, drafts, -1, 1, 0))
    return b


def given(b, *names): return [k if k in b else None for k in names]
def slices(b, *names): return [Slice(k) if k in b else Slice(next(iter(b)), 0) for k in names]


for rows, warps, tile, wide in ((1, 32, 32, 256), (1, 32, 32, 512), (4, 32, 32, 256), (4, 32, 32, 512), (8, 24, 32, 256), (8, 16, 32, 512), (16, 24, 16, 256)):
    for int8 in (False, True):
        @test(f'top_token{rows}{"_wide" * (wide == 512)}{"_int8" * int8}', flips=12, cases=[
            dict(noise=1.0), dict(noise=0.4, adapted=True, scaled=True, extra=True), dict(noise=0.0, fewer=True, base_scale=0.7), dict(noise=1.0, short=not int8, fewer=True, extra=True, bare=True), dict(noise=1.0, vocabulary=3500 if rows == 1 else 2600)])
        def _(rng, noise, rows=rows, warps=warps, tile=tile, wide=wide, int8=int8, fewer=False, extra=False, bare=False, base_scale=1.0, first=64640, vocabulary=1501, depths=3, depth=1, parts=2, **how):
            drafts = max(1, rows - 3) if fewer else rows + 2 * (rows > 4)
            b = markov(rng, drafts, wide, int8, vocabulary, first, depths, **how) | dict(seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), temperatures=rng.choice([0.7, 1.3, 0.05, 0, np.inf], drafts, p=[.4, .3, .1, .1, .1]).astype(np.float32),
                                                                                         scores=junk(rng, (drafts, parts), np.float64), tokens=junk(rng, (drafts, parts), np.int32))
            if extra: b |= dict(mixed=junk(rng, b['logits'].shape, np.float32), added=junk(rng, b['logits'].shape, np.uint16))
            if not bare: b['temperatures'][0] = 0.7
            if bare: del b['seeds'], b['positions'], b['temperatures']
            stride, base = (2, 0) if noise == 0.4 else (-1, -1); real = (2, 0) if noise == 0.4 else (depths, depth); grid = (parts, -(-drafts // rows))
            return b, Call(f'dspark_markov_argmax_batched_part_kernel<{rows}, {warps}, {tile}, {wide}, {flag(int8)}>', grid, warps * 32, [
                'logits', 'previous', 'embedding', len(b['embedding']), 'head', len(b['head']), *given(b, 'seeds', 'positions', 'temperatures'), noise, 'scores', 'tokens', *given(b, 'mixed'), drafts, depths, depth, vocabulary, first, wide, parts, base_scale, 1.0, stride, base,
                *given(b, 'base_scales', 'scales', 'added', 'u', 'h', 'by', 'int8', 'int8_scales')]), \
                Call(f'top_token{rows}{"_wide" * (wide == 512)}{"_int8" * int8}', grid, warps * 32, slices(b, 'logits', 'previous', 'embedding', 'head', 'int8', 'int8_scales', 'seeds', 'positions', 'temperatures', 'base_scales', 'scales', 'u', 'h', 'by', 'scores', 'tokens', 'mixed', 'added') +
                     [noise, base_scale, 1.0, drafts, depths, depth, *real, vocabulary, first, parts])


for most, rows, warps, tile, wide in ((12, 1, 32, 32, 256), (12, 1, 32, 32, 512), (12, 4, 32, 32, 256), (12, 4, 24, 32, 512), (12, 8, 16, 32, 256), (12, 16, 10, 16, 256), (4, 4, 32, 32, 512), (4, 8, 24, 32, 256), (4, 8, 16, 32, 512), (4, 16, 16, 16, 256)):
    for int8 in (False, True):
        name = f'{"many" if most == 12 else "few"}{rows}{"_wide" * (wide == 512)}{"_int8" * int8}'
        # The tilings that all counts share have a case for each.
        counts = (4, 1, 2, 4) if most == 4 else (12, 1, 2, 4) if rows == 1 or (rows, wide) == (4, 256) else (12,) * 4
        @test(name, flips=12, cases=[dict(count=counts[0]), dict(count=counts[1], adapted=True, scaled=True, extra=True), dict(count=counts[2], fewer=True, base_scale=0.7), dict(count=counts[3], short=not int8, fewer=True, extra=True, bare=True), dict(count=counts[3], vocabulary=2600)])
        def _(rng, count, name=name, rows=rows, warps=warps, tile=tile, wide=wide, int8=int8, fewer=False, extra=False, bare=False, base_scale=1.0, first=64640, vocabulary=1501, depths=3, depth=1, parts=2, scaled=False, **how):
            drafts = max(1, rows - 3) if fewer else rows + 2 * (rows > 4)
            b = markov(rng, drafts, wide, int8, vocabulary, first, depths, **how) | dict(temperatures=rng.choice([0.7, 1.3, 0.05, 0, np.inf], drafts).astype(np.float32), out=junk(rng, (drafts, parts, 28), np.uint32))
            if extra: b |= dict(mixed=junk(rng, b['logits'].shape, np.float32))
            if scaled: b |= dict(base_scales=floats(rng, drafts, -1, 1, 0))
            b['temperatures'][0] = 0.7
            if bare: del b['temperatures']
            stride, base = (2, 0) if scaled else (-1, -1); real = (2, 0) if scaled else (depths, depth); grid = (parts, -(-drafts // rows)); scale = 1.3 if scaled else 1.0
            return b, Call(f'dspark_markov_asym_lse_clean_batched_part_kernel<{rows}, {warps}, {tile}, {wide}, {count}, {flag(int8)}>', grid, warps * 32, [
                'logits', 'previous', 'embedding', len(b['embedding']), 'head', len(b['head']), *given(b, 'temperatures'), 'out', *given(b, 'mixed'), drafts, depths, depth, vocabulary, first, wide, parts, base_scale, scale, stride, base,
                *given(b, 'base_scales', 'u', 'h', 'by'), None, None, *given(b, 'int8', 'int8_scales')]), \
                Call(name, grid, warps * 32, slices(b, 'logits', 'previous', 'embedding', 'head', 'int8', 'int8_scales', 'temperatures', 'base_scales', 'u', 'h', 'by', 'out', 'mixed') + [base_scale, scale, drafts, depths, depth, *real, vocabulary, first, parts, count])


# ---------------------------------------------------------------- candidates.rs
FOUND = np.dtype([('values', '<f4', 12), ('tokens', '<i4', 12), ('log', '<f4'), ('most', '<f4'), ('sum', '<f4'), ('by', '<f4')])


def found(rng, shape, counts, by, first=0):
    """Lists of the best tokens of parts of the vocabulary, sorted, with what the rest weighs."""
    it = np.zeros(shape, FOUND).reshape(-1); by = np.broadcast_to(by, shape).reshape(-1); counts = np.broadcast_to(counts, shape).reshape(-1)
    for i, one in enumerate(it):
        n = counts[i]; one['values'] = -np.inf; one['tokens'] = -1; values = np.sort(rng.normal(4, 3, n).astype(np.float32))[::-1]; values[:2] = values[:1] if n and i % 3 == 0 else values[:2]
        if i % 7 in (0, 3): values = np.round(values * 2) / 2  # so that lists have the same values
        one['values'][:n] = values; one['tokens'][:n] = np.sort(rng.choice(2000, n, replace=False)) + 2000 * i + first
        most, total = ((values[-1] if n else 2) - 0.3) * by[i], rng.uniform(1, 40)
        one['most'], one['sum'], one['by'], one['log'] = (most, total, by[i], most + np.log(total)) if i % 5 != 4 else (-np.inf, 0, by[i], -np.inf)
    return it.reshape(shape)


@test('join_parts', cases=[dict(count=12), dict(count=4), dict(count=2), dict(count=1, parts=64)])
def _(rng, count, parts=19, drafts=3, first=2):
    b = dict(found=found(rng, (drafts, parts), rng.integers(0, count + 1, (drafts, parts)), np.array([[1.4], [1.0], [0.8]], np.float32)), out=junk(rng, (8, 28), np.uint32))
    return b, Call(f'dspark_asym_lse_final_pack_kernel<{count}>', drafts, 64, ['found', 'out', drafts, parts, first]), Call('join_parts', drafts, 64, [Slice('found', drafts * parts), Slice('out', 8), drafts, parts, first, count])


@test('best_of_rank', pairs='ptxas 13.5.79 fuses none of them in either kernel, so that ptx.py compares what runs; without noise the temperature is one, and the products are exact', cases=[dict(count=12), dict(count=4), dict(count=2), dict(count=1), dict(count=12, deep=True), dict(count=12, clean=8), dict(count=4, clean=4), dict(count=2, clean=4), dict(count=1, clean=4), dict(count=12, bare=True)])
def _(rng, count, clean=0, deep=False, bare=False, vocabulary=5000, depths=3, depth=1, first_token=64640, first=2):
    drafts = 1 if deep else 4; rows = 1 if not deep else depths; depth = 0 if deep else depth
    b = dict(logits=floats(rng, (drafts * depths, vocabulary), -2, 4), temperatures=np.array([0.7, 1.3, 0, 0.05], np.float32)[:drafts], seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), out=junk(rng, (8, 28), np.uint32))
    b['logits'][:, ::3] = np.round(b['logits'][:, ::3] * 2) / 2; b['logits'][:, 5] = np.nan; b['logits'][:, 77] = np.inf; b['logits'][-2, 20:300] = 7.5
    if bare: del b['temperatures']
    kind = f'{count}, {clean or count}, {4 if clean else 0}, {flag(deep)}'; noise = ('seeds', 'positions')
    return b, Call(f'dspark_local_asym_lse_strided_pack_kernel<{kind}>', (drafts, rows), 256, ['logits', *given(b, 'temperatures'), 'out', drafts, depths, depth, vocabulary, first_token, first, *(noise if clean else (None, None))]), \
        Call('best_of_rank', (drafts, rows), 256, [*slices(b, 'logits', 'temperatures', *noise), Slice('out', 8), drafts, depths, depth, vocabulary, first_token, first, count, clean])


# ---------------------------------------------------------------- shortlist.rs
LISTED = np.dtype([('token', '<i4'), ('logit', '<f4'), ('scale', '<f4'), ('unused', '<f4'), ('row', 'i1', 256)])


@test('list_best', cases=[dict(), dict(vocabulary=140, depths=1)], flips=12)
def _(rng, vocabulary=2500, depths=2, first=64640):
    logits = floats(rng, (depths, vocabulary), -1, 4); logits[0, ::7] = np.round(logits[0, ::7]); logits[0, 9] = np.nan; logits[-1, 40:80] = -np.inf; logits[0, 100] = np.inf
    b = dict(logits=logits, head=matrix(rng, vocabulary)[:, :256], scales=floats(rng, vocabulary, -9, -5, 0), out=junk(rng, (depths, 128, 68), np.uint32))
    return b, Call('dspark_shortlist_extract_top128_i8_kernel', depths, 256, ['logits', 'head', 'scales', 'out', depths, vocabulary, first]), Call('list_best', depths, 256, [Slice('logits'), Slice('head'), Slice('scales'), Slice('out', depths * 128), depths, vocabulary, first])


@test('choose_listed', cases=[dict(), dict(ranks=1, each=128, scale=0.6, mailed=False), dict(ranks=2, previous=-1)])
def _(rng, ranks=4, each=60, depths=3, base_scale=1.1, scale=1.3, mailed=True, previous=5, tokens=300):
    listed = np.zeros((ranks, depths, each), LISTED); n = ranks * each
    for depth in range(depths): listed['token'][:, depth] = rng.choice(tokens, n, replace=False).reshape(ranks, each)
    listed['logit'] = np.round(rng.normal(3, 2, listed.shape)); listed['scale'] = np.abs(floats(rng, listed.shape, -8, -6, 0)); listed['row'] = np.clip(np.rint(rng.normal(0, 30, (*listed.shape, 256))), -127, 127)
    listed['token'][0, :, 3] = -1; listed['logit'][0, :, 3] = 99; listed['logit'][-1, 1, 5:9] = 40; listed['row'][-1, 1, 5:9] = 0; listed['row'][:, -1] = 0
    b = dict(listed=listed.view(np.uint8).reshape(ranks, depths, each * 272), previous=i32(previous), embedding=bf16(rng, (tokens - 20, 256), -4, 0), out=junk(rng, (depths, 4), np.uint32), mail=junk(rng, 16 + 3 * 512, np.uint32))
    return b, Call('dspark_shortlist_1ag_rollout_kernel', 1, 256, ['listed', 'previous', 'embedding', tokens - 20, 'out', ranks, depths, each, base_scale, scale, 'mail' if mailed else None]), \
        Call('choose_listed', 1, 256, [Slice('listed', ranks * depths * each), Slice('previous'), Slice('embedding'), Slice('out', depths), At('mail'), int(mailed), ranks, depths, each, base_scale, scale])


# ---------------------------------------------------------------- reduce.rs
def rules(shares=True, learned=True, race=False, two=False): return struct.pack('<7d4?B3xQ', 1.5, 0.2, 1.3, 1.1, 0.05, 3.5, 0.85, shares, learned, race, two, 0, 0)


@test('choose_from_lists', pairs='ptxas 13.5.79 fuses none of them in either kernel, so that ptx.py compares what runs; the only one that it fuses is a product taken from 0, where it makes no difference; nothing runs those of a first list with more than 16 tokens, since a list has 12',
      named='without the learned numbers, the C++ takes the chance that a token left out is above for each token of the lists, and the port only for the three that it returns', flips=40, cases=[
    dict(), dict(step=9, sure=False), dict(ranks=1), dict(ranks=3, each=12), dict(each=12, race=True), dict(each=12, race=True, close=True), dict(each=3, race=True), dict(each=2, ranks=2),
    dict(learned=False), dict(learned=False, close=True), dict(learned=False, two=True, close=True), dict(learned=False, limit=0.9, close=True), dict(learned=False, each=12, race=True),
    dict(cold=True), dict(cold=True, each=12), dict(shares=False), dict(each=0), dict(each=1, ranks=1), dict(each=1, ranks=1, cold=True), dict(bare=True)])
def _(rng, ranks=4, each=None, step=1, sure=True, close=False, limit=1.0, cold=False, bare=False, drafts=7, first=3, **which):
    counts = np.array([12, 2, 1, 1])[:ranks, None] if each is None else np.full((ranks, 1), each); warmth = np.zeros(drafts, np.float32) if cold else np.array([0.7, 1.0, 1.3, 0.7, 0.2, 1.0, 0.7], np.float32)
    by = np.where(warmth > 0, 1 / np.where(warmth > 0, warmth, 1), 1).astype(np.float32); lists = found(rng, (ranks, drafts), np.broadcast_to(counts, (ranks, drafts)), by)
    if close: lists['values'] = lists['values'][..., :1] + (lists['values'] - lists['values'][..., :1]) * 0.05
    lists['by'][:, 1] = 0.8; lists['by'][0, 5] = 0; lists['tokens'][-1, 2] = lists['tokens'][0, 2]; lists['values'][0, 3, 1:2] = np.nan; lists['most'][:, 6] = -np.inf; lists['log'][:, 6] = -np.inf
    b = dict(lists=lists, seeds=rng.integers(0, 2**64, drafts, np.uint64), positions=rng.integers(0, 2**40, drafts, np.uint64), temperatures=warmth, limits=np.full(drafts, limit, np.float32), sure=np.where(np.arange(drafts) == 2, -1, rng.random(drafts)).astype(np.float32),
        out=junk(rng, (drafts + first, 12), np.uint32), previous=junk(rng, drafts, np.int32))
    if not sure: del b['sure']
    if bare: b = {k: b[k] for k in ('lists', 'out')}
    names = ('seeds', 'positions', 'temperatures', 'limits', 'sure')
    return b, Call('dspark_reduce_asym_top16_lse_pack_kernel<0>', drafts, 32, ['lists', ranks, *given(b, *names), rules(**which), step, 'out', *given(b, 'previous'), drafts, first]), \
        Call('choose_from_lists', drafts, 32, [Slice('lists', ranks * drafts), *slices(b, *names), Slice('out', drafts + first), Slice('previous', drafts) if 'previous' in b else Slice('lists', 0), rules(**which), ranks, drafts, step, first])


# ---------------------------------------------------------------- svd.rs
def halves(rng, shape): return floats(rng, shape, -9, -4).astype(np.float16)
def states(rng, m, rank): return dict(z=rng.integers(-127, 128, (m, rank)).astype(np.int8), z_scales=np.abs(floats(rng, m, -7, -4, 0)))


for rows, exact in ((1, True), (4, False), (5, True), (7, True), (8, False)):
    @test(f'factor{rows}', cases=[dict()] + [dict(m=rows - 1)] * (not exact), flips=12)
    def _(rng, rows=rows, exact=exact, m=None, rank=7):
        m = m or rows; b = dict(x=bf16(rng, (m, 5120), -6, 2), vt=halves(rng, (rank, 5120)), z=junk(rng, (m, rank), np.float32))
        return b, Call(f'dspark_svd_project_gemv_kernel<{rows}, {str(exact).lower()}>', 4, (32, 2), ['x', 'vt', 'z', m, rank, 5120]), Call(f'factor{rows}', (4, 1), (32, 2), [Slice(k) for k in b] + [m, rank])

    @test(f'screen{rows}', cases=[dict(), dict(rank=352)] + [dict(m=rows - 1)] * (not exact), flips=12)
    def _(rng, rows=rows, exact=exact, m=None, rank=256, n=28):
        m = m or rows; b = states(rng, m, rank) | dict(u=rng.integers(-127, 128, (n, rank)).astype(np.int8), scales=np.abs(floats(rng, n, -9, -6, 0)), y=junk(rng, (m, n), np.float32))
        return b, Call(f'dspark_svd_screen_dp4a_kernel<{rows}, {str(exact).lower()}>', 2, (32, 4), [*b, m, n, rank]), Call(f'screen{rows}', (2, 1), (32, 4), [Slice(k) for k in b] + [m, n, rank])

for rows, up, across in ((16, 1, 4), (32, 2, 4), (64, 4, 2)):
    @test(f'factor_tiles{rows}', flips=12)
    def _(rng, rows=rows, up=up, across=across, rank=43):
        m = rows - 5 if rows < 64 else 77; grid = (2, 1 + (m > rows)); block = up * across * 32
        b = dict(x=bf16(rng, (m, 5120), -6, 2), vt=halves(rng, (rank, 5120)), z=junk(rng, (m, rank), np.float32)); b['x'][0, 7:11] = 0x7F80, 0xFF80, 0x4B00, 0xCB00
        return b, Call(f'dspark_svd_project_mma_kernel<{rows}, 32, {up}, {across}>', grid, block, [*b, m, rank, 5120]), \
            Call(f'factor_tiles{rows}', grid, block, [Slice('x'), Slice('x', 0), Slice('vt'), Slice('x', 0), Slice('z'), m, rank, 640])

for rows, columns, up, across in ((16, 64, 1, 8), (32, 64, 2, 4), (48, 64, 3, 4), (64, 64, 4, 2), (80, 32, 5, 2), (96, 64, 6, 2), (128, 64, 4, 2)):
    @test(f'screen_tiles{rows}', cases=[dict(), dict(rank=352), dict(rank=96)], flips=12)
    def _(rng, rows=rows, columns=columns, up=up, across=across, rank=256):
        m, n = rows - 5 if rows < 128 else 150, columns + 13; grid = (2, 1 + (m > rows)); block = up * across * 32
        b = states(rng, m, rank) | dict(u=rng.integers(-127, 128, (n, rank)).astype(np.int8), scales=np.abs(floats(rng, n, -9, -6, 0)), y=junk(rng, (m, n), np.float32))
        return b, Call(f'dspark_svd_screen_int8_mma_kernel<{rows}, {columns}, {up}, {across}>', grid, block, [*b, m, n, rank]), Call(f'screen_tiles{rows}', grid, block, [Slice(k) for k in b] + [m, n, rank // 16])


@test('shorten_state', cases=[dict(), dict(rank=704)])
def _(rng, m=4, rank=256):
    b = dict(z=floats(rng, (m, rank), -3, 3), out=junk(rng, (m, rank), np.int8), scales=junk(rng, m, np.float32)); b['z'][0, 3:6] = np.nan, np.inf, -np.inf; b['z'][1] = 0; b['z'][2, 9] = 1e30
    return b, Call('dspark_svd_quantize_z_kernel<0>', m, 256, [*b, m, rank]), Call('shorten_state', m, 256, [Slice(k) for k in b] + [m, rank])


for each in (2, 4, 8, 16):
    @test(f'best_of_share{each}', flips=12)
    def _(rng, each=each, m=2, n=20000):
        logits = floats(rng, (m, n), -3, 4); logits[0] = np.round(logits[0]); logits[:, 5:8] = np.nan, np.inf, -np.inf; logits[1, 64:96] = np.nan; logits[1, 1088:1120] = logits[1, 2112:2144] = logits[1, 3136:3168] = logits[1, 4160:4192] = -np.inf
        for k in range(5184, n, 1024): logits[1, k:k + 32] = np.nan
        logits[1, 70] = 2.5
        b = dict(logits=logits, out=junk(rng, (m, 32 * each), np.int32))
        return b, Call(f'dspark_svd_strided_topk_kernel<{each}>', (32, m), 128, [*b, m, n, 32]), Call(f'best_of_share{each}', (32, m), 128, [Slice(k) for k in b] + [m, n])


def exact(rng, form, n):
    """The head's own matrix in one of its forms, with the rows' scales if it has any."""
    if form == 'bf16': return dict(w=bf16(rng, (n, 5120), -9, -4))
    planes = dict(w=matrix(rng, n)) if form == 'whole' else dict(w=junk(rng, (n, 2560), np.uint8), low=junk(rng, (n, 2560), np.uint8))
    return planes | dict(scales=np.abs(floats(rng, n, -12, -6, 0)))


for form, cpp, rust in (('whole', 'int8', 'int8'), ('split', 'split_nibble', 'split'), ('bf16', 'bf16', 'bf16')):
    rest = dict(whole=['w', 'scales'], split=['w', 'low', 'scales'], bf16=['w'])[form]
    planes = [Slice(k) if k in rest else Slice('x', 0) for k in ('w', 'low', 'scales')]

    @test(f'rescore_{rust}', flips=12)
    def _(rng, form=form, cpp=cpp, rust=rust, rest=rest, planes=planes, m=2, n=20, each=8):
        listed = np.stack([rng.permutation(n)[:each] for _ in range(m)]).astype(np.int32); listed[0, 3] = -1; listed[1, 5] = n
        b = exact(rng, form, n) | dict(x=bf16(rng, (m, 5120), -6, 2), listed=listed, y=junk(rng, (m, n), np.float32))
        return b, Call(f'dspark_svd_rescore_{cpp}_inplace_kernel<0>', (2, m), (32, 4), ['x', 'listed', *rest, 'y', m, n, 5120, each]), \
            Call(f'rescore_{rust}', (2, m), (32, 4), [Slice('x'), Slice('listed'), *planes, Slice('y'), m, n, each])

    @test(f'rescore_{rust}_once', cases=[dict(turns=1), dict(turns=2)], flips=12)
    def _(rng, turns, form=form, cpp=cpp, rust=rust, rest=rest, planes=planes, m=11, n=18, each=64):
        heads = np.full(n, -1, np.int32); after = np.full(m * each, -1, np.int32); wanted = dict(enumerate([11, 1, 2, 3, 4, 5, 9, 0, 0, 6, 8, 1, 0, 7, 10, 1, 1, 2]))
        for token, count in wanted.items():
            for draft in rng.permutation(m)[:count]: at = draft * each + token; after[at] = heads[token]; heads[token] = at
        b = exact(rng, form, n) | dict(x=bf16(rng, (m, 5120), -6, 2), heads=heads, next=after, y=junk(rng, (m, n), np.float32))
        return b, Call(f'dspark_svd_rescore_{cpp}_union_kernel<0>', (2, turns), (32, 4), ['x', 'heads', 'next', *rest, 'y', m, n, 5120, each, 6]), \
            Call(f'rescore_{rust}_once', (2, turns), (32, 4), [Slice('x'), Slice('heads'), Slice('next'), *planes, Slice('y'), m, n, 6])


@test('forget_lists')
def _(rng, n=3000):
    return dict(heads=junk(rng, n, np.int32)), Call('dspark_svd_union_init_kernel<0>', 5, 256, ['heads', n]), Call('forget_lists', 5, 256, [Slice('heads', n)])


# The order of a token's places depends on the threads' timing. So a kernel that doesn't mind it reads the lists.
@test('join_lists')
def _(rng, n=100, m=9, each=64):
    listed = np.stack([rng.permutation(n)[:each] for _ in range(m)]).astype(np.int32); listed[3, 5:20] = -1; listed[7, 9:14] = n
    b = dict(listed=listed, heads=np.full(n, -1, np.int32), x=bf16(rng, (m, 5120), -6, 2), w=bf16(rng, (n, 5120), -9, -4), y=junk(rng, (m, n), np.float32)); grid = -(-m * each // 256)
    return b, [Call('dspark_svd_union_scatter_kernel<0>', grid, 256, ['listed', 'heads', m * each, n]), Call('dspark_svd_rescore_bf16_union_kernel<0>', (25, 1), (32, 4), ['x', 'heads', 'listed', 'w', 'y', m, n, 5120, each, 6])], \
        [Call('join_lists', grid, 256, [Slice('listed', m * each), Slice('heads')]), Call('rescore_bf16_once', (25, 1), (32, 4), [Slice('x'), Slice('heads'), Slice('listed'), Slice('w'), Slice('x', 0), Slice('x', 0), Slice('y'), m, n, 6])], ('listed', 'heads')


# ---------------------------------------------------------------- gather_once.rs
def keys(values, tokens):
    """`key` of ds41_dspark_gumbel_1ag.hpp."""
    bits = np.asarray(values, np.float32).view(np.uint32).astype(np.uint64); bits[bits == 1 << 31] = 0; tokens = np.asarray(tokens)
    return np.where(((bits & 0x7FFFFFFF) >= 0x7F800000) | (tokens < 0), 0, np.where(bits >> 31 == 1, bits ^ 0xFFFFFFFF, bits ^ (1 << 31)) << np.uint64(17) | (0x1FFFF - tokens).astype(np.uint64)).astype(np.uint64)


@test('best_of_tile', flips=12)
def _(rng, vocabulary=6000, depths=2):
    logits = floats(rng, (depths, vocabulary), -3, 4); logits[0, ::5] = np.round(logits[0, ::5]); logits[:, 7:11] = (np.nan, np.inf, -np.inf, -0.0); logits[1, 4096:4200] = -np.inf
    b = dict(logits=logits, out=junk(rng, (depths, 16, 64), np.uint64)); grid = (4, depths)
    return b, Call('select_tiles', grid, 256, ['logits', 'out', vocabulary]), Call('best_of_tile', grid, 256, [Slice('logits'), Slice('out'), vocabulary])


@test('best_of_tiles', flips=12)
def _(rng, vocabulary=6000, depths=2, first=64640):
    it = keys(np.round(rng.normal(3, 3, (depths, 1024)) * 4) / 4, np.stack([rng.choice(vocabulary, 1024, replace=False) for _ in range(depths)])); it[0, 60:] = 0
    b = dict(keys=it, head=matrix(rng, vocabulary)[:, :256], scales=floats(rng, vocabulary, -9, -5, 0), out=junk(rng, (depths, 64, 68), np.uint32))
    return b, Call('pack_rows', depths, 256, ['keys', 'head', 'scales', 'out', first]), Call('best_of_tiles', depths, 256, [Slice('keys'), Slice('head'), Slice('scales'), Slice('out', depths * 64), first])


@test('score_listed', cases=[dict(), dict(previous=-1), dict(previous=999, scale=0.6)])
def _(rng, previous=5, depths=3, depth=1, base_scale=1.1, scale=1.3, tokens=300):
    listed = np.zeros((4, depths, 64), LISTED); listed['token'] = rng.integers(0, 129280, listed.shape); listed['logit'] = rng.normal(3, 2, listed.shape); listed['scale'] = np.abs(floats(rng, listed.shape, -8, -6, 0))
    listed['row'] = rng.integers(-128, 128, (*listed.shape, 256)); listed['token'][0, :, 3] = -1; listed['logit'][1, :, 4] = -np.inf; listed['logit'][2, :, 5] = -0.0; listed['row'][2, :, 5] = 0
    b = dict(listed=listed.view(np.uint8).reshape(4, depths, 64 * 272), previous=i32(previous), embedding=bf16(rng, (tokens, 256), -4, 0), out=junk(rng, 256, np.uint64))
    return b, Call('score_rows', 32, 256, ['listed', 'previous', 'embedding', tokens, depths, depth, base_scale, scale, 'out']), Call('score_listed', 32, 256, [Slice('listed', 4 * depths * 64), Slice('previous'), Slice('embedding'), Slice('out'), depths, depth, base_scale, scale])


@test('pack_listed', cases=[dict(), dict(there=9), dict(there=17, temperature=0), dict(temperature=np.inf)])
def _(rng, there=256, temperature=0.7):
    it = keys(np.round(rng.normal(3, 3, 256) * 8) / 8, rng.choice(129280, 256, replace=False)); it[rng.permutation(256)[there:]] = 0
    b = dict(keys=it, temperature=np.array([temperature], np.float32), out=junk(rng, (5, 28), np.uint32))
    return b, Call('pack_top16', 1, 256, ['keys', 'temperature', 'out']), Call('pack_listed', 1, 256, [Slice('keys'), Slice('temperature'), Slice('out', 4)])


# ---------------------------------------------------------------- adapter.rs
@test('context_of')
def _(rng, rows=3):
    b = dict(matrix=bf16(rng, (16, 5120), -9, -4), hidden=bf16(rng, (rows, 5120), -4, 2), out=junk(rng, (rows, 16), np.float32)); b['hidden'][2] = bf16(rng, 5120, -9, -7)
    return b, Call('project<0>', (16, rows), 256, ['matrix', 'hidden', 'out']), Call('context_of', (16, rows), 256, [Slice(k) for k in b])


# ---------------------------------------------------------------- weights.rs
@test('shorten_head', cases=[dict(wide=256), dict(wide=512), dict(wide=256, first=0, more=300), dict(wide=8, first=40)])
def _(rng, wide, first=101, vocabulary=150, more=20):
    """`more` than the rank's rows, or fewer if some are missing."""
    head = bf16(rng, (max(first + vocabulary + more - 40, 1), wide), -9, 1); head[first + 3] = 0; head[first + 5, :9:2] = 0x7F80; head[first + 6, 1] = 0x7FC1; head[first + 7] = np.where(rng.random(wide) < 0.5, 0x3F80, 0xBF80)
    head[first + 8] = bf16_any(rng, wide)
    b = dict(head=head, out=junk(rng, (vocabulary, wide), np.int8), scales=junk(rng, vocabulary, np.float32)); grid = (vocabulary + 3) // 4
    return b, Call('dspark_quant_mk_head_bf16_to_i8_kernel', grid, 128, ['head', len(head), first, 'out', 'scales', vocabulary, wide]), Call('shorten_head', grid, 128, [Slice('head'), Slice('out'), Slice('scales'), len(head), first, vocabulary, wide])


@test('shorten_bytes', pairs='the product of an FP4 number and a scale, which is a power of two, is exact', cases=[dict(), dict(rows=33, columns=320)])
def _(rng, rows=64, columns=512):
    tiles = columns // 32; w = fp8(rng, (rows, columns)); w[1] = raw(rng, columns); w[2] = 0; w[3] = w[3] & 0x8F; w[4:20] = np.clip(rng.normal(0x30, 6, (16, columns)), 0, 0x7E).astype(np.uint8) ^ rng.choice([0, 0x80], (16, columns)).astype(np.uint8)
    s = scales(rng, ((rows + 31) // 32, tiles)); s[0, :6] = (0, 1, 2, 3, 254, 255); s[-1, :2] = (7, 8)
    b = dict(w=w, s=s, out=junk(rng, (rows, columns // 2), np.uint8), scales=junk(rng, (rows, tiles), np.uint8)); grid = (rows * tiles + 255) // 256
    return b, Call('dspark_quant_fp8_to_mxfp4_kernel', grid, 256, ['w', 's', 'out', 'scales', rows, columns]), Call('shorten_bytes', grid, 256, [Slice(k) for k in b] + [rows, columns])


# ---------------------------------------------------------------- refiner.rs
def state(rng, shape): return rng.normal(0, 1, shape).astype(np.float32)
def weights(rng, int8, rows, columns):
    """A matrix of the refiner, and the scales of its rows if it is int8."""
    if not int8: return bf16(rng, (rows, columns), -9, -3), np.zeros(0, np.float32)
    return rng.integers(-127, 128, (rows, columns)).astype(np.int8), np.abs(floats(rng, rows, -13, -9, 0))


def scales_of(b, name): return name if b[name].size else None


for kind, value in (('bf16', np.uint16), ('f32', np.float32)):
    @test(f'shorten_rows{"_f32" * (kind == "f32")}')
    def _(rng, kind=kind, rows=6, columns=1000):
        it = floats(rng, (rows, columns), -9, 1) if kind == 'f32' else bf16(rng, (rows, columns), -9, 1); it[2] = 0; it[3, 700:] = it[3, 0]
        b = dict(it=it, out=junk(rng, (rows, columns), np.int8), scales=junk(rng, rows, np.float32))
        return b, Call(f'k_quant_row_sym_int8_{kind}<0>', rows + 1, 256, ['it', 'out', 'scales', rows, columns]), Call(f'shorten_rows{"_f32" * (kind == "f32")}', rows + 1, 256, [Slice(k) for k in b] + [rows, columns])


for int8 in (True, False):
    after = '' if int8 else '_bf16'

    @test(f'project1{after}', cases=[dict(token=7), dict(token=-1), dict(token=20)], flips=12)
    def _(rng, token, int8=int8, after=after, rows=10, tokens=20):
        w, s = weights(rng, int8, rows, 5120); b = dict(table=bf16(rng, (tokens, 5120), -7, 1), token=i32(token), w=w, scales=s, out=junk(rng, rows, np.float32))
        return b, Call(f'k_bf16_in_k5120_gemv_m1<{flag(int8)}>', 3, 128, ['table', 'token', tokens, 'w', scales_of(b, 'scales'), 'out', rows]), Call(f'project1{after}', 3, 128, [Slice(k) for k in b] + [rows])

    for m in (4, 5, 8):
        @test(f'project{m}{after}', cases=[dict(), dict(named=True)] if m == 8 else [dict(named=m == 4)], flips=12)
        def _(rng, named=False, int8=int8, after=after, m=m, rows=10, tokens=20):
            n = m + 2; w, s = weights(rng, int8, rows, 5120); b = dict(table=bf16(rng, (tokens, 5120), -7, 1), named=rng.integers(-1, tokens + 1, n * named).astype(np.int32), w=w, scales=s, out=junk(rng, (n, rows), np.float32))
            if named: b['named'][:3] = (3, tokens, -1)
            return b, Call(f'k_bf16_in_k5120_gemv<{flag(int8)}, {m}, {flag(named)}>', (2, 2), 256, ['table', 'named' if named else None, tokens, 'w', scales_of(b, 'scales'), 'out', n, rows]), Call(f'project{m}{after}', (2, 2), 256, [Slice(k) for k in b] + [n, rows])

    for m in (1, 4, 8):
        apart = lambda n, m=m, int8=int8: f'ptxas 13.5.79 leaves the products of the last draft of a tile apart: {n} mul.f32 give {n} FMUL' if int8 else None
        kind = f'<{flag(int8)}, {m}>'; drafts = m if m == 1 else m + m // 2; grid = lambda blocks, m=m: (blocks, 1 if m == 1 else 2)

        @test(f'fuse{m}{after}', cases=[dict(), dict(depth=0, token=99)], flips=12, fused=apart(2 + m))
        def _(rng, depth=2, token=3, int8=int8, kind=kind, drafts=drafts, grid=grid, name=f'fuse{m}{after}', tokens=40):
            by_token, token_scales = weights(rng, int8, 512, 320); by_word, word_scales = weights(rng, int8, 512, 256); its = rng.integers(0, tokens, drafts).astype(np.int32); its[-1] = token
            if drafts > 2: its[1] = -1
            b = dict(hidden=state(rng, (drafts, 5, 512)), slots=state(rng, (8, 5)), places=state(rng, (8, 512)), tokens=its, markov=bf16(rng, (tokens, 320), -4, 1), short=state(rng, (drafts, 256)), by_token=by_token, token_scales=token_scales, by_word=by_word, word_scales=word_scales, out=junk(rng, (drafts, 512), np.float32))
            return b, Call('k_input_fuse' + kind, grid(65), 256, ['hidden', 'slots', 'places', 'tokens', 'markov', tokens, 'short', 'by_token', scales_of(b, 'token_scales'), 'by_word', scales_of(b, 'word_scales'), 'out', drafts, depth]), Call(name, grid(65), 256, [Slice(k) for k in b] + [drafts, depth])

        @test(f'gate{m}{after}', cases=[dict(), dict(fresh=1)], flips=12)
        def _(rng, fresh=0, int8=int8, kind=kind, drafts=drafts, grid=grid, name=f'gate{m}{after}'):
            w, s = weights(rng, int8, 1024, 1024); b = dict(input=state(rng, (drafts, 512)), norm=state(rng, 512), state=state(rng, (drafts, 512)), w=w, scales=s, bias=state(rng, 1024)) | {k: junk(rng, (drafts, 512), np.float32) for k in ('even', 'renew', 'seen')}; b['input'][0, 9:] = 0
            return b, Call('k_gru_zr' + kind, grid(129), 256, ['input', 'norm', 'state', 'w', scales_of(b, 'scales'), 'bias', 'even', 'renew', 'seen', drafts, fresh]), Call(name, grid(129), 256, [Slice(k) for k in b] + [drafts, fresh])

        @test(f'update{m}{after}', cases=[dict(), dict(fresh=1)], flips=12)
        def _(rng, fresh=0, int8=int8, kind=kind, drafts=drafts, grid=grid, name=f'update{m}{after}'):
            w, s = weights(rng, int8, 512, 1024); b = dict(even=state(rng, (drafts, 512)), seen=state(rng, (drafts, 512)), renew=rng.random((drafts, 512)).astype(np.float32), w=w, scales=s, bias=state(rng, 512), state=state(rng, (drafts, 512)), out=junk(rng, (drafts, 512), np.float32)); b['bias'][:9] *= 20
            return b, Call('k_gru_n_update' + kind, grid(65), 256, ['even', 'seen', 'renew', 'w', scales_of(b, 'scales'), 'bias', 'state', 'out', drafts, fresh]), Call(name, grid(65), 256, [Slice(k) for k in b] + [drafts, fresh])

        @test(f'widen{m}{after}', flips=12)
        def _(rng, int8=int8, kind=kind, drafts=drafts, grid=grid, name=f'widen{m}{after}'):
            gate, gate_scales = weights(rng, int8, 1024, 512); up, up_scales = weights(rng, int8, 1024, 512); b = dict(it=state(rng, (drafts, 512)), norm=state(rng, 512), gate=gate, gate_scales=gate_scales, up=up, up_scales=up_scales, out=junk(rng, (drafts, 1024), np.float32))
            return b, Call('k_swiglu_gate_up' + kind, grid(129), 256, ['it', 'norm', 'gate', scales_of(b, 'gate_scales'), 'up', scales_of(b, 'up_scales'), 'out', drafts]), Call(name, grid(129), 256, [Slice(k) for k in b] + [drafts])

        @test(f'narrow{m}{after}', flips=12, fused=apart(1))
        def _(rng, int8=int8, kind=kind, drafts=drafts, grid=grid, name=f'narrow{m}{after}'):
            w, s = weights(rng, int8, 512, 1024); b = dict(it=state(rng, (drafts, 1024)), w=w, scales=s, out=state(rng, (drafts, 512)))
            return b, Call('k_ff_down_res' + kind, grid(65), 256, ['it', 'w', scales_of(b, 'scales'), 'out', drafts]), Call(name, grid(65), 256, [Slice(k) for k in b] + [drafts])

        @test(f'query{m}{after}', cases=[dict(), dict(depth=0, sure=False, scale=0.7)], flips=12)
        def _(rng, depth=2, sure=True, scale=1.0, int8=int8, kind=kind, drafts=drafts, grid=grid, name=f'query{m}{after}', tokens=40):
            w, s = weights(rng, int8, 320, 512); its = rng.integers(0, tokens, drafts).astype(np.int32)
            if drafts > 2: its[1:3] = (-1, tokens)
            b = dict(it=state(rng, (drafts, 512)), norm=state(rng, 512), w=w, scales=s, bias=state(rng, 320), markov_scales=state(rng, 8), logit_scales=rng.uniform(0, 1.5, 8).astype(np.float32), scale_weights=state(rng, 512) / 16, scale_bias=state(rng, 1), sure_weights=state(rng, 832) / 16, sure_bias=state(rng, 1), tokens=its, markov=bf16(rng, (tokens, 320), -4, 1), out=junk(rng, (drafts, 320), np.uint16), by=junk(rng, drafts, np.float32), sure=junk(rng, drafts, np.float32))
            return b, Call('k_w_out_bs_conf' + kind, grid(42), 256, ['it', 'norm', 'w', scales_of(b, 'scales'), 'bias', 'markov_scales', 'logit_scales', 'scale_weights', 'scale_bias', 'sure_weights', 'sure_bias', 'tokens', 'markov', tokens, 'out', 'by', 'sure' if sure else None, drafts, depth, scale]), \
                Call(name, grid(42), 256, [Slice(k) for k in b if k != 'sure'] + [Slice('sure', drafts if sure else 0), drafts, depth, scale])


# ---------------------------------------------------------------- dense.rs
def fp4(rng, rows, blocks, low=113, high=121):
    """Packed e2m1 codes, and a scale for 32 of a row's."""
    return raw(rng, (rows, blocks * 16)), scales(rng, (rows, blocks), low, high)


def codes(rng, rows, blocks): return fp8(rng, (rows, blocks * 32)), scales(rng, (rows, blocks), 118, 126)


class Wire:
    """The ring's control block and the GPU's state before a collective is sent, and its buffers of `size` bytes. `way`: a credit that is there, one that the card's flag gives, no flags from the card, a fault known or not, and the first use of the state."""
    def __init__(self, rng, way, size, dtype, counter):
        self.b = b = dict(control=np.zeros(29312, np.uint8), state=np.zeros(640, np.uint8), slab=junk(rng, 3 * size // dtype().nbytes, dtype), waves=np.zeros(128, np.uint8)); last, first = (1001, 1000) if way == 'first' else (1007, 1000)
        def word(name, at, value, kind=np.uint64): b[name][at:at + kind().nbytes] = np.array([value], kind).view(np.uint8)
        word('state', 0, last); word('state', 8, first); word('state', 16, 2, np.uint32); word('state', 20, way == 'known', np.uint32); word('state', 160, {'first': 0xFFFFFFFF, 'plain': 0}.get(way, 1), np.uint32)
        word('state', 224, last + (way == 'there')); word('state', 232, last + (way == 'there')); word('control', 28, 5 * (way == 'fault'), np.uint32); word('control', 32, 1, np.uint32); word('control', 36, 1, np.uint32); word('control', 40, 4096)
        for slot in range(3): word('control', 128 + 9728 * slot + 384, last - 2)
        self.links = dict(state={24 + 8 * slot: ('slab', slot * size) for slot in range(3)}); self.port = [Slice('control', 1), Slice('state', 1), Slice('slab', 3 * size // 4), Slice('waves', 1, counter)]


WAYS = [dict(way=it) for it in ('there', 'card', 'plain', 'first', 'fault', 'known')] + [dict(way='card', more=1)]; FLAGS = 1 << 31 | 5
BY_COUNTER = 'the last block to count itself acts, after all others'


def product(rng, tile, across, step, mode, bf, rows, columns, blocks, wide=None, first=0, skip=0, way=None, groups=1, more=0):
    """A layer whose weights have `wide` blocks a row, of which this rank takes `blocks` from `skip` on, from row `first` on. The grid has `more` blocks than it needs."""
    wide = wide or blocks; a, a_scales = codes(rng, rows, groups * blocks); w, w_scales = fp4(rng, first + groups * columns, wide); out = groups * columns; b = dict(a=a, a_scales=a_scales, w=w, w_scales=w_scales); links = {}; sink = [None, None, None, None, bytes(40)]
    if mode == 3: b |= dict(codes=junk(rng, (rows, out), np.uint8), code_scales=junk(rng, (rows, out // 32), np.uint8)); sink[2:4] = ['codes', 'code_scales']
    else: b['out'] = junk(rng, (rows, out), np.uint16 if bf else np.float32)
    if mode == 1: b |= dict(positions=np.concatenate([[0, 200000], rng.integers(0, 260000, max(rows - 2, 0))]).astype(np.int32)[:rows], frequencies=(1 / 10000 ** (np.arange(32) / 32)).astype(np.float32)); sink[:2] = ['positions', 'frequencies']
    if way: it = Wire(rng, way, rows * columns * 4, np.float32, 80); b |= it.b; links = it.links; sink[4] = Struct('QQQIII?3x', 'control', 'state', 'waves', 0, 3, FLAGS, True)
    grid = (columns // (across * 8) + more, -(-rows // tile), groups); at = first * wide + skip; w_, s_ = Slice('w', w.size // 16 - at, at * 16), Slice('w_scales', w_scales.size - at, at)
    cpp = Call(f'rt_linear_mxfp4_tc_decode_p20a_kernel<{flag(bf)}, {max(tile // 16, 1)}, {across}, {step}, 2, {mode}, 512, false, {tile}>', grid, max(tile // 16, 1) * across * 32,
               ['a', 'a_scales', 'w', 'w_scales', 'out' if 'out' in b else None, rows, columns, blocks * 32, first, skip * 32, wide * 32, groups * blocks * 32, blocks * 32 if groups > 1 else 0, out, columns if groups > 1 else 0, columns if groups > 1 else 0, *sink])
    return b, cpp, [Slice('a'), Slice('a_scales'), w_, s_], grid, wide, links


for tile, across, step in ((8, 2, 16), (16, 2, 16), (32, 2, 16), (64, 2, 8)):
    @test(f'dense{tile}', cases=[dict(), dict(rows=max(tile * 3 // 4 - 1, 1), blocks=37, wide=48, first=3, skip=9), dict(rows=tile + 5 if tile == 64 else 1, blocks=160)])
    def _(rng, tile=tile, across=across, step=step, rows=None, columns=32, blocks=32, **how):
        rows = rows or tile; b, cpp, port, grid, wide, _ = product(rng, tile, across, step, 0, True, rows, columns, blocks, **how)
        return b, cpp, Call(f'dense{tile}', grid, cpp.block, [*port, Slice('out', rows * columns // 2), rows, columns, blocks, wide])


for name, tile, step in (('dense_sums', 8, 16), ('dense_sums', 16, 16), ('dense_sums', 32, 16), ('dense_sums', 64, 8), ('narrow_sums', 8, 6), ('narrow_sums', 16, 6), ('narrow_sums', 32, 6), ('narrow_sums', 64, 6)):
    def sums(rng, name=name, tile=tile, step=step, rows=None, columns=32, blocks=24, **how):
        rows = rows or tile; b, cpp, port, grid, wide, links = product(rng, tile, 2, step, 0, False, rows, columns, blocks, **how); none = Slice('a', 0)
        ring = [Slice('control', 1), Slice('state', 1), Slice('slab', 3 * rows * columns), Slice('waves', 1, 80)] if links else [none] * 4
        return b, cpp, Call(f'{name}{tile}', grid, cpp.block, [*port, Slice('out'), *ring, rows, columns, blocks, wide, 3, FLAGS]), (), links
    test(f'{name}{tile}', cases=[dict(), dict(rows=max(tile * 3 // 4 - 1, 1), blocks=37, wide=48, first=3, skip=9), dict(rows=tile + 5 if tile == 64 else 1, blocks=24)])(sums)
    if name == 'dense_sums': test(f'{name}{tile}_to_ring', cases=WAYS, handover=BY_COUNTER)(sums)


for tile in (8, 16, 32):
    @test(f'turned{tile}', cases=[dict(), dict(rows=tile * 3 // 4 - 1, blocks=13, first=5), dict(rows=tile + 5 if tile == 32 else 2, columns=1024)])
    def _(rng, tile=tile, rows=None, columns=512, blocks=16, **how):
        rows = rows or tile; b, cpp, port, grid, wide, _ = product(rng, tile, 4, 8, 1, True, rows, columns, blocks, **how)
        return b, cpp, Call(f'turned{tile}', grid, cpp.block, [*port, Slice('positions'), Slice('frequencies'), Slice('out', rows * columns // 2), rows, columns, blocks, wide])

    @test(f'grouped{tile}', cases=[dict(), dict(rows=tile * 3 // 4 - 1, blocks=13, first=32, groups=3), dict(rows=tile + 5, blocks=32), dict(rows=2, blocks=32)])
    def _(rng, tile=tile, rows=None, columns=64, blocks=16, groups=2, **how):
        rows = rows or tile; b, cpp, port, grid, wide, _ = product(rng, tile, 4, 16 if tile < 32 else 8, 3, True, rows, columns, blocks, groups=groups, **how); b['a'][0, :blocks * 32] = 0
        return b, cpp, Call(f'grouped{tile}', (grid[0] * grid[2], grid[1]), cpp.block, [*port, Slice('codes', rows * columns * groups // 4), Slice('code_scales'), rows, columns, blocks, wide, groups])

    def two(rng, tile=tile, rows=None, blocks=32, q=16, kv=8, rank=1, way=None, more=0):
        rows = rows or tile; warps, step = max(tile // 16, 1), 16 if tile < 32 else 8; a, a_scales = codes(rng, rows, blocks); wq, wq_scales = fp4(rng, (rank + 1) * q, blocks); wkv, wkv_scales = fp4(rng, (rank + 1) * kv, blocks)
        b = dict(a=a, a_scales=a_scales, q=wq, q_scales=wq_scales, kv=wkv, kv_scales=wkv_scales, out=junk(rng, rows * (q + kv), np.uint16)); it = Wire(rng, way, rows * (q + kv) * 2, np.uint16, 84) if way else None; none = Slice('a', 0); grid = ((q + kv) // 8 + more, -(-rows // tile))
        of = lambda name, n: [Slice(name, n * blocks, rank * n * blocks * 16), Slice(name + '_scales', n * blocks, rank * n * blocks)]
        return b | (it.b if it else {}), Call(f'rt_fused_qkv_shard_mxfp4_p20a_kernel<{warps}, 4, {step}, 2, {tile}>', grid, 128, ['a', 'a_scales', 'q', 'q_scales', 'kv', 'kv_scales', 'out', rows, q, kv, blocks * 32, rank * q, rank * kv, Struct('QQQIIQQ', 'control', 'state', 'waves', FLAGS, 0, 0, None) if it else bytes(48)]), \
            Call(f'shared_rows{tile}', grid, 128, [Slice('a'), Slice('a_scales'), *of('q', q), *of('kv', kv), Slice('out', rows * (q + kv) // 2), *(it.port if it else [none] * 4), rows, q, kv, blocks, FLAGS]), (), it.links if it else {}
    test(f'shared_rows{tile}', cases=[dict(), dict(rows=tile * 3 // 4 - 1, blocks=37, q=24, kv=16, rank=2), dict(rows=tile + 5 if tile == 32 else 2, blocks=160)])(two)
    test(f'shared_rows{tile}_to_ring', cases=WAYS, handover=BY_COUNTER)(two)

    @test(f'gated{tile}', handover=BY_COUNTER, cases=[dict(), dict(rows=tile * 3 // 4 - 1, columns=32), dict(rows=tile + 5 if tile == 32 else 2, blocks=160)])
    def _(rng, tile=tile, rows=None, columns=64, blocks=32):
        rows = rows or tile; a, a_scales = codes(rng, rows, blocks); a[0, :] = 0; gate, gate_scales = fp4(rng, columns, blocks, 112, 118); up, up_scales = fp4(rng, columns, blocks, 112, 118); grid = (columns // 4, -(-rows // tile))
        b = dict(a=a, a_scales=a_scales, gate=gate, gate_scales=gate_scales, up=up, up_scales=up_scales, sums=junk(rng, (2, rows, columns), np.float32), arrived=np.zeros(grid[1] * columns // 32, np.uint32), codes=junk(rng, (rows, columns), np.uint8), code_scales=junk(rng, (rows, columns // 32), np.uint8))
        return b, Call(f'dspark_shared_w1w3_swiglu_quant_mxfp4_p20a_kernel<{max(tile // 16, 1)}, 16, {tile}>', grid, 128, [*b, rows, columns, blocks * 32]), Call(f'gated{tile}', grid, 128, [*[Slice(k) for k in list(b)[:8]], Slice('codes', rows * columns), Slice('code_scales', rows * columns // 32), rows, columns, blocks])


if __name__ == '__main__': main('draft_head')
