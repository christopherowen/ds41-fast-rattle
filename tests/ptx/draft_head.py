"""The heads of the drafter, kernels/draft_head."""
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


@test('best_of_ranks', cases=[dict(drafts=5), dict(drafts=1), dict(drafts=1, mailed=False), dict(drafts=3, rank=7)])
def _(rng, drafts, rank=2, mailed=True, first=3):
    b = dict(gathered=choices(rng, 4 * drafts), out=junk(rng, (12, 4), np.uint32), previous=junk(rng, drafts, np.int32), mail=junk(rng, 16 + 3 * 512, np.uint32))
    return b, Call('dspark_reduce4_argmax_pack_kernel<0>', drafts, 1, ['gathered', 'out', 'previous', drafts, rank, first, 'mail' if mailed and drafts == 1 else None]), \
        Call('best_of_ranks', drafts, 1, [Slice('gathered', 4 * drafts), Slice('out', 12), Slice('previous'), At('mail', 64), 1536 if mailed else 0, At('mail', 16), int(mailed), drafts, rank, first])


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
        Call('mix_suffix', drafts, 1, [Slice('gathered', 4 * drafts), *(Slice(k, 0 if k in absent else {'tables': drafts, 'out': drafts + 5, 'mixed': drafts + 5}.get(k)) for k in names), At('mail', 64), 1536 if mailed else 0, At('mail', 16), int(mailed), noise, drafts, depth, ranks, rank, first])


if __name__ == '__main__': main('draft_head')
