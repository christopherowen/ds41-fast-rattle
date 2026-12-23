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


if __name__ == '__main__': main('draft_head')
