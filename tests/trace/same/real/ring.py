# `mover/src/cluster.rs`, and what `ClusterMesh` asks of CUDA for the same calls. For traces with the real ring on both
# sides: `real.sh`.
#
# Which arguments belong together is as in `tests/ptx/ring.py`.

import re

# ds41-fast doesn't say how much memory it means, but only where it starts. Here it is all that the ring sends from and
# receives to: four quarters for each of the operations that may be on their way.
same.ring_bytes = 235962368
CONTROL, STATE, SLAB = ['ring_control', 1], ['ring_state', 1], ['ring_control', same.ring_bytes]

same.only('cpp', r'^ring (vote|gather_host|check|probe|best|stop)', "the hosts of the other ranks are not there")

same.only('rust', r'^(allocate device|fill) d_wormhole_wave_sync ', "`Told` is there for the Engram, and has this for "
          "its own ring too", until='^map ring_control ')

# Buffers without a name have their number there. `ClusterMesh` makes its own three before the runtime makes any.
for name in sorted((name for name in same.renamed if re.fullmatch(r'device\d+', name)), reverse=True):
    same.renamed[f'device{int(name[6:]) + 3}'] = same.renamed.pop(name)

same.line(r'^(allocate device d_l2_post_cursor|fill d_l2_post_cursor 0) 64\b', r'\1 2560', "each wait notes in a "
          "place of its own where its hints stopped, since the stream that goes on may still read the last one")

def given(at):
    return at not in ('null', '0', '0x0')

def some(launch, at, length):
    """A slice that may be missing."""
    assert given(launch[at]) == bool(launch.number(length)) or not same.checks, launch.arguments
    return [launch[at], launch[length]] if given(launch[at]) and launch.number(length) else list(same.nothing)

# Where a kernel of ds41-fast has the ring's control and state, and how many operations before the newest one it is
# about. A kernel here is about the newest, but for a few, whose rules pass that number on.
PLACES = {
    'ds41_ring4_paired_partial_kernel': (None, 3, None),
    'ds41_ring4_paired_reduce_kernel': (None, 10, None),
    'ds41_ring4_paired_step_kernel': (0, 5, None),
    'ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel': (0, 1, 2),
    'ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel': (0, 1, 2),
    'ds41_ring_reduce4_f32_vec_kernel': (0, 5, 4),
    'ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel': (None, 8, None),
    'ds41_ring_reduce_rs_f32_to_bf16_direct_kernel': (0, 10, None),
    'ds41_ring_reduce_rs_f32_to_bf16_kernel': (0, 7, None),
    'ds41_ring_reserve_tx_slot_kernel': (0, 1, None),
    'ds41_ring_signal_ready_decoupled_kernel': (0, 5, None),
    'ds41_ring_signal_ready_kernel': (0, 5, None),
    'ds41_ring_stage_and_signal_bf16_kernel': (0, 5, None),
    'ds41_ring_stage_and_signal_bytes_1cta_kernel': (0, 4, None),
    'ds41_ring_stage_and_signal_f32_kernel': (0, 5, None),
    'ds41_ring_stage_prefill_rs_f32_kernel': (0, 5, None),
    'ds41_ring_stage_tx_alltoall_bytes_kernel': (0, 6, None),
    'ds41_ring_stage_tx_bf16_kernel': (0, 3, None),
    'ds41_ring_stage_tx_bytes_kernel': (0, 3, None),
    'ds41_ring_stage_tx_bytes_wide_kernel': (None, 2, None),
    'ds41_ring_stage_tx_f32_kernel': (0, 3, None),
    'ds41_ring_unpack_allgather_bf16_vec_kernel': (0, 7, 6),
    'ds41_ring_unpack_allgather_bytes_kernel': (0, 7, None),
    'ds41_ring_unpack_allgather_bytes_wide_kernel': (None, 7, None),
    'ds41_ring_unpack_alltoall_bytes_kernel': (0, 7, None),
    'ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel': (0, 1, 2),
    'ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel': (0, 1, 2),
    'ds41_ring_unpack_bf16ag_vec_kernel': (0, 5, 4),
    'ds41_ring_wait_and_reduce4_f32_1cta_kernel': (0, 6, 5),
    'ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel': (0, 8, 7),
    'ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel': (0, 8, 7),
    'ds41_ring_wait_bf16ag_1thread_kernel': (0, 4, None),
    'ds41_ring_wait_one_peer_kernel': (0, 5, None),
    'ds41_ring_wait_peer_flags_1thread_kernel': (0, 4, None),
    'ds41_ring_wait_ready_1thread_kernel': (0, 4, None),
    'ds41_ring_wait_ready_band_kernel': (0, 4, None),
    'ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel': (0, 1, 2),
    'ds41_ring_wait_send_credit_1thread_kernel': (0, 1, None),
    'ds41_ring_wormhole_2wave_unpack_kernel': (0, 1, 4),
    'ds41_ring_wormhole_2wave_wait_1warp_kernel': (0, 1, None),
    'ds41_ring_wormhole_begin_op_kernel': (0, 1, None),
    'ds41_ring_wormhole_unpack_reduce_kernel': (0, 1, 4),
    'ds41_ring_wormhole_wait_waves_1warp_kernel': (0, 1, None),
    'dspark_ring_fused_mhc_epilogue_256t_kernel': (0, 1, 2),
}

def of_ring(theirs):
    """`same.launch` for a kernel in `PLACES`."""
    control, state, lag = PLACES[theirs]
    def keep(function):
        @same.launch(theirs)
        def rule(l):
            if control is not None: l.built_in('there is one ring', {control: 'ring_control'})
            l.built_in('there is one ring', {state: 'ring_state'})
            if lag is not None: l.built_in('it is about the newest operation', {lag: 0})
            return function(l)
        return rule
    return keep

def simple(theirs, name, arguments, **built_in):
    """A kernel with one form here. What it has built in is REASON=PLACES, with `_` for each space."""
    @of_ring(theirs)
    def rule(launch):
        for reason, places in built_in.items(): launch.built_in(reason.replace('_', ' '), places)
        return name, arguments(launch)

def flag(launch, at):
    """A number that says yes or no."""
    assert launch[at] in ('0', '1', 'false', 'true'), launch.arguments
    return int(launch[at] in ('1', 'true'))

def wide(launch, at, length):
    """All four parts of a gather, `length` apart."""
    return [launch[at], 4 * launch.number(length)]

simple('ds41_ring_wait_send_credit_1thread_kernel', 'wait_for_credit', lambda l: [*CONTROL, *STATE, l[2]])
simple('ds41_ring_reserve_tx_slot_kernel', 'reserve', lambda l: [
    *CONTROL, *STATE, *SLAB, l[6], l[3], l[2], l[3], l[4], l[5], l[8], l[9], l[7]])
simple('ds41_ring_signal_ready_kernel', 'signal', lambda l: [
    *CONTROL, *STATE, l[1], l[2], l[3], l[4], l[6]])
simple('ds41_ring_stage_tx_f32_kernel', 'stage_floats', lambda l: [l[1], l[2], *SLAB, *STATE])
simple('ds41_ring_stage_tx_bf16_kernel', 'stage_bf16', lambda l: [l[1], l[2], *SLAB, *STATE])
simple('ds41_ring_stage_tx_bytes_kernel', 'stage_bytes', lambda l: [l[1], l[2], *SLAB, *STATE])
simple('ds41_ring_stage_tx_bytes_wide_kernel', 'stage_bytes_wide', lambda l: [
    l[0], same.over(l.number(1), 16), *SLAB, *STATE])
simple('ds41_ring_wait_ready_1thread_kernel', 'wait_for_floats', lambda l: [*CONTROL, *STATE, l[1], l[3], l[2]])
simple('ds41_ring_wait_one_peer_kernel', 'wait_for_peer', lambda l: [*CONTROL, *STATE, l[1], l[2], l[4], l[3]])
simple('ds41_ring_reduce4_f32_vec_kernel', 'add_floats_of_ranks', lambda l: [*STATE, *SLAB, l[1], l[3]],
       it_adds_floats={2: 0}, and_takes_the_own_ones_from_what_was_sent={6: 0})
simple('ds41_ring_unpack_bf16ag_vec_kernel', 'widen_quarters', lambda l: [*STATE, *SLAB, l[1], l[3]],
       it_makes_floats={2: 0})
simple('ds41_ring_unpack_allgather_bf16_vec_kernel', 'gather_bf16', lambda l: [
    *STATE, *SLAB, *wide(l, 1, 3), l[2], l[3]], it_takes_all_as_one_row={4: 1, 5: 0})
simple('ds41_ring_unpack_allgather_bytes_kernel', 'gather_bytes', lambda l: [
    *STATE, *SLAB, *wide(l, 1, 3), l[2], l[3], l[4], l[5], flag(l, 6)])
simple('ds41_ring_unpack_allgather_bytes_wide_kernel', 'gather_bytes_wide', lambda l: [
    *STATE, *SLAB, l[0], 4 * same.over(l.number(2), 16), *(same.over(l.number(i), 16) for i in (1, 2, 3)),
    l[4], l[5], l[6]])
simple('ds41_ring_stage_tx_alltoall_bytes_kernel', 'stage_swap', lambda l: [
    *wide(l, 1, 3), *SLAB, *STATE, l[2], l[3], l[4], flag(l, 5)])

simple('ds41_ring_signal_ready_decoupled_kernel', 'signal_band', lambda l: [
    *CONTROL, *STATE, l[1], l[2], l[3], l[4], l[6], l[7]])
simple('ds41_ring_wait_ready_band_kernel', 'wait_for_band', lambda l: [*CONTROL, *STATE, l[1], l[2], l[3]])

def behind(pointer, bytes):
    name, _, start = pointer.partition('+')
    return f'{name}+{int(start or 0) + bytes}'

def rows_of_band(l, first):
    """This rank's numbers, and the rows that get the sums, which are as many as it has numbers for."""
    out, second = l[first + 1], l[first + 2]
    numbers, stride, width, split = (l.number(first + i) for i in (3, 4, 5, 7))
    # ds41-fast also says where the rows from `split` on go. If that is right behind the ones before them, the kernel
    # puts them there by itself. Any other place would be a difference.
    assert not given(second) or second == behind(out, split * stride * 2), l.arguments
    assert numbers % width == 0, l.arguments
    return [*STATE, *SLAB, l[first], numbers, out, numbers // width * stride, *same.nothing,
            *(l[first + i] for i in (4, 5, 6, 7))]

# These two have a quarter of the floats for each rank, and make one of bf16.
simple('ds41_ring_stage_prefill_rs_f32_kernel', 'stage_quarters', lambda l: [
    *wide(l, 1, 2), *SLAB, *STATE, l[2], l[3], l[4]])
simple('ds41_ring_reduce_rs_f32_to_bf16_kernel', 'add_quarters', lambda l: [
    *STATE, *SLAB, *wide(l, 1, 3), l[2], l[3], l[3], l[4], l[5], l[6]])
simple('ds41_ring_reduce_rs_f32_to_bf16_direct_kernel', 'add_quarter_to_rows', lambda l: [*rows_of_band(l, 1), l[9]])
simple('ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel', 'add_quarter_to_rows_of_band', lambda l: [
    *rows_of_band(l, 0), l[9]])

# In a ring of cables bands go in pairs. There the last operation has number -1 as its band, and here 8.
def band_or_last(l, at): return 8 if l[at] == '-1' else l[at]

simple('ds41_ring4_paired_step_kernel', 'wait_for_partner', lambda l: [
    *CONTROL, *STATE, l[1], l[2], band_or_last(l, 3), l[4]])
simple('ds41_ring4_paired_partial_kernel', 'add_partner', lambda l: [*STATE, *SLAB, l[0], l[1], band_or_last(l, 2)])

@of_ring('ds41_ring4_paired_reduce_kernel')
def _(l):
    if l.number(5): return 'add_pairs_to_rows', [*rows_of_band(l, 0), l[8], band_or_last(l, 9)]
    # Without columns the sums are in a row, and there is no second place for them.
    assert not given(l[2]), l.arguments
    return 'add_pairs_to_rows', [*STATE, *SLAB, l[0], l[3], l[1], l[3], *same.nothing, *l[4:9], band_or_last(l, 9)]

@of_ring('ds41_ring_unpack_alltoall_bytes_kernel')
def _(l):
    # Where ds41-fast says where its own quarter is, here are all four of them.
    own = [l[8], 4 * l.number(9)] if given(l[8]) else list(same.nothing)
    return 'take_swap', [*STATE, *SLAB, *own, *wide(l, 1, 3), l[2], l[3], l[4], l[5],
                         flag(l, 6), l[9]]

@of_ring('ds41_ring_stage_and_signal_f32_kernel')
def _(l):
    return f'send_floats_{l.block.split("x")[0]}', [*CONTROL, *STATE, *SLAB, l[1], l[3], l[2], l[4]]

@of_ring('ds41_ring_stage_and_signal_bf16_kernel')
def _(l):
    return f'send_bf16_{l.block.split("x")[0]}', [*CONTROL, *STATE, *SLAB, l[1], l[3], l[2], l[4]]

OF_BYTES = 8  # `GpuDirectRingOp::ALLGATHER_BYTES_1HOP`, which the kernel knows by itself there.

@of_ring('ds41_ring_stage_and_signal_bytes_1cta_kernel')
def _(l):
    return f'send_bytes_{l.block.split("x")[0]}', [*CONTROL, *STATE, *SLAB, l[1], l[2], OF_BYTES, l[3]]

def waits(theirs, name):
    @of_ring(theirs)
    def rule(l):
        # The third part comes in a struct: where it starts, its rows, how far apart they are, and what is read of each.
        heads = re.findall(r'[\w.\[\]+-]+', l[9]) if len(l.arguments) > 9 else []
        if heads: l.not_read('the structure ends with four bytes that mean nothing', f'9.{len(heads) - 1}')
        if l.block.startswith('32'):
            l.built_in('a wait of so few threads fetches nothing',
                       {place: 0 for place in (5, 6, 7, 8, *(f'9.{i}' for i in range(len(heads) - 1)))})
            return name, [*CONTROL, *STATE, l[1], l[3], l[2]]
        if heads and not given(heads[0]):
            l.built_in('there is no third part', {f'9.{i}': 0 for i in range(len(heads) - 1)})
        third = [*same.nothing, 0, 0, 0]
        if heads and given(heads[0]): third = [heads[0], int(heads[1]) * int(heads[2]), *heads[1:4]]
        return name + '_and_fetch', [*CONTROL, *STATE, *some(l, 5, 6), *some(l, 7, 8), *third[:2], l[1], l[3],
                                     *third[2:], l[2]]

waits('ds41_ring_wait_peer_flags_1thread_kernel', 'wait_for_peers')
waits('ds41_ring_wait_bf16ag_1thread_kernel', 'wait_for_quarters')

@of_ring('ds41_ring_wormhole_begin_op_kernel')
def _(l):
    same.rows_of_waves = l.number(3)
    return 'begin_waves' + '_early' * (l.template == ['true']), [*CONTROL, *STATE, l[2], l[3], l[4], l[5]]

def waves(theirs, name):
    @of_ring(theirs)
    def rule(l):
        # A kernel that lets the next one start early says so in its name here, and whether it starts early itself.
        ours = name + ('_early' if 'overlaps' in l.marks else '_then_early') * (l.template[:1] == ['true'])
        if l.block.startswith('32'):
            l.built_in('a wait of so few threads fetches nothing', {i: 0 for i in range(4, len(l.arguments))})
            return ours, [*CONTROL, *STATE, l[2], l[3]]
        cursor = [f'{l[8]}+~', 1] if len(l.arguments) > 8 and given(l[8]) else list(same.nothing)
        return ours + '_and_fetch', [*CONTROL, *STATE, *some(l, 4, 5), *some(l, 6, 7), *cursor, l[2], l[3]]

@same.launch('l2pf_post_kernel')
def _(l):
    first, second, *bytes = l[0].strip('{}').split()
    first_bytes, second_bytes = (int(low) | int(high) << 32 for low, high in (bytes[:2], bytes[2:]))
    return 'go_on_fetching', [first, first_bytes, second, second_bytes, f'{l[1]}+~', 1, l[2], l[3]]

def taken(theirs, name):
    """Only the launch that begins such a sum says for how many rows it is: a kernel of the ring for four waves, and the
    experts' second step for two. The kernel puts them together, four floats at a time."""
    @of_ring(theirs)
    def rule(l):
        l.built_in('it makes floats', {2: 0})
        early, adds = l.template[0] == 'true', l.template[1:] == ['true']
        return name + '_and_add' * adds + '_early' * early, [
            *STATE, *SLAB, l[3], same.rows_of_waves * ROW // 4]

taken('ds41_ring_wormhole_2wave_unpack_kernel', 'take_two_waves')
taken('ds41_ring_wormhole_unpack_reduce_kernel', 'take_four_waves')

waves('ds41_ring_wormhole_wait_waves_1warp_kernel', 'wait_for_four_waves')
waves('ds41_ring_wormhole_2wave_wait_1warp_kernel', 'wait_for_two_waves')

@of_ring('ds41_ring_wait_and_reduce4_f32_1cta_kernel')
def _(l):
    l.built_in('it adds floats, and takes the own ones from what was sent', {2: 0, 7: 0})
    return 'wait_and_add_floats', [*CONTROL, *STATE, *SLAB, l[1], l[3], *some(l, 8, 9), *some(l, 10, 11), l[4]]

@of_ring('ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel')
def _(l):
    l.built_in('it takes all as one row', {4: 1, 5: 0})
    l.built_in('it fetches nothing', {i: 0 for i in range(9, len(l.arguments))})
    return f'wait_and_gather_bf16_{l.block.split("x")[0]}', [
        *CONTROL, *STATE, *SLAB, *wide(l, 1, 3), l[2], l[3], 0, l[6]]

@of_ring('ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel')
def _(l):
    l.built_in('it takes the whole part of a rank', {4: 0})
    l.built_in('it fetches nothing', {i: 0 for i in range(9, len(l.arguments))})
    return f'wait_and_gather_bytes_{l.block.split("x")[0]}', [
        *CONTROL, *STATE, *SLAB, *wide(l, 1, 3), l[2], l[3], l[5], l[6]]

# The sums that go on with the streams. The numbers of each row that a kernel takes and leaves.
ROW, EPSILON = 5120, '0x1e3ce508'
EACH = [2560, 4, 16, 4, None, 2560, 1, 640, 640, 160]
NORM = 640

def mixed(l, first, rows):
    """The ten buffers from this argument on."""
    all = []
    for i, each in enumerate(EACH):
        at = l[first + i]
        all += [at, NORM if each is None else each * rows] if given(at) else same.nothing
    return all

def ends(theirs, name, floats, some):
    @of_ring(theirs)
    def rule(l):
        first, blocks = 4 if floats else 3, int(l.template[1]) if some else 1
        last = first + 10 + some
        rows = l.number(last)
        assert (l.number(last + 1), l[last + 2]) == (ROW, EPSILON), l.arguments
        if floats: l.built_in('it takes the own ones from what was sent', {3: 0})
        waves = [each == 'true' for each in l.template[1 + some:]]
        if not some: l.built_in('no kernel that comes after one of these starts early', {'<0>': 'false'})
        if waves[2:]:
            l.built_in('no row is split between two cables: DS41_C1_RDMA_STRIPE is off', {f'<{3 + some}>': 'false'})
        assert waves[:2] != [True, True], l.template
        way = 1 if waves[0] else 2 if waves[1:2] == [True] else 0
        ours = name + f'_in_{blocks}' * some + '_early' * (some and l.template[0] == 'true')
        return ours, [*STATE, *SLAB, *mixed(l, first, rows), *([l[first + 10], 1] if some else []), way, EPSILON]

ends('ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel', 'end_floats', True, 0)
ends('ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel', 'end_floats', True, 1)
ends('ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel', 'end_quarters', False, 0)
ends('ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel', 'end_quarters', False, 1)

@of_ring('ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel')
def _(l):
    assert (l.number(14), l[15]) == (ROW, EPSILON), l.arguments
    l.built_in('it takes the own ones from what was sent', {3: 0})
    return 'end_after_wait', [*CONTROL, *STATE, *SLAB, *mixed(l, 4, 1), EPSILON, int(l.template[1] == 'true'), l[16]]

@of_ring('dspark_ring_fused_mhc_epilogue_256t_kernel')
def _(l):
    quarters, once, bytes, before = (each == 'true' for each in l.template[:4])
    l.built_in('there are four ranks', {'<4>': '4'})
    l.built_in('it takes the own ones from what was sent', {3: 0})
    # ds41-fast has a kernel for each choice of what to write. Here an empty slice says so.
    assert (bytes, bytes, before) == tuple(map(given, l.arguments[13:16])), l.arguments
    rows, drafts, length, width = (l.number(i) for i in range(16, 20))
    assert (width, l[20], l[9]) == (ROW, EPSILON, '1') and rows == drafts * length, l.arguments
    there = drafts + 1 if once else rows
    sizes = [2560 * rows, rows, 1280 * rows, 1280 * rows, 160 * rows, 640 * rows]
    made = [part for at, size in zip(l.arguments[10:16], sizes)
            for part in ([at, size] if given(at) else same.nothing)]
    return 'update_streams_from_' + ('quarters' if quarters else 'sums'), [
        *STATE, 'ring_control', same.ring_bytes // 16, l[4], 2560 * there, l[5], 4 * there, l[6], 16 * there,
        l[7], 4 * there, *same.nothing, l[8], 1280,
        *made, drafts, length if once else 0, EPSILON]

FOUR = 'there are four ranks'
same.every(FOUR, {'<0>': 4}, *(f'ds41_ring_{name}_kernel' for name in (
    'reduce4_f32_vec', 'reduce_rs_f32_to_bf16', 'reduce_rs_f32_to_bf16_direct', 'reduce_rs_f32_to_bf16_direct_band',
    'reserve_tx_slot', 'stage_prefill_rs_f32', 'unpack_allgather_bf16_vec', 'unpack_allgather_bytes',
    'unpack_allgather_bytes_wide', 'unpack_bf16ag_vec', 'wait_and_reduce4_f32_1cta',
    'wait_and_unpack_allgather_bf16_1cta', 'wait_and_unpack_allgather_bytes_1cta', 'wait_bf16ag_1thread',
    'wait_one_peer', 'wait_peer_flags_1thread', 'wait_ready_1thread', 'wait_ready_band')))
same.every(FOUR, {'<3>': 4}, 'ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel')
same.every(FOUR, {'<4>': 4}, 'ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel')
same.every(FOUR, {'<5>': 4}, 'ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel')
same.every('it reads ahead at once', {'<1>': 'false'}, 'ds41_ring_wait_bf16ag_1thread_kernel')
