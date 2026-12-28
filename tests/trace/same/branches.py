# `mover/src/branches.rs`, and the page tables of all passes.

SLOTS = 64
RING, SAVED, CARRY = 40 * 128 * 512, 40 * 16 * 512, 3 * 512
TABLES = SLOTS * 4 * 16384
PAIRS = [8 * CARRY * SLOTS, 8 * CARRY * SLOTS, 24 * SLOTS]
FIRSTS = [CARRY * SLOTS, CARRY * SLOTS, 3 * SLOTS]

def each(buffers, lengths):
    return [word for pair in zip(buffers, lengths) for word in pair]

@same.launch('rt_kv_win_ring_snapshot_kernel')
def snapshot_win_ring(l):
    # A block is a row of a layer, and not half of one.
    ring, saved, slot, base, rows, layers = l.arguments
    assert (l.grid, layers) == ('2x40' if rows == '1' else f'2x40x{rows}', '40')
    l.grid = str(40 * int(rows))
    return 'snapshot_win_ring', [ring, SLOTS * RING, saved, SLOTS * SAVED, slot, base, rows]

@same.launch('rt_kv_win_ring_restore_kernel')
def restore_win_ring(l):
    saved, ring, slot, base, length, rows, layers = l.arguments
    assert (l.grid, layers) == ('2x40' if rows == '1' else f'2x40x{rows}', '40')
    l.grid = str(40 * int(rows))
    return 'restore_win_ring', [saved, SLOTS * SAVED, ring, SLOTS * RING, slot, base, length, rows]

@same.launch('rt_kv_spec_snapshot_batch_kernel')
def snapshot_slots(l):
    # Here a slot is a row of blocks, and lists on the GPU say which slots take part. There a structure does, with the
    # slot, the first row and the number of rows of each. The first rows of all slots go to the GPU, and then the
    # numbers.
    (ring, saved, key, score, at, saved_key, saved_score, saved_at, base, pairs_at, taking, layers) = l.arguments
    numbers = [int(word, 0) for word in taking.strip('{}').split()]
    slots, taking = numbers[0], numbers[1:]
    assert l.grid == f'41x{slots}'
    count = max(taking[:3 * slots:3]) + 1
    l.grid = f'41x{count}'
    # No slot is that far for one that takes no part.
    starts, rows = [2**32 - 1] * count, [2**32 - 1] * count
    for slot, start, many in zip(*(taking[i:3 * slots:3] for i in range(3))): starts[slot], rows[slot] = start, many
    assert layers == '40' and taking[3 * slots:] == [-1, 0, 0] * (64 - slots), (count, numbers)
    n = l.slots = count
    l.built_in('a block does half a row there', {'block': 256})
    l.block = '1024'
    l.before = [f'copy-async h2d d_snap_starts <- h_snap_starts {8 * n} = {same.digest(starts + rows)} on {l.stream}']
    return 'snapshot_slots', [
        'd_snap_starts', n, f'd_snap_starts+{4 * n}', n, ring, RING // 8 * n, key, CARRY // 4 * n,
        score, CARRY // 4 * n, at, 3 * n, saved, SAVED // 8 * n, saved_key, CARRY // 4 * n, saved_score,
        CARRY // 4 * n, saved_at, 3 * n, base, n, pairs_at, 24 * n, n]

@same.launch('rt_kv_restore_carry_kernel')
def restore_carry(l):
    saved, pairs, firsts, (slot, length) = l[0:3], l[3:6], l[6:9], l[9:11]
    return 'restore_carry', [*each(saved, FIRSTS), *each(pairs, PAIRS), *each(firsts, FIRSTS), SLOTS, slot, length]

@same.launch('rt_fork_commit_carry_from_spec_even_kernel')
def commit_carry(l):
    pairs, firsts, (branch, slot, wanted) = l[0:3], l[3:6], l[6:9]
    return 'commit_carry', [*each(pairs, PAIRS), *each(firsts, FIRSTS), SLOTS, branch, slot, wanted]

@same.launch('rt_fork_commit_win_ring_kernel')
def commit_win_ring(l):
    ring, branch, slot, position, layers, count = l.arguments
    assert layers == '40'
    return 'commit_win_ring', [ring, SLOTS * RING, branch, slot, position, count]

@same.launch('rt_fork_copy_single_comp_entry_kernel')
def copy_entry(l):
    # The two pools with whole numbers aren't there: `KV_PACKED_ONLY`.
    tables, wide, entries, index, keys, branch, slot, entry, source, most = l.arguments
    assert (wide, index, most) == ('0', '0', '16384')
    page, source = divmod(int(entry), 64), int(source)
    at = [(int(s) * 4 + source) * 16384 + page[0] for s in (branch, slot)]
    return 'copy_entry', [tables, TABLES, *same.nothing, entries, 819456 * 4608, *same.nothing, keys, 819456 * 1088,
                          *at, page[1]]

same.host(r'(?<=<- )h_slot_(snap_base(\+\d+)?|swa_src(_forks)?)\b', "what the original has on its stack, or in one "
          "list of slots, is in a pinned list here that no copy still reads when it is written")
same.name('h_slot_swa_src', 'host')
same.only('rust', '^(allocate|fill) .*(h_slot_snap_base|h_slot_swa_src(_forks)?|[dh]_snap_starts) ', "the same")
same.only('cpp', '^allocate pinned h_slot_swa_src ', "the same")
same.only('cpp', r'^copy-async h2d d_slot_swa_src(\+\d+)? <- h_slot_swa_src(\+\d+)? 4 ',
          "a slot that starts over reads its own window already")
same.only('cpp', r'^fill-async d_page_tables(\+\d+)? 255 ', "nobody reads a table past the end of its slot")
same.anywhere('^copy-async d2d d_(comp_kv_fp4_pool|idx_k_packed_pool)', "the pages that a branch writes are copied by "
              "the pass that needs them")
same.anywhere(r'^launch snapshot_win_ring |^copy-async d2d d_snap_carry|^copy-async h2d d_slot_snap_base\+36 |'
              r'^fill-async d_spec_even_pos\+864 ', "a slot has its branches before the pass that keeps what its "
              "drafts write over, and neither writes what the other reads", 'fork.*')

# A slot that runs a part again, from 3,840 to 4,096: slot 8, whose first entries are those of slot 9, and slot 53 with
# those of slot 52.
for which in range(8):
    slot, phase, source = (8, 'resume', which) if which < 4 else (53, 'resume_written', which - 4)
    start, tokens = 4 * (slot * 4 + source) * 16384, 1 if source == 3 else 2
    first, end = 3840 // tokens // 64, 4096 // tokens // 64
    hidden, bytes = start + 4 * first, 4 * (end - first)
    why = "a list on the GPU has the pages that another slot reads, and as many -1"
    same.only('cpp', rf'^copy-async d2d d_page_tables\+{hidden} <- device\d+(\+\d+)? {bytes} ', why, phase)
    same.only('rust', rf'^fill-async d_page_tables\+{hidden} 255 {bytes} ', why, phase)
same.only('cpp', r'^(allocate device device\d+|copy h2d device\d+ <- host) 128\b', "a list on the GPU has the pages "
          "that another slot reads, and as many -1", 'resume(_written)?')
# Only slots that had rows before wait. The prompts of all these phases are in the slots of others.
AGAIN = (r'resume(_written)?|prefill_(\d{1,3}|2x\d+|301_and_50|36100|24x64|.*_written)|'
         r'(again|logits)_after_.*')
for phases, until in ((AGAIN, '^launch '), ('fork_(whole|second|nothing)', '^copy-async d2d d_carry_ckv'),
                      ('image_(13001|16383|cut)', '^allocate device d_vis_embeds_1 '),
                      ('verify_most', '^launch commit_staged ')):
    same.only('cpp', '^finish stream$', "a slot that starts over, gets pages or frees some waits for copies to the "
              "tables", phases, until)
