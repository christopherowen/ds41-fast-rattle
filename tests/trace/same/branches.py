# `mover/src/branches.rs`, and the page tables of all passes.

SLOTS = 64
RING, SAVED, CARRY = 40 * 128 * 512, 40 * 9 * 512, 3 * 512
TABLES = SLOTS * 4 * 16384
PAIRS = [8 * CARRY * SLOTS, 8 * CARRY * SLOTS, 24 * SLOTS]
FIRSTS = [CARRY * SLOTS, CARRY * SLOTS, 3 * SLOTS]

def each(buffers, lengths):
    return [word for pair in zip(buffers, lengths) for word in pair]

@same.launch('rt_kv_win_ring_snapshot_kernel')
def snapshot_win_ring(l):
    # A block is a row of a layer, and not half of one.
    ring, saved, slot, base, rows, layers = l.arguments
    assert (l.grid, layers) == (f'2x40x{rows}', '40')
    l.grid = str(40 * int(rows))
    return 'snapshot_win_ring', [ring, SLOTS * RING, saved, SLOTS * SAVED, slot, base, rows]

@same.launch('rt_kv_win_ring_restore_kernel')
def restore_win_ring(l):
    saved, ring, slot, base, length, rows, layers = l.arguments
    assert (l.grid, layers) == (f'2x40x{rows}', '40')
    l.grid = str(40 * int(rows))
    return 'restore_win_ring', [saved, SLOTS * SAVED, ring, SLOTS * RING, slot, base, length, rows]

@same.launch('rt_kv_spec_snapshot_batch_kernel')
def snapshot_slots(l):
    # Here a slot is a row of blocks, and lists on the GPU say which slots take part. There a structure does.
    (ring, saved, key, score, at, saved_key, saved_score, saved_at, base, pairs_at, taking, layers) = l.arguments
    numbers = [int(word, 0) for word in taking.strip('{}').split()]
    count = int(l.grid.split('x')[1])
    assert layers == '40' and count in numbers, (count, numbers)
    n = l.slots = count
    l.block = '576'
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

STATE = r'd_(carry_(ckv|cscore|pos)|snap_carry_(ckv|cscore|pos)|slot_snap_base|spec_even_pos|slot_swa_src)\b'
same.covers('prefill_.*|resume|image', rf'^fill-async {STATE}')
same.covers('prefill_(2000|3000|5000|24x64)|decode_.*|verify_.*|fork.*|resume|image', '^(copy|copy-async) h2d d_page_tables')
same.covers('prefill_(2000|3000|5000|9000|13001|16384|40000)', '^finish stream$')
same.covers(r'decode_(\d+_(rows|slots)|greedy|logits|1_again|4_again)', '^(record|finish) ev_fwd_out|^finish stream$')
same.covers('verify_.*', '^(record|finish) ev_fwd_out')
same.covers('verify_.*|fork.*', rf'^(copy-async|fill-async) (h2d |d2d )?(d_slot_(taps|last_hidden)|{STATE})|'
            r'^launch rt_(fork_|kv_(win_ring_(snapshot|restore)|spec_snapshot|restore_carry))|'
            r'^copy-async d2d d_(comp_kv|idx_k)')
same.covers('resume', rf'^(copy|copy-async) (h2d|d2d) ({STATE}|d_page_tables)|^fill-async d_win_ring|^finish stream$')

same.host(r'(?<=<- )h_slot_(snap_base(\+\d+)?|swa_src(_forks)?)\b', "what the original has on its stack, or in one "
          "list of slots, is in a pinned list here that no copy still reads when it is written")
same.name('h_slot_swa_src', 'host')
same.only('rust', '^(allocate|fill) .*(h_slot_snap_base|h_slot_swa_src(_forks)?|[dh]_snap_starts) ', "the same")
same.only('cpp', '^allocate pinned h_slot_swa_src ', "the same")
same.only('rust', '^copy-async h2d d_snap_starts ', "which slots take part in a snapshot is an argument in ds41-fast")
same.only('cpp', r'^copy-async h2d d_slot_swa_src(\+\d+)? <- h_slot_swa_src(\+\d+)? 4 ',
          "a slot that starts over reads its own window already")
same.only('cpp', r'^fill-async d_page_tables(\+\d+)? 255 ', "nobody reads a table past the end of its slot")
same.anywhere('^copy-async d2d d_(comp_kv_fp4_pool|idx_k_packed_pool)', "the pages that a branch writes are copied by "
              "the pass that needs them")
same.anywhere(r'^launch snapshot_win_ring |^copy-async d2d d_snap_carry|^copy-async h2d d_slot_snap_base\+36 |'
              r'^fill-async d_spec_even_pos\+864 ', "a slot has its branches before the pass that keeps what its "
              "drafts write over, and neither writes what the other reads", 'fork.*')
for phase, row in ('fork', 6), ('fork_deep', 7), ('fork_whole', 8), ('fork_second', 7):
    for buffer, size in ('taps', 30720), ('last_hidden', 10240):
        same.only('rust', rf'^copy-async d2d d_slot_{buffer}\+{9 * size} <- d_batch_{buffer}\+{row * size} {size} ',
                  "the engine of ds41-fast does this itself after `finish_fork_slots`", phase)

# A slot that runs a part again: slot 8 from 3,840 to 4,096, whose first entries are those of slot 9.
for source in range(4):
    start, tokens = 4 * (8 * 4 + source) * 16384, 1 if source == 3 else 2
    first, end = 3840 // tokens // 64, 4096 // tokens // 64
    hidden, bytes = start + 4 * first, 4 * (end - first)
    why = "a list on the GPU has the pages that another slot reads, and as many -1"
    same.only('cpp', rf'^copy-async d2d d_page_tables\+{hidden} <- device\d+(\+\d+)? {bytes} ', why, 'resume')
    same.only('rust', rf'^fill-async d_page_tables\+{hidden} 255 {bytes} ', why, 'resume')
    same.only('rust', rf'^copy-async h2d d_page_tables\+{hidden} <- h_page_tables\+{hidden} {bytes} ', why, 'resume')
    why = "the first pass of a slot brings all of its pages"
    same.only('cpp', rf'^copy h2d d_page_tables\+{start} <- host {4 * end} ', why, 'resume')
    same.only('cpp', rf'^copy-async h2d d_page_tables\+{start + 4 * end} <- h_page_tables\+\d+ 4 ', why, 'resume')
    same.only('rust', rf'^copy-async h2d d_page_tables\+{start} <- h_page_tables\+\d+ {4 * end + 4} ', why, 'resume')
same.only('cpp', r'^(allocate device device\d+|copy h2d device\d+ <- host) 128\b', "a list on the GPU has the pages that "
          "another slot reads, and as many -1", 'resume')
same.only('cpp', '^finish stream$', "a slot that starts over or gets pages waits for copies to the tables",
          'resume|fork_(whole|second|nothing)')
same.only('rust', '^finish stream$', "a pass ends with it, and the rest of these isn't here",
          'resume|image|prefill_24x64')
same.only('cpp', r'^copy-async h2d d_page_tables\+1835008 <- h_page_tables\+1835008 40 ', "slot 7 starts over, gets the "
          "pages that it had there, and the GPU still has these in its table", 'image')
same.only('rust', '^copy-async h2d d_page_tables', "ds41-fast sends these in two halves",
          'prefill_(9000|13001|16384|40000|sliced)')
# The branches after the first ones: slots 40 and 41 start over, and get nearly the pages that they had.
branch = f'({"|".join(str(4 * (slot * 4 + source) * 16384) for slot in (40, 41) for source in range(4))})'
same.only('cpp', rf'^copy-async h2d d_page_tables\+{branch} <- h_page_tables\+\1 (284|568) ',
          "ds41-fast sends a branch all of its pages, and here those that the GPU has in its table don't come again",
          'fork_(deep|whole|second|nothing)')
same.only('rust', r'^copy-async h2d d_page_tables\+\d+ <- h_page_tables\+\d+ 4 ', "the same", 'fork_deep')
