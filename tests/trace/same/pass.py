# `mover/src/pass.rs`. For passes of more than 192 rows, one block has what are buffers of their own in ds41-fast.

ROWS = (16384 + 3 + 15) // 16 * 16
GROUPS = (ROWS // 16 * 34 + 3) // 4 + 15 & ~15

for cpp, host, at in [('slot_ids', 'slot_ids', 0), ('positions', 'positions', ROWS),
                      ('token_ids', 'token_ids', 2 * ROWS), ('tap_slot_dst', 'tap_dst', 3 * ROWS),
                      ('batch_win_prev', '', 11 * ROWS + 16 + GROUPS)]:
    same.name('d_' + cpp, 'd_pass', 4 * at)
    if host: same.name('h_fwd_' + host, 'h_pass', 4 * at)
same.host(r'(?<=<- )h_pass\+756544', "ds41-fast copies the windows of these rows from a vector")

same.only('cpp', r'^(allocate|fill) .*\b(d_(slot_ids|positions|token_ids|tap_slot_dst|batch_win_prev|'
          r'comp_(pair|save)_even|sample_(seeds|pos|temps|top_ps)|fork_meta)|h_fwd_(slot_ids|positions|token_ids|'
          r'tap_dst|win_prev|pair_even|save_even|seeds|spos|temps)) ',
          "one block has all of these, and samples on their way are for 64 slots")
same.only('rust', r'^(allocate|fill) .*\b(d_pass|h_pass|h_fwd_(seeds|spos|temps)) ', "the same")

PARTS = 'dec_meta_slab|slot_ids|positions|token_ids|tap_slot_dst|batch_win_prev|sample_(seeds|pos|temps)'
same.covers('prefill_(12|100|600|1000|1500|3x300)', rf'^copy-async h2d d_({PARTS})\b|^finish stream$')
same.covers('decode_[14]', rf'^copy-async h2d d_({PARTS})\b|^finish stream$|^[|>] ring \w+_mix |'
            r'^(capture|captured|ready|run) graph')
# Whoever ports the decode passes takes this out.
for side in 'cpp', 'rust':
    same.only(side, r'^captured graph', "the graphs of the decode passes only have their mixed sums yet")
same.covers('verify_[14]|fork.*', rf'^copy-async h2d d_({PARTS})\b|^(record|finish) ev_fwd_out')
for name, part in [('seeds', 6 * ROWS + 16), ('pos', 8 * ROWS + 16), ('temps', 10 * ROWS + 16)]:
    same.name('d_sample_' + name, 'd_pass', 4 * part)
