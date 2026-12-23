# `mover/src/passes/pause.rs`: a long chunk of a prompt stops before layers 5 and 12, and goes on.

SLICED = 'prefill_sliced'

same.line(r'(record|wait) ev_slice_join_(comm|mhc) ', r'\1 ev_aux_idle ', "one event will do")
same.line(r'^ring check_joined ', 'ring check ', "what `check` looks at doesn't depend on who has waited")
same.only('cpp', r'^record ev_slice_(park|restore)_', "nobody asks how long the copies took", SLICED)
same.only('cpp', rf'^copy-async d2d (.*<- )?(d_slot_ids|d_token_ids|d_positions|d_tap_slot_dst)\b',
          "decode passes have a block of their own for that", SLICED)
same.only('cpp', r'^copy-async d2d (.*<- )?(d_comp_topk|d_cqsp64_topk_phys) ', "attention isn't there yet", SLICED)

def earlier(found):
    return f'{found[1]}d_h4_b+{int(found[2]) - 4 * 2560}{found[3]}'

COUNTS = '(?:d_cand_count|d_comp_topk_n)'
for here in rf'(.* )d_h4_b\+(\d+)( <- {COUNTS} .*)', rf'(.* {COUNTS} <- )d_h4_b\+(\d+)(.*)':
    same.line(f'^{here}$', earlier, "the four arrays before it aren't kept")

same.covers(SLICED, rf'^copy-async d2d (d_h4_b\+\d{{8,}} <-|.*<- d_h4_b\+\d{{8,}} )|^finish|^ring check')
same.covers(SLICED, r'^(record|wait) ev_(slice_join_comm|slice_join_mhc|aux_idle) ', until='^yield 12')
