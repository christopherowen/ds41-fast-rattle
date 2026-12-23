# `mover/src/slots.rs` and the rest of the phase `start`.

same.in_any_order('start', "nothing runs before all is there, and it is waited for")
same.only('cpp', r'^fill d_(page_tables|carry_pos|snap_carry_pos|slot_snap_base|spec_even_pos|slot_swa_src) 0 ',
          "it is written again at once, with -1 or with the slot's own number")
same.only('cpp', r'^allocate pinned h_slot_swa_src ', "the numbers of the slots come from the stack")
same.name('h_slot_swa_src', 'host')
same.host(r'checkpoint_(rows|carry_at|carry)(\+\d+)?', "a checkpoint is pinned, so that the copies don't go by way "
          "of the driver's own buffer")
same.only('rust', r'^allocate pinned checkpoint_', "its memory is used again when the checkpoint is forgotten")
same.only('cpp', r'^fill-async d_(comp_kv_fp4_pool 0 4718592|idx_k_packed_pool 0 1114112|win_ring 0 5242880) on ',
          "ds41-fast clears what its trials wrote when it started, and those aren't here yet")
# What a pass needs of its slots before it runs: `Slots::send`. Only the copies of page tables are here.
same.covers('prefill_(12|100|600|1000|1500|3x300)', '^copy-async h2d d_page_tables')
same.anywhere('^copy-async h2d d_page_tables', "the engine has chosen all pages before the pass starts, and ds41-fast "
              "takes them in the layer that writes them")
