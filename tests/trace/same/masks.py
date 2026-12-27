# `mover/src/passes/masks.rs` and `Head::choose_among`: answers that are held to a schema.

V, ROW, MASK = 32320, 5120, 4040

@same.launch('rt_row_fault_kernel')
def find_faults(l):
    x, bad, m, width = l.arguments
    assert width == str(ROW)
    return 'find_faults', [x, ROW * int(m), bad, m]

@same.launch('rt_lm_head_local_argmax_kernel')
def choose_tokens(l):
    logits, *rows, best, tokens, m, width, token, hidden, masks, limited, words = l.arguments
    assert (l.template, width, words, int(token) % V) == (['true'], str(V), str(MASK), 0)
    rows = [part for name in rows for part in (name, m)]
    # Where it says which row was bad is a global of the original's module.
    return 'choose_tokens', [logits, V * int(m), hidden, ROW * int(m), *rows, limited, m, masks, MASK * int(m), best, m,
                             tokens, m, 'h_fault_sink+772', 1, width, token, words]

DECODED, SOME = r'masked_(\d+_rows|verify|greedy|some_of_6)', r'masked_(some_of_6|prefill_3x300)'
WITH_WINDOWS = r'masked_((6|17|40)_rows|verify|greedy|some_of_6)'
same.only('rust', r'^(allocate|fill) .*\b[dh]_grammar_(masks|row_active) ', "ds41-fast makes these when the first mask "
          "comes", 'start')
same.line(r'^allocate pinned h_row_fault 65552$', 'allocate pinned h_row_fault 768 flags 2',
          "a pass has 192 rows with a mask at most, and it is written by the GPU")
same.name('d_logits_local', 'd_cert_coarse', phases='masked_.*')
same.host(r'(?<=<- )h_grammar_\w+', "ds41-fast sends these from vectors")
same.only('cpp', '^finish stream$', "the masks stay here until the pass has ended", 'masked_.*', until='h_dec_meta_slab|h_fwd_slot_ids|^launch')
for side in 'cpp', 'rust':
    same.only(side, r'^copy-async h2d d_grammar_masks', "only rows that have a mask are sent, and `masked.py` checks them",
              SOME)

# The layers of a pass that gives tokens to slots which write.
LAYERS = "ds41-fast has other kernels for the layers of such a pass, with the same numbers. `masked.py` checks these"
same.only('cpp', '^(?!copy-async h2d d_(grammar|page_tables))', LAYERS, DECODED, until='^launch rt_capture_last_hidden_kernel')
same.only('rust', '^(?!copy-async h2d d_(grammar|page_tables))', LAYERS, DECODED, until='^launch last_hidden ')
same.only('cpp', '^copy-async h2d d_dec_meta_slab.* <- h_fwd_(seeds|spos|temps) ', "these come with the other numbers of "
          "the pass, as in one without masks", DECODED)
same.only('cpp', r'^ring engram_finish \(\)$', "a pass that isn't in a graph ends with it too", DECODED)
same.only('cpp', '^finish stream$', "the last graph has the windows, and only the event before it is waited for",
          WITH_WINDOWS)
same.only('rust', r'^(record|finish) ev_fwd_out\b', "the same", DECODED)
same.only('rust', r'^(run graph|> |launch commit_staged )', "ds41-fast makes the windows of these rows before the next pass. `masked.py` checks "
          "that they are made as after a pass without masks", DECODED)
for side in 'cpp', 'rust':
    same.only(side, r'^launch (rt_early_l2_)?prefetch', "its last number counts the passes, and ds41-fast leaves out those "
              "with masks", r'unmasked_.*')
for side in 'cpp', 'rust':
    same.only(side, '^finish stream$', "ds41-fast waits for the masks between the two passes", 'masked_prefill_2x301')
