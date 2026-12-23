# `mover/src/passes.rs` and `mover/src/passes/`.

@same.launch('rt_embed_mhc_init_kernel')
def embed_tokens(l):
    # A block writes to one stream here, and not to all four. The weights are bf16.
    tokens, weights, is_bf16, streams, mix, rows, width, vocabulary, chosen, candidates = l.arguments
    m = int(rows)
    assert (is_bf16, int(width), l.grid) == ('1', 5120, f'20x{m}' if m > 1 else '20')
    l.grid = l.grid.replace('20', '80', 1)
    return 'embed_tokens', [tokens, m, *same.nothing, weights, 5120 * int(vocabulary), streams, 20480 * m, mix, 4 * m,
                            chosen, m, candidates, m, vocabulary]

PARTS = 'dec_meta_slab|slot_ids|positions|token_ids|tap_slot_dst|batch_win_prev|sample_(seeds|pos|temps)'
BOTH = rf'^copy-async h2d d_({PARTS})\b|^finish stream$|^ring check |^launch rt_embed_mhc_init_kernel'

# What passes do as long as the packages of `mover/README.md` aren't there. Each package adds its lines, in its own file.
same.covers('prefill_.*|resume|image', BOTH)
DECODES = '(decode|verify)_.*|fork.*'
same.covers(DECODES, BOTH + r'|^(capture|captured|ready|run) graph|^(record|finish) ev_fwd_out')
same.covers(DECODES, r'^([|>] )?ring (\w+_mix|(placed|two_waves|wave)_sum|prefetch_after_join) ')
same.covers(DECODES, r'^([|>] )?launch rt_(embed_mhc_init|mhc_pre_mix_rmsnorm|mhc_post_update)_kernel')
for side in 'cpp', 'rust':
    same.only(side, r'^captured graph', "the graphs of the decode passes don't have all of it yet")

# These go away one by one, as the rest of this package comes.
LATER = "the rest of `mover/src/passes` isn't here yet"
same.only('cpp', r'^copy-async h2d d_\S+ <- h_fwd_(seeds|spos|temps) ', LATER, 'prefill_.*|resume|image')
same.only('cpp', r'launch rt_mhc_pre_mix_rmsnorm_kernel.*, (layers\.20\.attn_)?norm\.weight', LATER)
same.only('cpp', r'^(record|finish) ev_fwd_out|^finish stream', LATER, DECODES)
same.only('rust', r'^finish stream', LATER, DECODES)
same.only('cpp', r'^(capture|ready|run) graph', LATER, DECODES)
same.only('rust', r'^(capture|ready|run) graph', LATER, DECODES)
same.only('rust', r'^launch (project_16|balance_mixes|update_mix_project|update_streams) ',
          "nothing turns the streams in the layers before the last one yet", '.*_(600|[1-9]\\d{3,}|sliced)|resume|image')
for side in 'cpp', 'rust':
    same.only(side, '.*', LATER, 'warm|sample|prefill_sliced')
    same.only(side, '.*', "no order asks for logits yet, or has a grammar's mask", 'decode_(logits|grammar)')
    same.only(side, r'^copy-async h2d d_(token_ids|pass\+131200|page_tables)', "no order has an image yet", 'image')
same.only('cpp', '^finish stream', "nothing has gone to these buffers that would still be on its way", 'prefill_24x64|image')
