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

same.covers('(decode|verify)_.*|fork.*', '^copy-async d2h h_tetris_eids ')

# What passes do as long as the packages of `mover/README.md` aren't there. Each of these adds its lines, in its file.
same.covers('prefill_.*|resume|image', BOTH)
DECODES = '(decode|verify)_.*|fork.*'
same.covers(DECODES, BOTH + r'|^(record|finish) ev_fwd_out')
# After that event comes the graph that makes drafts ready for the drafter, which isn't here yet.
same.covers(DECODES, '^(capture|captured|ready|run) graph', until='^record ev_fwd_out')
same.covers(DECODES, r'^([|>] )?ring (\w+_mix|(placed|two_waves|wave)_sum|prefetch_after_join) ')
same.covers(DECODES, r'^([|>] )?launch rt_(embed_mhc_init|mhc_pre_mix_rmsnorm|mhc_post_update)_kernel')
for side in 'cpp', 'rust':
    same.only(side, r'^captured graph', "the graphs don't have all launches yet, so their lengths differ")

# Package 2 takes this out.
same.only('rust', r'^launch (project_16_in_40|balance_mixes|update_wide_and_norm_exact|update_streams) ',
          "nothing turns the streams in the layers before the last one yet",
          '.*_(600|[1-9]\\d{3,}|sliced)|resume|image')
for side in 'cpp', 'rust':
    same.only(side, '.*', "no order asks for logits yet", 'decode_logits')
same.only('cpp', '^finish stream', "nothing has gone to these buffers that would still be on its way",
          'prefill_24x64|image')

PROMPTS = 'prefill_.*|image|resume'
same.covers(PROMPTS, r'^ring gather_host \((8|16)\)$')
same.only('cpp', r'^ring gather_host \((8|16)\)$', "how a prompt runs follows from the work alone, which is the "
          "same on all ranks", PROMPTS)
