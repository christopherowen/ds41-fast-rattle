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

for side in 'cpp', 'rust':
    same.only(side, '.*', "no order asks for logits yet", 'decode_logits')

PROMPTS = r'prefill_.*|image(_\w+)?|resume(_written)?|(again|logits)_after_.*'
same.only('cpp', r'^ring gather_host \((8|16)\)$', "how a prompt runs follows from the work alone, which is the "
          "same on all ranks", PROMPTS)
