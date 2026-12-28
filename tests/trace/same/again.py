# `mover/src/passes/again.rs`: rows that draw again with masks, and rows of logits.

V, ROW, MASK = 32320, 5120, 4040

@same.launch('rt_lm_head_local_argmax_kernel')
def choose_tokens(l):
    logits, *rows, best, tokens, m, width, token, hidden, masks, limited, words = l.arguments
    assert (l.template, width, words, int(token) % V) == (['true'], str(V), str(MASK), 0)
    rows = [part for name in rows for part in (name, m)]
    # Where it says which row was bad is a global of the original's module.
    return 'choose_tokens', [logits, V * int(m), hidden, ROW * int(m), *rows, limited, m, masks, MASK * int(m), best, m, tokens,
                             m, 'h_fault_sink+772', 1, width, token, words]

why = "the logits of a rank stay together on their way to the host, and it finds each row in them"
same.line(r'^copy-rows d2h h_row_logits every 517120 <- d_masked_logits every 129280 129280x(\d) on stream$',
          lambda l: f'copy-async d2h h_row_logits <- d_masked_logits {517120 * int(l[1])} on stream', why)
same.only('cpp', r'^copy-rows d2h h_row_logits\+(129280|258560|387840) every 517120 <- d_masked_logits\+\d+ every 129280 ', why,
          'logits_.*')
