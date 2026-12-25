# `mover/src/passes/draft_head.rs`: the forms of the head that the drafter reads.

ROWS, WIDTH = 32320, 5120

@same.launch('rt_cert_int8_build_kernel')
def pack_int8(l):
    same.place('head.int8', l[1])
    weights, _, scales, norms, bounds, rows, width = l.arguments
    rows, l.stream = int(rows), 'default'
    size = rows * int(width)
    return 'pack_int8', [weights, size, 'head.int8', size, scales, rows, norms, rows, bounds, rows, width]

@same.launch('pack_draft5_kernel')
def pack_draft(l):
    same.place('head.int8', l[0])
    same.place('head.draft', l[1])
    l.built_in('the only way there is', {'<0>': 0})
    lanes = int(l.arguments[2])
    return 'pack_draft', ['head.int8', lanes, 'head.draft', lanes // 32]

# What has no name in ds41-fast. The parts of the second matrix are in one buffer there.
for name, bytes in ('int8', ROWS * WIDTH), ('draft', ROWS * WIDTH // 512 * 320):
    same.line(rf'^allocate device device\d+ {bytes}$', f'allocate device head.{name} {bytes}', "it has no name there")
for name, start, bytes in ('tiles', '', 8), ('low', r'\+2585600', 384), ('seventh', r'\+126694400', 64):
    same.line(rf'^copy h2d device\d+{start} <- host {ROWS * 10 * bytes} ', f'copy h2d head.seven_{name} <- host '
              f'{ROWS * 10 * bytes} ', "its four parts have a buffer each here")
same.only('rust', '^allocate device head.seven_', "the same", 'start')
same.only('rust', '^(copy d2h host <-|free device) head.int8', "a buffer without a name in ds41-fast", 'start')
