# The phase `load`: `mover/src/weights.rs`.

ROW, HEAD = 5120, 32320

WAITS = "the device is waited for by waiting for its streams, and only one is in use"
same.only('cpp', r'^finish device$', WAITS, '(?!load$).*')
# Before that, both wait for it when the memory has been measured.
same.only('cpp', r'^finish device$', WAITS, 'load', since='^copy h2d ')
same.only('rust', r'^finish default$', "the mover waits for its own stream before others may read the weights")

@same.launch('rt_engram_weight_product_kernel')
def multiply_weights(l):
    # Both weights are bf16 (type 1) with four numbers for each column, one for a stream.
    assert [l[i] for i in (1, 2, 4, 5, 8, 9)] == ['1', '1', '1', '1', '4', str(ROW)]
    return 'multiply_weights', [*same.nothing, l[0], 4 * ROW, *same.nothing, l[3], 4 * ROW, l[6], 4 * ROW, l[7], 1]

@same.launch('g16_build_kernel')
def pack_head(l):
    l.built_in('the rows of the head are in their own order', {5: 0})
    return 'pack_head', [l[0], HEAD * ROW, l[1], HEAD * 1440, l[2], HEAD * 1440, l[3], HEAD, l[4], HEAD]
