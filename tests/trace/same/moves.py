# `mover/src/passes/moves.rs`, and what `pass.rs` and `prompt.rs` do when the first rows of a prompt aren't needed any
# more. This is the first rank. ds41-fast has a block for each 256 words, and here there is one for each row.

STREAMS, PACKED = 2560, 2561 # words of 16 bytes for each row, without and with the four weights

def ranges(argument):
    numbers = argument[1:-1].split()
    return ['{' + ' '.join(half) + '}' for half in (numbers[:4], numbers[4:])]

@same.launch('rt_cyclic4_pack_block_to_c4_h4_kernel')
def deal_streams(l):
    streams, weighed, packed, sent, offset, most = l.arguments
    l.grid = str(4 * int(most))
    return 'deal_streams', [streams, '~', weighed, '~', packed, 4 * PACKED * int(most), *ranges(sent), offset, most]

@same.launch('rt_cyclic4_unpack_block_to_c4_h4_kernel')
def gather_streams(l):
    packed, streams, weighed, got, first, most = l.arguments
    count = sum(map(int, ranges(got)[1][1:-1].split()))
    l.grid = str(count)
    return 'gather_streams', [packed, 4 * PACKED * int(most), streams, STREAMS * count, weighed, count, *ranges(got),
                              first, most]

@same.launch('rt_cyclic4_pack_h4_pm_kernel')
def pack_streams_and_mixes(l):
    streams, weighed, packed, count = l.arguments
    m = int(count)
    l.grid = count
    return 'pack_streams_and_mixes', [streams, STREAMS * m, weighed, m, packed, PACKED * m]

@same.launch('rt_cyclic4_unpack_h4_pm_kernel')
def unpack_streams_and_mixes(l):
    packed, streams, weighed, first, count, each = l.arguments
    m = int(count)
    l.grid = count
    return 'unpack_streams_and_mixes', [packed, 4 * PACKED * int(each), streams, STREAMS * m, weighed, m, first, each]

@same.launch('rt_rebase_batch_win_prev_kernel')
def move_rows(l):
    rows, count, by = l.arguments
    return 'move_rows', [rows, count, by]

same.only('cpp', r'^launch rt_rebase_batch_win_prev_kernel grid 1 block 256 \(\S+, 128, ',
          "after the last layer nobody reads the window of the last row")
same.covers('prefill_.*|resume|image',
            r'^launch rt_(cyclic4_(un)?pack_(block_to_c4_h4|h4_pm)|rebase_batch_win_prev)_kernel|'
            r'^ring (swap|gather) \(d_(h4|pre_mix)_|^copy-async d2d d_(h4|pre_mix)_a|'
            r'^launch rt_mhc_pre_mix_rmsnorm_kernel.*, layers\.20\.attn_norm\.weight')
