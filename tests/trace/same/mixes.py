# `mover/src/layers/mixes.rs`. Rows of 5120 numbers in four streams: 2560 words of 16 bytes for each.

ROW, EPSILON = 5120, '0x1e3ce508'

@same.launch('rt_mhc_rsqrt_kernel')
def inverse_rms(l):
    streams, scale, rows, width, epsilon = l.arguments
    assert (int(width), epsilon) == (4 * ROW, EPSILON)
    return 'inverse_rms', [streams, 2560 * int(rows), scale, rows, epsilon]

@same.launch('rt_mhc_project_smallm_bf16_kernel')
def project_narrow(l):
    streams, function, scale, mixes, rows, width = l.arguments
    assert int(width) == 4 * ROW
    return 'project_narrow', [streams, 2560 * int(rows), function, 24 * 2560, scale, rows, mixes, 24 * int(rows)]

@same.launch('rt_mhc_split_sinkhorn_kernel')
def balance_mixes(l):
    # The factors and offsets are f32 (type 0), and the mixes aren't in parts.
    mixes, factors, f, offsets, o, before, after, matrix, rows, split, scales, parts = l.arguments
    assert (f, o, split, scales) == ('0', '0', '0', '0')
    m = int(rows)
    return 'balance_mixes', [mixes, 24 * m, *same.nothing, *same.nothing, factors, 3, offsets, 24, before, 4 * m,
                             after, 4 * m, matrix, 16 * m, parts]

@same.launch('rt_mhc_pre_mix_rmsnorm_kernel')
def mix_norm_quantize(l):
    streams, weighed, norm, is_bf16, out, rows, width, epsilon, codes, scales, before = l.arguments
    assert (is_bf16, int(width), epsilon, before) == ('1', ROW, EPSILON, '0')
    m = int(rows)
    if codes == '0':
        return 'mix_and_norm', [streams, 2560 * m, weighed, m, norm, 640, out, 640 * m, *same.nothing, epsilon]
    return 'mix_norm_quantize', [streams, 2560 * m, weighed, m, norm, ROW, out, ROW * m, codes, ROW * m,
                                 scales, 160 * m, epsilon]

@same.launch('rt_mhc_post_update_kernel')
def update_streams(l):
    streams, output, shares, crossed, out, rows, width, bands = l.arguments
    assert (l.template, int(width), bands) == (['false'], ROW, '0')
    m = int(rows)
    return 'update_streams', [streams, 2560 * m, output, 640 * m, *same.nothing, shares, m, crossed, 4 * m,
                              out, 2560 * m, 1, 640]

# Layer 39 goes on with the last row only, and that part isn't here yet.
same.covers('prefill_100', '^launch rt_mhc_|^ring (sum_bf16|wave_)', until=r'd_h4_a\+4055040')
