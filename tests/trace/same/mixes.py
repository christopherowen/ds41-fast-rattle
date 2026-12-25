# `mover/src/layers/mixes.rs`. Rows of 5120 numbers in four streams: 2560 words of 16 bytes for each.

ROW, EPSILON = 5120, '0x1e3ce508'

@same.launch('rt_mhc_rsqrt_kernel')
def inverse_rms(l):
    streams, scale, rows, width, epsilon = l.arguments
    assert (int(width), epsilon) == (4 * ROW, EPSILON)
    return 'inverse_rms', [streams, 2560 * int(rows), scale, rows, epsilon]

@same.launch('rt_mhc_project_hilo_tc_split40_kernel')
def project(l):
    # What is `blockIdx.z` there is y here. If there is something that counts the blocks, the last one also balances.
    streams, function, parts, rows, width, arrived, *ends = l.arguments
    assert (l.template[1], l.grid, int(width)) == ('true', '3x1x40', ROW)
    l.grid = '3x40'
    m = int(rows)
    if arrived == '0':
        assert set(ends) == {'0'}
        ends = same.nothing * 7
    else:
        scale, factors, f, offsets, o, before, after, matrix = ends
        assert (f, o) == ('0', '0')
        ends = [arrived, 1, scale, m, factors, 3, offsets, 24, before, 4 * m, after, 4 * m, matrix, 16 * m]
    paired = '_paired' * (l.template[2] == 'true')
    return f'project_{16 * int(l.template[0])}_in_40{paired}', [streams, 2560 * m, function, 24 * ROW, m, parts,
                                                               960 * m, *ends]

@same.launch('rt_mhc_project_and_pre_mix_fused_hilo_kernel')
def project_and_norm(l):
    streams, weighed, function, norm, mixes, input, codes, scales, rows, width, epsilon, whole = l.arguments
    assert (l.template, int(width), epsilon) == (['true'], ROW, EPSILON)
    m = int(rows)
    return 'project_and_norm', [streams, 2560 * m, weighed, 4 * m, function, 24 * ROW, norm, 640, mixes, 24 * m,
                                input, 640 * m, codes, 640 * m, scales, 160 * m, m, epsilon, whole]

@same.launch('rt_mhc_split_sinkhorn_kernel')
def balance_mixes(l):
    # The factors and offsets are f32 (type 0). The mixes are whole, or in 40 parts and not scaled yet.
    if l[9] == '0': l.not_read('whole mixes have no parts and are scaled already', 10, 11)
    mixes, factors, f, offsets, o, before, after, matrix, rows, split, scales, parts = l.arguments
    assert (f, o) == ('0', '0')
    m = int(rows)
    if split == '0':
        # The C++ doesn't look at the count of parts then. The port goes by it, and at 0 the numbers are whole.
        given, parts = [mixes, 24 * m, *same.nothing, *same.nothing], 0
    else:
        assert (parts, split) == ('40', mixes)
        given = [*same.nothing, split, 240 * m, scales, m]
    return 'balance_mixes', [*given, factors, 3, offsets, 24, before, 4 * m, after, 4 * m, matrix, 16 * m, parts]

@same.launch('rt_mhc_prefill_premix_kernel')
def mix_and_quantize(l):
    if l[13] != '1': l.not_read('it writes this only if the last argument asks for it', 8)
    (streams, output, shares, crossed, weighed, norm, out, scale, input, codes, scales, rows, epsilon,
     whole) = l.arguments
    assert epsilon == EPSILON
    m = int(rows)
    made = [scale, m, *((input, 640 * m) if whole == '1' else same.nothing), codes, 640 * m, scales, 160 * m,
            epsilon, whole]
    if l.template == ['false']:
        assert (output, shares, crossed, out) == ('0',) * 4
        return 'mix_and_quantize', [streams, 2560 * m, weighed, 4 * m, norm, 640, *made]
    return 'update_mix_and_quantize', [streams, 2560 * m, output, 1280 * m, shares, 4 * m, crossed, 16 * m,
                                       weighed, 4 * m, norm, 640, out, 2560 * m, *made]

@same.launch('rt_mhc_pre_mix_rmsnorm_kernel')
def mix_norm_quantize(l):
    if l[8] == '0': l.built_in('no codes, so no scales', {9: 0})
    else: l.built_in('it has no variant that waits', {'<0>': 'false'})
    streams, weighed, norm, is_bf16, out, rows, width, epsilon, codes, scales, before = l.arguments
    assert (is_bf16, int(width), epsilon, before) == ('1', ROW, EPSILON, '0')
    m = int(rows)
    if codes == '0':
        name = 'mix_and_norm_early' if l.template == ['true'] else 'mix_and_norm'
        return name, [streams, 2560 * m, weighed, m, norm, 640, out, 640 * m, *same.nothing, epsilon]
    return 'mix_norm_quantize', [streams, 2560 * m, weighed, m, norm, ROW, out, ROW * m, codes, ROW * m,
                                 scales, 160 * m, epsilon]

@same.launch('rt_mhc_post_update_kernel')
def update_streams(l):
    streams, output, shares, crossed, out, rows, width, bands = l.arguments
    assert (int(width), bands) == (ROW, '0')
    m = int(rows)
    # `true` has the output in bf16.
    given = [output, 640 * m, *same.nothing] if l.template == ['true'] else [*same.nothing, output, 1280 * m]
    return 'update_streams', [streams, 2560 * m, *given, shares, m, crossed, 4 * m, out, 2560 * m, 1, 640]

@same.launch('rt_mhc_post_update_next_fused_p13e_kernel')
def update_mix_project(l):
    l.not_read('it is for the packed rows, and there are none', 18)
    (streams, output, shares, crossed, weighed, function, norm, out, mixes, input, codes, scales, rows, width, epsilon,
     whole, bands, packed, _) = l.arguments
    assert (l.template, int(width), epsilon) == (['false', 'true'], ROW, EPSILON)
    # Without the output of the experts in bands, or packed for the other ranks.
    assert (bands, packed) == ('0', '0')
    m = int(rows)
    return 'update_wide_and_norm_exact', [streams, 2560 * m, output, 1280 * m, shares, 4 * m, crossed, 16 * m,
                                          weighed, 4 * m, function, 24 * ROW, norm, 640, out, 2560 * m, mixes, 24 * m,
                                          input, 640 * m, codes, 640 * m, scales, 160 * m, *same.nothing, m, epsilon,
                                          whole]
