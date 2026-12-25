# Rows in fp8 times a matrix, which many parts of the mover have: the Engram, the experts, and the drafter.

# The numbers that each matrix has, by the end of its name.
NUMBERS = {'attn.wq_a': 1280 * 5120, 'attn.wkv': 512 * 5120, 'attn.wq_b': 32768 * 1280, 'attn.wo_a': 8192 * 4096,
           'attn.wo_b': 5120 * 8192, 'attn.indexer.wq_b': 4096 * 1280, 'ffn.shared_experts.w2': 5120 * 576,
           'main_proj': 5120 * 15360, 'engram.wkv': 25600 * 6144}

def coded(x, scales, m, width, code=16, scale=1):
    """Rows in fp8, with as many bytes in an element of each slice."""
    return [x, m * width // code, scales, m * width // 32 // scale]

def ring(to):
    """Where a kernel sends its rows: the ring's memory, and what the original says about the place there."""
    control, state, waves, *ends = to.strip('{}').split()
    return [control, 1, state, 1, waves, 1, 'ring_control', same.ring_bytes], ends

def is_sent(to):
    return set(to.strip('{}').split()) != {'0'}

def turned(positions, turns, m, head='512'):
    if positions == '0': return [*same.nothing * 2, 0]
    # Those of the guesses that the drafter's last layer keeps, for which ds41-fast borrows a buffer.
    return [positions.replace('d_dspark_seed_pos', 'd_dspark_kept_pos'), m, turns, 32, head]

# ---------------------------------------------------------------- matrices as they are
def product(l, word=1):
    """The input, the numbers that all of these kernels get, and how many numbers they make."""
    x, scales, w, w_scale, _, m, n, k, row, column, columns, x_row, x_group, y_row, y_group, w_group = l.arguments[:16]
    m, numbers = int(m), NUMBERS[w.split('.', 2)[-1].removesuffix('.weight')]
    # Those of the matrix's columns are in groups of 32 here, and so are those of the input's.
    by_scale = [same.over(number, 32) for number in (k, column, columns, x_row, x_group)]
    k, column, columns, x_row, x_group = by_scale
    if l.grid.count('x') == 2:
        # Blocks in two directions, where ds41-fast has three.
        wide, high, groups = map(int, l.grid.split('x'))
        l.grid = f'{wide}x{high * groups}'
    return [*coded(x, scales, m, x_row * 32, 16, word), w, numbers // 16, w_scale, numbers // 1024 // word], [
        m, n, k, row, column, columns, x_row, x_group, y_row, y_group, w_group], m * int(y_row)

def made_codes(l, size):
    """Where a kernel writes its product if that gets codes right away."""
    codes, scales, *more = l.arguments[16:]
    assert l.arguments[4] == '0' and set(more) <= {'0'}, l.arguments
    return [codes, size // 4, scales, size // 32]

@same.launch('rt_linear_mxfp8_mma_tiled_kernel')
def tiles(l):
    if l.template[3] == 'true': l.not_read('codes go another way than numbers', '<0>')
    is_bf16, high, wide, is_coded = l.template
    before, numbers, size = product(l)
    if is_coded == 'true': return f'coded_{high}x{wide}_codes', [*before, *made_codes(l, size), *numbers]
    assert set(l.arguments[16:]) == {'0'}
    size = [size // 8] if is_bf16 == 'true' else [size // 4]
    last = [] if is_bf16 == 'true' else [0]
    return f'coded_{high}x{wide}' + '_bf16' * (is_bf16 == 'true'), [*before, l.arguments[4], *size, *numbers, *last]

@same.launch('rt_linear_mxfp8_tc_decode_kernel')
def few_rows(l):
    # Warps over the rows and the columns, and what each warp of these makes.
    is_bf16, high, wide, _, halves, is_coded, last = l.template
    assert (is_bf16, last) == ('true', 'false')
    before, numbers, size = product(l)
    small = high in '12' or (high == '4' and int(wide) * int(halves) == 2)
    l.built_in('how the work is divided', {'<3>': 8 if small else 4})
    name = f'decode_{16 * int(high)}x{8 * int(wide) * int(halves)}'
    if is_coded == 'true': return name + '_codes', [*before, *made_codes(l, size), *numbers]
    assert set(l.arguments[16:]) == {'0'}
    return name + '_bf16', [*before, l.arguments[4], size // 2, *numbers]

@same.launch('rt_linear_mxfp8_tc_decode_p12_kernel')
def fused(l):
    what, rows = l.template[5], int(l.template[8])
    heavy = same.heavy.get(l.arguments[2].removesuffix('.weight'))
    if heavy and rows <= 16: return stays_packed(l, *heavy)
    assert what in '013' and l.template[9].split(')')[1] in ('0', '2'), l.template
    many = rows > 64 or (rows >= 48 and what == '1')
    many = many or what == '0'
    l.built_in('how the work is divided', {'<1>': (rows + 15) // 16, '<2>': 2 if many else 4, '<4>': 2, '<6>': 512})
    if what != '0' or is_sent(l[22]):
        l.built_in('how the work is divided', {'<3>': 16 if what == '3' and rows <= 16 else 8})
    l.built_in('codes and turned numbers are made of bf16, and the others are f32', {'<0>': str(what != '0').lower()})
    if what != '1': l.built_in('it turns nothing', {16: 0, 17: 0})
    if what != '3': l.built_in('it makes no codes', {18: 0, 19: 0})
    else: l.built_in('it makes only codes', {4: 0})
    if what != '0': l.built_in('only floats are sent', {'22.*': 0})
    elif is_sent(l[22]): l.not_read("the ring's memory gets the numbers", 4)
    is_bf16, _, _, steps, _, what, _, early, rows, load, by_rows = l.template
    # Weights that are read in wide words, whose scales are too.
    is_wide = load.endswith('2')
    before, numbers, size = product(l, 8 if is_wide else 1)
    positions, turns, codes, scales, a, b, to = l.arguments[16:]
    assert (a, b) == ('0', '0')
    # Only what goes to the ring in waves counts its blocks the other way.
    if by_rows == 'true' and not is_sent(to): return '?', []
    m, end = numbers[0], '_wide' * is_wide + '_early' * (early == 'true')
    if what == '3':
        groups = int(l.arguments[13]) // int(l.arguments[6])
        return f'coded_{rows}{end}', [*before, codes, size // 4, scales, size // 32, *numbers, groups]
    if what == '1':
        return f'turned_{rows}{end}', [*before, l.arguments[4], size // 2, *turned(positions, turns, m), *numbers, 1]
    if is_sent(to):
        # The rows are in the ring's memory, and nobody reads the buffer that ds41-fast names too.
        memory, (order, op, flags, direct) = ring(to)
        assert order in ('0', '2'), to
        return f'sent_{rows}{end}', [*before, *memory, op, flags, direct, int(order == '2'), by_rows, *numbers, 1]
    return f'floats_{rows}_by_{steps}{end}', [*before, l.arguments[4], size, *numbers, 1]

# ---------------------------------------------------------------- packed matrices
def aligned(at):
    return (at + 255) // 256 * 256

def packed(view):
    """The parts of a packed matrix, the exponents that it has most often, and its numbers of rows and columns."""
    panels, extra, starts, bases, scales, frequent, n, k, *how = view.strip('{}').split()
    name, n, k = panels.removesuffix('.z2b+256'), int(n), int(k)
    at = aligned(256 + n * k // 512 * 96 * 4)
    then = aligned(at + 4 * (n // 2 + 1))
    assert (starts, bases, scales) == (f'{name}.z2b+{at}', f'{name}.z2b+{then}', f'{name}.z2b+{then}')
    assert how[:2] == ['1', '1']
    # Without any other exponents ds41-fast gives a place that holds nothing. It never says how many words there are.
    some = how[3] != '0'
    assert some or (extra, how[2]) == ('host', '0'), view
    assert not some or extra == f'{name}.z2b+{aligned(then + n * k // 1024)}', extra
    extra = [f'{name}.extra', '~'] if some else ['~', '~']
    return [f'{name}.panels', n * k // 512 * 96, *extra, f'{name}.starts', n // 2 + 1], [
        f'{name}.scales', n * k // 1024], int(frequent), (n, k)
same.packed = packed

def unpacked(l, x, scales, view, out, m, sizes, room, to, word=16):
    """What all kernels for a packed matrix have in front. Each group makes `made` numbers of a row."""
    m, (extra, small, frequent, (n, k)) = int(m), packed(view)
    made, x_row, x_group, y_row, y_group = map(int, sizes)
    is_bf16 = l.template[0] == 'true'
    if is_sent(to): l.not_read("the ring's memory gets the numbers", 3)
    if made == n: l.not_read('there is one group', 7, 9)
    l.built_in('its shared memory has a fixed size there', {'shared': 0})
    # With one group nobody looks at these two, and ds41-fast doesn't always say them.
    if made == n: x_group, y_group = k, made
    if l.grid.count('x') == 2: l.grid = l.grid.replace('x1x', 'x')
    l.shared = str(int(l.block) // 32 * 4 * room)
    memory = [*same.nothing * 4, 0, 0, 0, 0]
    if is_sent(to):
        # The same as for `sent`.
        memory, (at, op, flags, direct) = ring(to)
        out, memory = '0', [*memory, at, op, flags, direct]
    out = [out, m * y_row // (2 if is_bf16 else 1)] if out != '0' else same.nothing
    return [*coded(x, scales, m, x_row, word), *extra, *same.nothing, *small, frequent, k, 1, 1, *out,
            int(is_bf16), m, made, x_row, x_group, y_row, y_group, room, int(room == 256), *memory]

@same.launch('z2b_mxfp8_decode_tide_sma_kernel')
def tide(l):
    turns = l[10] != '0'
    l.built_in('how the work is divided', {'<1>': int(l.block) // 32, '<4>': 6 if l.template[4] == '6' else 4})
    l.built_in('it turns the numbers if it has positions', {'<6>': int(turns)})
    if not turns:
        l.built_in('no positions, so no angles', {11: 0})
        l.not_read('no positions, so no heads', '<7>')
    l.not_read('only the launch asks how many words a tile has at most, and a gap', '2.10', '2.11', '2.12')
    x, scales, view, out, m, *rest = l.arguments
    sizes, (positions, turns, a, b, to) = rest[:5], rest[5:]
    is_bf16, _, high, room, places, is_odd, _, head, early = l.template
    assert (a, b) == ('0', '0')
    name = f'tide_{high}' + '_odd' * (is_odd == 'true') + '_dense' * (places == '6') + '_early' * (early == 'true')
    return name, [*unpacked(l, x, scales, view, out, m, sizes, int(room[:-1]) + 8, to),
                  *turned(positions, turns, m, head),
                  *same.nothing * 4]

# The matrices of which eight rows have too many words of extra exponents for ds41-fast's packed kernels for up to 16
# rows. It takes one for plain weights then, and here it stays the packed one, with more room and the same results.
# `README.md` has that under "Different on purpose", and `as_plain` of `tests/ptx/moe.py` compares the bytes.
same.heavy = {}

def note_heavy(name, view):
    most, is_shared = int(view.strip('{}').split()[11]), name.endswith('ffn.shared_experts.w2')
    # The drafter's `w2` never comes to one of these kernels.
    if name.startswith('layers.') and is_shared: limit, room = 320, 584
    elif name.endswith('.wq_b'): limit, room = 640, 1288
    else: return
    assert most <= room - 8
    if most > limit: same.heavy[name] = view, room

def stays_packed(l, view, room):
    x, scales, w, w_scale, out, m, n, k, row, column, columns, *steps = l.arguments[:16]
    x_row, x_group, y_row, y_group, w_group = steps
    positions, turns, *others = l.arguments[16:]
    is_bf16, _, across, _, _, what, head, _, _, _, by_rows = l.template
    *_, (made, looked) = packed(view)
    if positions == '0': l.built_in('no positions, so no angles', {17: 0})
    # Each of the three has one form there: the index, the drafter's queries, and the second step of the shared expert.
    index, drafter = '.indexer.' in w, w.startswith('mtp.')
    l.built_in('the packed kernel divides the work its own way', {
        '<1>': 1, '<2>': 2 if what == '0' else 4, '<3>': 6 if what == '0' else 8, '<4>': 2,
        '<6>': 128 if index else 512, '<7>': str(not index).lower(), '<8>': 8 if drafter and int(m) <= 8 else 16,
        '<9>': f'(ds41::decode_fused::DenseLoad){2 if drafter else 0}'})
    # All of the matrix, or this rank's quarter of the drafter's.
    first = same.rank * made if drafter else 0
    assert w_scale == w.replace('.weight', '.scale') and by_rows == 'false' and not is_sent(others[-1])
    assert set(others[:-1]) == {'0'} and (what == '1') == (is_bf16 == 'true') == (positions != '0')
    assert [*map(int, (n, k, row, column, columns, x_row, x_group, y_row, y_group, w_group))] == [
        made, looked, first, 0, looked, looked, 0, made, 0, 0]
    wide = 8 * int(across)
    assert (l.grid, l.block) == (str(made // wide), '128' if wide == 32 else '64')
    l.grid, l.block = str(made // 32), '128'
    # The index has no kernel of its own for up to eight rows there, and starts late.
    few = 8 if int(m) <= 8 and what == '1' else 16
    if head == '128': l.marks = [*l.marks, *(['overlaps'] if 'overlaps' not in l.marks else [])]
    return f'tide_{few}' + '_odd' * (looked // 64 % 2) + '_early', [
        *unpacked(l, x, scales, view, out, m, (made, looked, looked, made, made), room, others[-1]),
        *turned(positions, turns, m, head), *same.nothing * 4]

@same.launch('z2b_mxfp8_decode_wide_allwarp_kernel')
def many(l):
    if l[11] == '0': l.built_in('no positions, so no angles', {12: 0})
    if l[14] == '0': l.built_in('no codes, so no scales', {15: 0})
    l.not_read('only the launch asks how many words a tile has at most, and a gap', '2.10', '2.11', '2.12')
    x, scales, view, out, m, *rest = l.arguments
    sizes, (to, positions, turns, head, codes, code_scales, a, b) = rest[:5], rest[5:]
    _, warps, tiles, room, groups, early = l.template
    assert groups in ('1', '2')
    assert (warps, a, b) == ('4', '0', '0') and (head == '0') == (positions == '0')
    size = int(m) * int(sizes[3])
    made = [codes, size // 4, code_scales, size // 32] if codes != '0' else same.nothing * 2
    name = f'many_{16 * int(tiles)}' + '_any' * (groups == '1') + '_early' * (early == 'true')
    return name, [*unpacked(l, x, scales, view, out, m, sizes, [648, 1608, 256][int(room)], to),
                  *turned(positions, turns, m, head), *made, *same.nothing * 2]

@same.launch('z2b_mxfp8_decode_seq16_kernel')
def few(l):
    l.not_read('only the launch asks how many words a tile has at most, and a gap', '2.10', '2.11', '2.12')
    x, scales, view, out, m, *rest = l.arguments
    sizes, (to, *others) = rest[:5], rest[5:]
    is_bf16, tiles, is_eight, early, room, groups = l.template
    assert (tiles, groups, set(others)) == ('1', '2', {'0'})
    name = f'few_{8 if is_eight == "true" else 16}' + '_early' * (early == 'true')
    return name, unpacked(l, x, scales, view, out, m, sizes, [648, 1608, 256][int(room)], to, 4)

@same.launch('z2b_mxfp8_decode_woa_atomic_quant_kernel')
def few_codes(l):
    l.built_in('how the work is divided', {'<2>': 16})
    l.built_in('its shared memory has a fixed size there', {'shared': 0})
    l.not_read('only the launch asks how many words a tile has at most, and a gap', '2.10', '2.11', '2.12')
    x, scales, view, sums, arrived, codes, code_scales, m, *sizes = l.arguments
    rows, room, _, early = l.template
    m, (extra, small, frequent, (_, k)), room = int(m), packed(view), int(room[:-1]) + 8
    made, x_row, x_group, y_row, y_group = map(int, sizes)
    l.grid, l.shared = l.grid.replace('x1x', 'x'), str(4 * room)
    name = f'few_codes_{rows}' + {648: '', 1288: '_large', 1608: '_huge'}[room] + '_early' * (early == 'true')
    return name, [
        *coded(x, scales, m, x_row, 4), *extra, *same.nothing, *small, frequent, k, sums, 49152, arrived, 64,
        codes, m * y_row // 4, code_scales, m * y_row // 32, m, made, x_row, x_group, y_row, y_group, room]

@same.launch('z2b_verify_roundtrip_gpu_kernel')
def compare_unpacked(l):
    l.built_in('the only way that these packs have', {'<0>': 'true'})
    l.not_compared('buffers that are only there while a matrix is checked', 1, 2, 3)
    l.not_read('only the launch asks how many words a tile has at most, and a gap', '0.10', '0.11', '0.12')
    view, weight, scale, wrong = l.arguments
    extra, small, frequent, (n, k) = packed(view)
    name = extra[0].removesuffix('.panels')
    note_heavy(name, view)
    # Some columns of the matrix lie side by side in a buffer that has no name there.
    if weight.startswith('device'): weight, scale = f'{name}.columns', f'{name}.columns_scale'
    return 'compare_unpacked', [*extra, *same.nothing, *small, frequent, k, 1, 1, weight, n * k // 4,
                                scale, n * k // 1024, f'{name}.wrong', 1]

# In this phase only lines about buffers that it makes are compared. These are about others, or have no name there.
MATRIX = r'(layers|mtp)\.\d+\.(attn\.(wq_b|wo_a|wo_b|indexer\.wq_b)|ffn\.shared_experts\.w2)'
same.only('rust', rf'^copy d2h host <- {MATRIX}\.(weight|scale) ', "ds41-fast copies a matrix that it packs too, "
          "but on the stream", 'start')
# The drafter's `wq_b` and `wo_a` are whole in the pack, and each rank packs its quarter.
for quarter in (10485760, 8388608, 10240, 8192) if same.rank else ():
    part = rf'mtp\.\d\.attn\.(wq_b|wo_a)\.(weight|scale)\+{same.rank * quarter} {quarter} '
    same.only('rust', f'^copy d2h host <- {part}', "ds41-fast copies the part of a matrix that it packs too, but on "
              "the stream", 'start')
same.only('rust', rf'^((allocate|free) device|fill|copy d2h host <-) {MATRIX}\.wrong\b', "ds41-fast counts what the "
          "packed matrix has wrong in a buffer without a name", 'start')
same.only('rust', rf'^((allocate|free) device|copy h2d) {MATRIX}\.columns(_scale)?\b', "ds41-fast copies these columns "
          "on the GPU, into a buffer without a name", 'start')
