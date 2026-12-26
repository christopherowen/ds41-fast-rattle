"""Tests what `ptx.py` says of small kernels in PTX: those that are launched while the one before still runs, those whose lanes
don't agree on the scales of a matrix product, those whose last block does something for all, and those that count on where their
arrays lie in shared memory. One more kind is for `named.py`: sums of two products of which either can be fused."""
import contextlib, ctypes as c, io, sys, tempfile

import numpy as np

import named
from inputs import tensor_map
from ptx import LIB, Call, Module, Pair, fixed, fresh

HEAD = '.version 8.6\n.target sm_121a\n.address_size 64\n'
KERNEL = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    ld.param.u64 %rd3, [{name}_param_2];
    mov.u32 %r4, 7;
    {body}
    add.s32 %r3, %r1, %r2;
    st.global.u32 [%rd3], %r3;
    ret;
}}
"""
INPUT, WEIGHTS, WAIT = 'ld.global.u32 %r1, [%rd1];', 'ld.global.u32 %r2, [%rd2];', 'griddepcontrol.wait;'
KERNELS = dict(
    waits_first=[WAIT, INPUT, WEIGHTS],
    reads_weights=[WEIGHTS, WAIT, INPUT],
    reads_input=[INPUT, WAIT, WEIGHTS],
    writes_output=['st.global.u32 [%rd3], %r4;', WAIT, INPUT, WEIGHTS],
    writes_weights=[WAIT, INPUT, WEIGHTS, 'st.global.u32 [%rd2], %r4;'],
    never_waits=[INPUT, WEIGHTS],
)
LATER = 'before it waits for the kernel before, and the C++ only after'
# The kernel for the C++, the one for Rust, whether the weights are marked as fixed, and what `once` has to say.
CASES = [
    ('waits_first', 'waits_first', True, None),
    ('waits_first', 'reads_weights', True, None),
    ('waits_first', 'reads_weights', False, f'it reads weights {LATER}'),
    ('reads_weights', 'reads_weights', False, None),
    ('reads_weights', 'waits_first', False, None),
    ('waits_first', 'reads_input', True, f'it reads input {LATER}'),
    ('reads_weights', 'reads_input', True, f'it reads input {LATER}'),
    ('waits_first', 'writes_output', True, f'it writes output {LATER}'),
    ('writes_weights', 'writes_weights', True, 'weights is marked as fixed, and the kernel writes to it'),
    ('writes_weights', 'writes_weights', False, None),
    ('waits_first', 'never_waits', True, "it doesn't wait for the kernel before, as the C++ does (griddepcontrol.wait)"),
]

with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
    file.write(HEAD + ''.join(KERNEL.format(name=name, body='\n    '.join(body)) for name, body in KERNELS.items())); file.flush()
    pair = Pair(Module(file.name), Module(file.name))
bad = 0
for cpp, rust, marked, right in CASES:
    def make(rng):
        weights = rng.integers(8, 1000, 1, np.uint32); buffers = dict(input=rng.integers(8, 1000, 1, np.uint32), weights=fixed(weights) if marked else weights, output=np.zeros(1, np.uint32))
        return buffers, *(Call(name, 1, 1, [*buffers]) for name in (cpp, rust))
    pair.kept = pair.early = None; pair.hints = False; pair.races = [set(), set()]; pair.notes = set()
    said = pair.once(make, 0); bad += said != right
    print(f'{"ok  " if said == right else "FAIL"} {cpp} and {rust}, weights {"" if marked else "not "}marked: {said}' + (f', but it should be: {right}' if said != right else ''))

# One product of 16 x 8 numbers, with codes and scales from the buffers. All lanes that have a scale of the same row or column load the same one.
PRODUCT = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .pred %p<2>;
    .reg .b16 %rs<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    ld.param.u64 %rd3, [{name}_param_2];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd4, %r1, 24;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.u32 %r10, [%rd5];
    ld.global.u32 %r11, [%rd5+4];
    ld.global.u32 %r12, [%rd5+8];
    ld.global.u32 %r13, [%rd5+12];
    ld.global.u32 %r14, [%rd5+16];
    ld.global.u32 %r15, [%rd5+20];
    shr.u32 %r2, %r1, 2;
    and.b32 %r3, %r1, 3;
    and.b32 %r4, %r1, 1;
    shl.b32 %r5, %r4, 3;
    add.s32 %r6, %r5, %r2;
    mul.wide.u32 %rd6, %r6, 4;
    add.s64 %rd7, %rd2, %rd6;
    ld.global.u32 %r20, [%rd7];
    mul.wide.u32 %rd8, %r2, 4;
    add.s64 %rd9, %rd2, %rd8;
    ld.global.u32 %r21, [%rd9+64];
    {change}
    mov.b32 %r30, 0;
    mov.b16 %rs1, 0;
    mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.f32.e4m3.e4m3.f32.ue8m0 {{%r31, %r32, %r33, %r34}}, \
{{%r10, %r11, %r12, %r13}}, {{%r14, %r15}}, {{%r30, %r30, %r30, %r30}}, %r20, {{%rs1, %rs1}}, %r21, {{%rs1, %rs1}};
    mul.wide.u32 %rd10, %r1, 16;
    add.s64 %rd11, %rd3, %rd10;
    st.global.u32 [%rd11], %r31;
    st.global.u32 [%rd11+4], %r32;
    st.global.u32 [%rd11+8], %r33;
    st.global.u32 [%rd11+12], %r34;
    ret;
}}
"""


def other(scale, compare, lane, bits=1):
    """Changes a scale in the lanes of each four that compare so with `lane`: it's double or half then. Bit 256 is in the byte beside the scale."""
    return f'setp.{compare}.u32 %p1, %r3, {lane};\n    @%p1 xor.b32 {scale}, {scale}, {bits};'


A, B = '%r20', '%r21'
PRODUCTS = dict(
    agree='',
    first_b=other(B, 'ne', 0),      # only lanes 4g have the right scale of B
    not_last_b=other(B, 'eq', 3),   # all but lanes 4g + 3 have it
    first_a=other(A, 'gt', 1),      # only lanes 4g and 4g + 1 have the right scales of A
    beside=other(A, 'gt', 1, 256) + '\n    ' + other(B, 'ne', 0, 256),
)
SAID = 'lanes disagree on scales, and with those of lanes 4g + {} for A and 4g + {} for B, out: '
# The kernel for the C++, the one for Rust, what `check` has to say if it fails, or how often it has to run them again if not.
SCALES = [
    ('agree', 'agree', 0),
    ('agree', 'first_b', SAID.format(0, 1)),
    ('first_b', 'agree', SAID.format(0, 1)),
    ('agree', 'not_last_b', SAID.format(0, 3)),
    ('agree', 'first_a', SAID.format(2, 0)),
    ('first_b', 'first_b', 3),
    ('first_a', 'first_a', 1),
    ('agree', 'beside', 0),
]

with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
    file.write(HEAD + ''.join(PRODUCT.format(name=name, change=change) for name, change in PRODUCTS.items())); file.flush()
    pair = Pair(Module(file.name), Module(file.name))
for cpp, rust, right in SCALES:
    def make(rng):
        # Codes with an exponent below the last one, so that none is a NaN, and scales around 1.
        buffers = dict(codes=rng.integers(0, 1 << 32, 32 * 6, np.uint32) & 0xF7F7F7F7, scales=rng.integers(120, 135, 24, np.uint32), out=np.zeros(32 * 4, np.float32))
        return buffers, *(Call(name, 1, 32, [*buffers]) for name in (cpp, rust))
    with contextlib.redirect_stdout(io.StringIO()) as text: passed = pair.check(f'{cpp} and {rust}', make, seeds=1, flips=0)
    text = text.getvalue()
    if isinstance(right, str): fine = not passed and right in text
    else: fine = passed and (f'the same in {right} more runs' in text if right else 'more runs' not in text)
    sides = {side for side in ('C++', 'Rust') if f'in {side}: lanes disagree on the scales' in text}
    if passed: fine &= sides == ({'C++', 'Rust'} if right else set())
    bad += not fine
    print(f'{"ok  " if fine else "FAIL"} scales: ' + text.strip().replace('\n', '\n     '))

# Each block writes its own number and counts itself. Who comes last of so many writes the sum, and the count starts again. If a kernel
# expects too few, more than one block does that, and in whatever order they run here, the last one of all has the right sum.
COUNTED = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    ld.param.u64 %rd3, [{name}_param_2];
    mov.u32 %r1, %ctaid.x;
    mul.wide.u32 %rd4, %r1, 4;
    add.s64 %rd5, %rd2, %rd4;
    add.s32 %r2, %r1, 5;
    st.global.u32 [%rd5], %r2;
    atom.global.acq_rel.add.u32 %r3, [%rd1], 1;
    setp.ne.u32 %p1, %r3, {last};
    @%p1 bra END;
    st.global.u32 [%rd1], 0;
    ld.global.u32 %r4, [%rd2];
    ld.global.u32 %r5, [%rd2+4];
    ld.global.u32 %r6, [%rd2+8];
    ld.global.u32 %r7, [%rd2+12];
    add.s32 %r8, %r4, %r5;
    add.s32 %r9, %r6, %r7;
    add.s32 %r10, %r8, %r9;
    st.global.u32 [%rd3], %r10;
END:
    ret;
}}
"""
APART = 'nothing orders this in the Rust kernel'  # who comes too early reads numbers that others may not have written yet
OVER = "blocks of the Rust kernel write over what others wrote in count, sum, and those of the C++ don't"
COUNTS = [('all_four', 'all_four', None, ()), ('all_four', 'each_two', OVER, ()), ('each_two', 'each_two', APART, ()),
          ('all_four', 'each_two', OVER.replace('count, sum', 'count'), ('sum',))]  # `over` is only for the buffers that it names
with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
    file.write(HEAD + ''.join(COUNTED.format(name=name, last=last) for name, last in dict(all_four=3, each_two=1).items())); file.flush()
    pair = Pair(Module(file.name), Module(file.name))
for cpp, rust, right, over in COUNTS:
    def make(rng):
        buffers = dict(count=np.zeros(1, np.uint32), numbers=np.zeros(4, np.uint32), sum=np.zeros(1, np.uint32))
        return buffers, *(Call(name, 4, 1, [*buffers]) for name in (cpp, rust))
    with contextlib.redirect_stdout(io.StringIO()) as text: passed = pair.check(f'{cpp} and {rust}', make, seeds=2, flips=0, handover='who comes last reads what the others wrote', over=over)
    text = text.getvalue(); fine = passed if right is None else not passed and right in text; bad += not fine
    print(f'{"ok  " if fine else "FAIL"} last block: ' + text.strip().replace('\n', '\n     '))

# Each block appends an entry of two parts. The order is up to the GPU, but nothing else is.
APPENDED = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    ld.param.u64 %rd3, [{name}_param_2];
    mov.u32 %r1, %ctaid.x;
    sub.s32 %r2, 3, %r1;
    add.s32 %r3, {word}, {more};
    mul.lo.s32 %r4, {mark}, 3;
    atom.global.relaxed.add.u32 %r5, [%rd1], 1;
    mul.wide.u32 %rd4, %r5, 4;
    add.s64 %rd5, %rd2, %rd4;
    st.global.u32 [%rd5+{skip}], %r3;
    mul.wide.u32 %rd6, %r5, 8;
    add.s64 %rd7, %rd3, %rd6;
    cvt.u64.u32 %rd6, %r4;
    st.global.u64 [%rd7], %rd6;
    ret;
}}
"""
APPENDS = dict(up=dict(), down=dict(word='%r2', mark='%r2'), mixed=dict(word='%r2'), others=dict(more=6), a_gap=dict(skip=4))
LISTED = [('up', 'down', True, None), ('up', 'down', False, 'words: 4 of 8'), ('up', 'mixed', True, ' of 8'), ('up', 'others', True, 'words: 4 of 8'), ('up', 'a_gap', True, 'words: ')]
with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
    file.write(HEAD + ''.join(APPENDED.format(name=name, **{**dict(word='%r1', mark='%r1', more=5, skip=0), **how}) for name, how in APPENDS.items())); file.flush()
    pair = Pair(Module(file.name), Module(file.name))
for cpp, rust, is_list, right in LISTED:
    def make(rng):
        buffers = dict(count=np.full(1, 2, np.uint32), words=rng.integers(100, 200, 8, np.uint32), marks=rng.integers(100, 200, 8, np.uint64))
        return buffers, *(Call(name, 4, 1, [*buffers], jobs=1) for name in (cpp, rust))
    with contextlib.redirect_stdout(io.StringIO()) as text: passed = pair.check(f'{cpp} and {rust}', make, seeds=2, flips=0, lists=(('count', 0, ('words', 'marks')),) if is_list else ())
    text = text.getvalue(); fine = passed if right is None else not passed and right in text; bad += not fine
    print(f'{"ok  " if fine else "FAIL"} list: ' + text.strip().replace('\n', '\n     '))

# `a * s + b * c`, with the one or the other product fused. All results may well have the same bf16.
TURNED = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1) {{
    .reg .b16 %rs<2>;
    .reg .b32 %r<3>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    mov.u32 %r1, %ctaid.x;
    mul.wide.u32 %rd3, %r1, 16;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    ld.global.f32 %f2, [%rd4+4];
    ld.global.f32 %f3, [%rd4+8];
    ld.global.f32 %f4, [%rd4+12];
    mul.rn.f32 %f5, {rounded};
    fma.rn.f32 %f6, {fused}, %f5;
    cvt.rn.bf16.f32 %rs1, %f6;
    mul.wide.u32 %rd5, %r1, 2;
    add.s64 %rd6, %rd2, %rd5;
    st.global.b16 [%rd6], %rs1;
    ret;
}}
"""
TURNS = [('by_sine', 'by_sine', 'same'), ('by_sine', 'by_cosine', 'DIFFERS'), ('by_cosine', 'by_sine', 'DIFFERS')]
with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
    products = '%f1, %f3', '%f2, %f4'
    file.write(HEAD + TURNED.format(name='by_sine', fused=products[0], rounded=products[1]) + TURNED.format(name='by_cosine', fused=products[1], rounded=products[0])); file.flush()
    pair = Pair(Module(file.name), Module(file.name))
for cpp, rust, right in TURNS:
    def make(rng):
        buffers = dict(numbers=rng.uniform(0.1, 1, (200, 4)).astype(np.float32), out=np.zeros(200, np.uint16))
        return buffers, *(Call(name, 200, 1, [*buffers]) for name in (cpp, rust))
    pair.kept = pair.early = None; pair.hints = False; pair.races = [set(), set()]; pair.notes = set()
    said = named.verdict(named.alone(make, {}, pair, 1)); bad += said != right; bytes_differ = pair.once(make, 0)
    print(f'{"ok  " if said == right else "FAIL"} {cpp} and {rust}: the sums {"are the same" if said == "same" else "differ"}, and the bytes {"differ" if bytes_differ else "are the same"}')

# Two warps, each with an array of its own. Ours lie where they are least lucky, so the second one starts in the middle of a word whose
# first half the other warp reads. That's no race, but it is one if both use the same number.
BESIDE = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .pred %p<3>;
    .reg .b16 %rs<3>;
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    .shared .align 2 .b16 {name}_two[2];
    .shared .align 2 .b16 {name}_one[1];
    ld.param.u64 %rd1, [{name}_param_2];
    mov.u32 %r1, %tid.x;
    mov.b16 %rs1, 7;
    setp.eq.u32 %p1, %r1, 32;
    @%p1 bra SECOND;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra END;
    st.shared.b16 [{name}_two+2], %rs1;
    ld.shared.b16 %rs2, [{name}_two+2];
    st.global.b16 [%rd1], %rs2;
    bra END;
SECOND:
    st.shared.b16 [{name}_{to}], %rs1;
    st.global.b16 [%rd1+4], %rs1;
END:
    ret;
}}
"""
# Copies a box of 128 x 4 bytes by its tensor map, and stores it as it lies in shared memory.
BOX = """
.extern .shared .align {align} .b8 {name}_room[];
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .pred %p<3>;
    .reg .b32 %r<9>;
    .reg .b64 %rd<9>;
    ld.param.u64 %rd1, [{name}_param_1];
    ld.param.u64 %rd2, [{name}_param_2];
    mov.u32 %r1, {name}_room;
    add.s32 %r2, %r1, 512;
    mov.u32 %r3, 0;
    mov.u32 %r4, 1;
    mov.u32 %r5, 512;
    mbarrier.init.shared.b64 [%r2], %r4;
    mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 %rd3, [%r2], %r5;
    cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd1, {{%r3, %r3}}], [%r2];
WAIT:
    mbarrier.try_wait.parity.shared::cta.b64 %p1, [%r2], %r3;
    @!%p1 bra WAIT;
    mov.u32 %r6, 0;
NEXT:
    add.s32 %r7, %r1, %r6;
    ld.shared.b64 %rd4, [%r7];
    cvt.u64.u32 %rd5, %r6;
    add.s64 %rd6, %rd2, %rd5;
    st.global.b64 [%rd6], %rd4;
    add.s32 %r6, %r6, 8;
    setp.lt.u32 %p2, %r6, 512;
    @%p2 bra NEXT;
    ret;
}}
"""
PLACED = {name: BESIDE.format(name=name, to=to) for name, to in dict(apart='one', both='two+2').items()}
PLACED.update({f'box_{align}': BOX.format(name=f'box_{align}', align=align) for align in (128, 256, 512, 1024)})
OTHER = "a tensor copy to an address or of a width that its map doesn't allow"
# The kernel, what is said of it as a port of itself, and for a box how many bytes its rows have and how many the swizzle is about.
PLACES = [('apart', None, ()), ('both', 'nothing orders this', ()), ('box_128', OTHER, (128, 128)), ('box_512', OTHER, (128, 128)), ('box_1024', None, (128, 128)),
          ('box_256', OTHER, (64, 64)), ('box_512', None, (64, 64)), ('box_128', OTHER, (32, 32)), ('box_256', None, (32, 32)), ('box_128', None, (128, 0))]
with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
    file.write(HEAD.replace('8.6', '9.0') + ''.join(PLACED.values())); file.flush()
    pair = Pair(Module(file.name), Module(file.name)); LIB.px_unlucky(pair.rust.handle)
for name, right, box in PLACES:
    def make(rng):
        buffers = dict(codes=rng.integers(0, 256, 512, np.uint8), map=tensor_map(4, 128, (box[0], 512 // box[0]), box[1]).copy() if box else np.zeros(128, np.uint8), out=np.zeros(512, np.uint8))
        call = lambda: Call(name, 1, 1 if box else 64, [*buffers], shared=520 if box else 0)
        return buffers, call(), call(), (), {'map': {8: ('codes', 0)}} if box else {}
    with contextlib.redirect_stdout(io.StringIO()) as text: passed = pair.check(f'{name} {box or ""}', make, seeds=2, flips=0)
    text = text.getvalue(); fine = passed if right is None else not passed and right in text; bad += not fine
    print(f'{"ok  " if fine else "FAIL"} place: ' + text.strip().replace('\n', '\n     '))

# NVIDIA's optimizer writes sums that take halves as they are. The manual says that these become floats first.
MIXED = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2, .param .u64 {name}_param_3) {{
    .reg .b16 %rs<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    ld.param.u64 %rd3, [{name}_param_2];
    ld.param.u64 %rd4, [{name}_param_3];
    mov.u32 %r1, %tid.x;
    mul.wide.u32 %rd5, %r1, 2;
    mul.wide.u32 %rd6, %r1, 4;
    add.s64 %rd7, %rd1, %rd5;
    add.s64 %rd8, %rd2, %rd5;
    add.s64 %rd9, %rd3, %rd6;
    add.s64 %rd10, %rd4, %rd6;
    ld.global.b16 %rs1, [%rd7];
    ld.global.b16 %rs2, [%rd8];
    ld.global.f32 %r2, [%rd9];
    {body}
    st.global.f32 [%rd10], %r3;
    ret;
}}
"""
FIRST = 'cvt.f32.f16 %r4, %rs1; '
SUMS = dict(
    fma=(FIRST + 'cvt.f32.f16 %r5, %rs2; fma.rn.f32 %r3, %r4, %r5, %r2;', 'fma.rn.f32.f16 %r3, %rs1, %rs2, %r2;'),
    add=(FIRST + 'add.rn.f32 %r3, %r4, %r2;', 'add.rn.f32.f16 %r3, %rs1, %r2;'),
    # These don't exist for this GPU, or not yet here. Nobody may take them for sums of one type.
    refused_sub=(FIRST + 'sub.rn.f32 %r3, %r4, %r2;', 'sub.rn.f32.f16 %r3, %rs1, %r2;'),
    refused_brain=(FIRST + 'add.rn.f32 %r3, %r4, %r2;', 'add.rn.f32.bf16 %r3, %rs1, %r2;'),
)
for name, bodies in SUMS.items():
    files = []
    for body in bodies:
        files.append(file := tempfile.NamedTemporaryFile('w', suffix='.ptx')); file.write(HEAD + MIXED.format(name=name, body=body)); file.flush()
    def make(rng):
        # Any bits at all, and sums where the last ones count.
        halves, near = lambda: rng.integers(0, 1 << 16, 256, np.uint16), rng.integers(0, 2, 256, bool)
        c = np.where(near, rng.standard_normal(256).astype(np.float32), rng.integers(0, 1 << 32, 256, np.uint32).view(np.float32))
        buffers = dict(a=halves(), b=halves(), c=c.astype(np.float32), out=np.zeros(256, np.float32))
        return buffers, Call(name, 1, 256, [*buffers]), Call(name, 1, 256, [*buffers])
    with contextlib.redirect_stdout(io.StringIO()) as text:
        try: passed = Pair(Module(files[0].name), Module(files[1].name)).check(name, make, seeds=20, flips=0)
        except Exception as x: passed = False; print(x)
    text = text.getvalue(); fine = not passed and 'mixed types' in text if name.startswith('refused') else passed; bad += not fine
    print(f'{"ok  " if fine else "FAIL"} mixed: ' + text.strip().replace('\n', '\n     '))

# A store may leave out some of its places. What is there stays, and doesn't count as written.
GAPS = dict(
    fills=('st.global.v2.b32 [%rd3], {%r1, %r1}; st.global.b32 [%rd3+12], %r2;', 'st.global.v4.b32 [%rd3], {%r1, %r1, _, %r2};', None),
    fills_all=('st.global.v2.b32 [%rd3], {%r1, %r1}; st.global.b32 [%rd3+12], %r2;', 'st.global.v4.b32 [%rd3], {%r1, %r1, 0, %r2};', 'numbers: '),
    beside=('st.global.b32 [%rd3+8], %r2; bar.sync 0; st.global.v4.b32 [%rd3], {%r1, _, _, %r2};', 'st.global.b32 [%rd3+8], %r2; st.global.b32 [%rd3], %r1; st.global.b32 [%rd3+12], %r2;', None),
)
# A load with .nc sees no write of the same launch for sure, not even one before a barrier.
STILL = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1) {{
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 77;
    mov.u32 %r3, 5;
    mul.wide.u32 %rd5, %r1, {wide};
    add.s64 %rd3, %rd1, %rd5;
    add.s64 %rd4, %rd2, %rd5;
    {body}
    st.global.u32 [%rd4], %r3;
    ret;
}}
"""
CHANGE = 'ld.global.u32 %r2, [%rd3]; add.s32 %r2, %r2, 1; st.global.u32 [%rd3], %r2; bar.sync 0; '
STILLS = dict(
    reads=('ld.global.nc.u32 %r3, [%rd3];', 'ld.global.nc.u32 %r3, [%rd3];', None),
    changes=(CHANGE + 'ld.global.u32 %r3, [%rd3];', CHANGE + 'ld.global.u32 %r3, [%rd3];', None),
    reads_changed=(CHANGE + 'ld.global.u32 %r3, [%rd3];', CHANGE + 'ld.global.nc.u32 %r3, [%rd3];', 'the Rust kernel writes what it also reads with .nc'),
    changes_later=('ld.global.u32 %r3, [%rd3]; bar.sync 0; ' + CHANGE, 'ld.global.nc.u32 %r3, [%rd3]; bar.sync 0; ' + CHANGE, 'the Rust kernel writes what it also reads with .nc'),
    original_too=(CHANGE + 'ld.global.nc.u32 %r3, [%rd3];', CHANGE + 'ld.global.u32 %r3, [%rd3];', None),
)
for name, (*bodies, right) in {**STILLS, **GAPS}.items():
    wide = 4 if name in STILLS else 16
    files = []
    for body in bodies:
        files.append(file := tempfile.NamedTemporaryFile('w', suffix='.ptx')); file.write(HEAD + STILL.format(name=name, body=body, wide=wide)); file.flush()
    def make(rng):
        buffers = dict(numbers=rng.integers(1, 1000, 64 * wide, np.uint32), out=np.zeros(64 * wide, np.uint32))
        return buffers, Call(name, 1, 256, [*buffers]), Call(name, 1, 256, [*buffers])
    with contextlib.redirect_stdout(io.StringIO()) as text: passed = Pair(Module(files[0].name), Module(files[1].name)).check(name, make, seeds=2, flips=0)
    text = text.getvalue(); fine = (passed and ('in C++, a load with .nc' in text) == (name == 'original_too')) if right is None else not passed and right in text; bad += not fine
    print(f'{"ok  " if fine else "FAIL"} {"still" if name in STILLS else "gap"}: ' + text.strip().replace('\n', '\n     '))

# What NVIDIA's memory model says of hand-overs, for each lane: `None` if all is in order, or what the note has in it. Every lane of a block writes its number to
# `numbers`, then the blocks count themselves, and the last one reads what the others wrote.
ORDER = """
.visible .entry {name}(.param .u64 {name}_param_0, .param .u64 {name}_param_1, .param .u64 {name}_param_2) {{
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    .reg .pred %p<8>;
    .shared .align 8 .b8 {name}_near[1024];
    ld.param.u64 %rd1, [{name}_param_0];
    ld.param.u64 %rd2, [{name}_param_1];
    ld.param.u64 %rd9, [{name}_param_2];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %nctaid.x;
    mov.u32 %r4, %ntid.x;
    mad.lo.s32 %r5, %r2, %r4, %r1;
    mul.wide.u32 %rd5, %r5, 4;
    add.s64 %rd3, %rd1, %rd5;
    mul.wide.u32 %rd6, %r1, 4;
    add.s64 %rd4, %rd1, %rd6;
    add.s64 %rd7, %rd2, %rd6;
    mov.u64 %rd8, {name}_near;
    add.s64 %rd8, %rd8, %rd6;
    setp.eq.u32 %p1, %r1, 0;
    sub.s32 %r6, %r3, 1;
    mov.u32 %r7, 0;
    {body}
$END:
    ret;
}}
"""
WRITE, READ = 'st.global.u32 [%rd3], %r5;', 'ld.global.u32 %r9, [%rd4]; st.global.u32 [%rd7], %r9;'
def last(count, before='bar.sync 0;', after='', share='bar.sync 0; ld.shared.u32 %r7, [{name}_near];'):
    """The first lane counts the block, and says in shared memory whether it's the last."""
    return f'{WRITE} {before} @%p1 {count.replace(";", "; @%p1", count.count(";") - 1)} {after} @%p1 st.shared.u32 [{{name}}_near], %r7; {share} setp.ne.u32 %p2, %r7, %r6; @%p2 bra $END; {READ}'
ADD = 'atom{}.global.add.u32 %r7, [%rd9], 1;'
TURN = '$L1: {} setp.ne.u32 %p2, %r7, %r2; @%p2 bra $L1; bar.sync 0; ld.global.u32 %r8, [%rd4]; add.s32 %r8, %r8, 1; st.global.u32 [%rd4], %r8; bar.sync 0; add.s32 %r9, %r2, 1; {}'
ORDERS = dict(
    last=(last(ADD.format('.acq_rel.gpu')), None),
    last_acquires=(last(ADD.format('.acquire.gpu')), 'block'),
    last_releases=(last(ADD.format('.release.gpu')), 'block'),
    last_relaxed=(last(ADD.format('.relaxed.gpu')), 'block'),
    last_near=(last(ADD.format('.acq_rel.cta')), 'block'),
    fences=(last('fence.acq_rel.gpu; ' + ADD.format('.relaxed.gpu') + ' fence.acq_rel.gpu;'), None),
    fences_full=(last('membar.gl; ' + ADD.format('.relaxed.gpu') + ' membar.sys;'), None),
    fence_before=(last('fence.acq_rel.gpu; ' + ADD.format('.relaxed.gpu')), 'block'),
    fence_after=(last(ADD.format('.relaxed.gpu') + ' fence.acq_rel.gpu;'), 'block'),
    fences_near=(last('fence.acq_rel.cta; ' + ADD.format('.relaxed.gpu') + ' fence.acq_rel.cta;'), 'block'),
    # Full fences are all in one order. With one in each lane on both sides, the counter may be relaxed. With weaker ones it may not.
    full_fences=(last(ADD.format('.relaxed.gpu'), before='membar.gl; bar.sync 0;', share='bar.sync 0; membar.gl; ld.shared.u32 %r7, [{name}_near];'), None),
    weak_fences=(last(ADD.format('.relaxed.gpu'), before='fence.acq_rel.gpu; bar.sync 0;', share='bar.sync 0; fence.acq_rel.gpu; ld.shared.u32 %r7, [{name}_near];'), 'block'),
    full_and_weak=(last(ADD.format('.relaxed.gpu'), before='membar.gl; bar.sync 0;', share='bar.sync 0; fence.acq_rel.gpu; ld.shared.u32 %r7, [{name}_near];'), 'block'),
    full_before=(last(ADD.format('.relaxed.gpu'), before='membar.gl; bar.sync 0;'), 'block'),
    full_after=(last(ADD.format('.relaxed.gpu'), share='bar.sync 0; membar.gl; ld.shared.u32 %r7, [{name}_near];'), 'block'),
    full_near=(last(ADD.format('.relaxed.gpu'), before='membar.cta; bar.sync 0;', share='bar.sync 0; membar.cta; ld.shared.u32 %r7, [{name}_near];'), 'block'),
    # A fence hands on what its lane did, and what it knows of others.
    fence_of_one=(last('fence.acq_rel.gpu; ' + ADD.format('.relaxed.gpu') + ' fence.acq_rel.gpu;', before=''), 'block'),
    counts_too_early=(last(ADD.format('.acq_rel.gpu'), before=''), 'block'),
    warp_only=(last(ADD.format('.acq_rel.gpu'), before='bar.warp.sync 0xffffffff;'), 'block'),
    # The others see the lane's word before a vote, but not what it knows.
    vote=(last(ADD.format('.acq_rel.gpu'), share='bar.warp.sync 0xffffffff; ld.shared.u32 %r7, [{name}_near];'), 'thread'),
    # Turns: each block adds to the same numbers.
    turns=(TURN.format('ld.acquire.gpu.global.u32 %r7, [%rd9];', '@%p1 st.release.gpu.global.u32 [%rd9], %r9;'), None),
    turns_relaxed=(TURN.format('ld.relaxed.gpu.global.u32 %r7, [%rd9];', '@%p1 st.release.gpu.global.u32 [%rd9], %r9;'), 'block'),
    turns_volatile=(TURN.format('ld.volatile.global.u32 %r7, [%rd9];', '@%p1 st.volatile.global.u32 [%rd9], %r9;'), 'block'),
    turns_fenced=(TURN.format('ld.volatile.global.u32 %r7, [%rd9]; fence.acq_rel.gpu;', '@%p1 fence.acq_rel.gpu; @%p1 st.volatile.global.u32 [%rd9], %r9;'), None),
    turns_fenced_late=(TURN.format('ld.volatile.global.u32 %r7, [%rd9]; fence.acq_rel.gpu;', '@%p1 st.volatile.global.u32 [%rd9], %r9; @%p1 fence.acq_rel.gpu;'), 'block'),
    turns_plain=(TURN.format('ld.acquire.gpu.global.u32 %r7, [%rd9];', '@%p1 st.global.u32 [%rd9], %r9;'), 'block'),
    # An atomic in shared memory whose first value a barrier hands on, or doesn't.
    first=('@%p1 st.relaxed.cta.shared.u32 [{name}_near], 0; bar.sync 0; ld.relaxed.cta.shared.u32 %r7, [{name}_near]; st.global.u32 [%rd3], %r7;', None),
    first_unknown=('@%p1 st.relaxed.cta.shared.u32 [{name}_near], 0; ld.relaxed.cta.shared.u32 %r7, [{name}_near]; st.global.u32 [%rd3], %r7;', 'may still see what was there before'),
    first_added=('@%p1 st.relaxed.cta.shared.u32 [{name}_near], 0; atom.relaxed.cta.shared.add.u32 %r7, [{name}_near], 1; st.global.u32 [%rd3], %r7;', 'may still see what was there before'),
    # Lanes of one warp.
    lanes=('st.shared.u32 [%rd8], %r5; bar.warp.sync 0xffffffff; xor.b32 %r8, %r1, 1; mul.wide.u32 %rd10, %r8, 4; mov.u64 %rd11, {name}_near; add.s64 %rd11, %rd11, %rd10; ld.shared.u32 %r9, [%rd11]; st.global.u32 [%rd3], %r9;', None),
    lanes_shuffle=('st.shared.u32 [%rd8], %r5; shfl.sync.xor.b32 %r8, %r1, 1, 31, 0xffffffff; mul.wide.u32 %rd10, %r8, 4; mov.u64 %rd11, {name}_near; add.s64 %rd11, %rd11, %rd10; ld.shared.u32 %r9, [%rd11]; st.global.u32 [%rd3], %r9;', 'shared+'),
    flag_near=('@%p1 st.shared.u32 [{name}_near], %r5; @%p1 st.release.cta.shared.u32 [{name}_near+4], 1; $L1: ld.acquire.cta.shared.u32 %r7, [{name}_near+4]; setp.eq.u32 %p2, %r7, 0; @%p2 bra $L1; ld.shared.u32 %r9, [{name}_near]; st.global.u32 [%rd3], %r9;', None),
    flag_near_relaxed=('@%p1 st.shared.u32 [{name}_near], %r5; @%p1 st.release.cta.shared.u32 [{name}_near+4], 1; $L1: ld.relaxed.cta.shared.u32 %r7, [{name}_near+4]; setp.eq.u32 %p2, %r7, 0; @%p2 bra $L1; ld.shared.u32 %r9, [{name}_near]; st.global.u32 [%rd3], %r9;', 'shared+'),
)
for name, (body, right) in ORDERS.items():
    near = name.startswith('flag_near')
    if near: body = '@%p1 st.shared.u32 [{name}_near+4], 0; bar.sync 0; ' + body
    with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
        file.write(HEAD + ORDER.format(name=name, body=body.replace('{name}', name))); file.flush(); notes = set()
        for seed in range(2):
            mine = dict(numbers=np.zeros(4 * 1024, np.uint8), out=np.zeros(1024, np.uint8), count=np.zeros(4, np.uint8)); module = Module(file.name)
            module.run(name, 4, 64, [*mine], {n: fresh(b) for n, b in mine.items()}, races=True, reverse=seed == 1, seed=seed, jobs=1); notes |= {n for n in module.notes.split('\n') if n.startswith('unordered')}
    fine = not notes if right is None else bool(notes) and any(right in n for n in notes); bad += not fine
    print(f'{"ok  " if fine else "FAIL"} order: {name}: ' + (min(notes) if notes else 'in order'))

# If what is handed on is written and read as an atomic, a missing order is no race. The reader may still see what was there before.
SOFTLY = lambda body: body.replace(WRITE, 'st.relaxed.gpu.global.u32 [%rd3], %r5;').replace('ld.global.u32 %r9, [%rd4]', 'ld.relaxed.gpu.global.u32 %r9, [%rd4]')
LOOSES = dict(
    soft_last=(SOFTLY(last(ADD.format('.acq_rel.gpu'))), None),
    soft_last_relaxed=(SOFTLY(last(ADD.format('.relaxed.gpu'))), 'loose numbers'),
    soft_last_releases=(SOFTLY(last(ADD.format('.release.gpu'))), 'loose numbers'),
    # Its own numbers it knows, and an acquire is what hands things on.
    soft_own=('st.relaxed.gpu.global.u32 [%rd3], %r5; ld.relaxed.gpu.global.u32 %r9, [%rd3]; st.relaxed.gpu.global.u32 [%rd3], %r9;', None),
    soft_flag=('@%p1 ld.acquire.gpu.global.u32 %r7, [%rd9]; @%p1 st.release.gpu.global.u32 [%rd9], %r5;', None),
    soft_flag_relaxed=('@%p1 ld.relaxed.gpu.global.u32 %r7, [%rd9]; @%p1 st.release.gpu.global.u32 [%rd9], %r5;', 'loose count'),
)
for name, (body, right) in LOOSES.items():
    with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
        file.write(HEAD + ORDER.format(name=name, body=body.replace('{name}', name))); file.flush(); notes = set()
        for seed in range(2):
            mine = dict(numbers=np.zeros(4 * 1024, np.uint8), out=np.zeros(1024, np.uint8), count=np.zeros(4, np.uint8)); module = Module(file.name)
            module.run(name, 4, 64, [*mine], {n: fresh(b) for n, b in mine.items()}, races=True, reverse=seed == 1, seed=seed, jobs=1); notes |= {n for n in module.notes.split('\n') if n.startswith(('unordered', 'loose'))}
    fine = not notes if right is None else bool(notes) and all(right in n for n in notes); bad += not fine
    print(f'{"ok  " if fine else "FAIL"} loose: {name}: ' + (min(notes) if notes else 'in order'))

# The same for what the CPU or the network card did before it raised `count`: it wrote `numbers`, or read them if the case has `sent`. With `down` the flag isn't up yet.
SEE, TOUCH, TAKE = 'ld{}.global.u32 %r7, [%rd9];', 'ld.global.u32 %r9, [%rd3]; st.global.u32 [%rd3], %r9;', 'ld.acquire.sys.global.u32 %r7, [%rd9];'
HANDS = dict(
    card=(TAKE + TOUCH, None),
    card_gpu=(SEE.format('.acquire.gpu') + TOUCH, 'reads what the CPU or the card wrote before it raised count+0'),
    card_volatile=(SEE.format('.volatile') + TOUCH, 'reads'),
    card_fenced=(SEE.format('.volatile') + 'fence.acq_rel.sys;' + TOUCH, None),
    card_fenced_gpu=(SEE.format('.volatile') + 'fence.acq_rel.gpu;' + TOUCH, 'reads'),
    card_by_one=('@%p1 ' + TAKE + 'bar.sync 0;' + TOUCH, None),
    card_by_one_vote=('@%p1 ' + TAKE + 'shfl.sync.bfly.b32 %r8, %r7, 0, 31, 0xffffffff;' + TOUCH, 'reads'),
    card_too_early=(TOUCH + TAKE, 'reads'),
    card_down=(TAKE + TOUCH, 'reads'),
    card_untaken=(SEE.format('.volatile'), 'none took over'),
    card_sent=(TAKE + 'st.global.u32 [%rd3], %r5;', None),
    # A bell for the card. What comes before it has to be in order, however it was written.
    bell=('st.relaxed.sys.global.u32 [%rd3], %r5; bar.sync 0; @%p1 st.release.sys.global.u32 [%rd9], %r5;', None),
    bell_too_early=('bar.sync 0; @%p1 st.release.sys.global.u32 [%rd9], %r5; st.relaxed.sys.global.u32 [%rd3], %r5;', 'unsent numbers'),
    bell_no_barrier=('st.relaxed.sys.global.u32 [%rd3], %r5; @%p1 st.release.sys.global.u32 [%rd9], %r5;', 'unsent numbers'),
    card_sent_early=('st.global.u32 [%rd3], %r5;' + TAKE, 'writes what the CPU or the card read'),
    # Without an order, it's no bell.
    mute=('st.relaxed.sys.global.u32 [%rd3], %r5; bar.sync 0; @%p1 st.relaxed.sys.global.u32 [%rd9], %r5;', None),
    mute_gpu=('st.relaxed.sys.global.u32 [%rd3], %r5; bar.sync 0; @%p1 st.release.gpu.global.u32 [%rd9], %r5;', None),
)
for name, (body, right) in HANDS.items():
    with tempfile.NamedTemporaryFile('w', suffix='.ptx') as file:
        file.write(HEAD + ORDER.format(name=name, body=body)); file.flush(); module = Module(file.name)
        mine = {n: fresh(np.zeros(size, np.uint8)) for n, size in dict(numbers=4 * 1024, out=1024, count=4).items()}; at = lambda n: mine[n].ctypes.data
        LIB.px_outside((c.c_uint64 * 2)(at('count'), int('down' not in name)), 1, (c.c_uint64 * 6)(at('numbers'), 1024, int('sent' in name), 1, 0, 1), 1)
        module.run(name, 4, 64, [*mine], mine, races=True, jobs=1); notes = {n for n in module.notes.split('\n') if n.startswith(('unordered', 'unsent'))}
    rung = {n for n in module.notes.split('\n') if n.startswith('bell ')}; as_said = rung == ({'bell count+0'} if name.startswith('bell') else set())
    fine = as_said and (not notes if right is None else bool(notes) and any(right in n for n in notes)); bad += not fine
    print(f'{"ok  " if fine else "FAIL"} hand: {name}: ' + (min(notes) if notes else 'in order'))
print(f'{"FAIL" if bad else "PASS"}: {(all := len(CASES) + len(SCALES) + len(COUNTS) + len(LISTED) + len(TURNS) + len(PLACES) + len(SUMS) + len(STILLS) + len(GAPS) + len(ORDERS) + len(LOOSES) + len(HANDS)) - bad} of {all} cases'); sys.exit(bool(bad))
