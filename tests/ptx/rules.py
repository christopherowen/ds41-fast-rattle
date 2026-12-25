"""Tests what `ptx.py` says of three kinds of small kernels in PTX: those that are launched while the one before still runs, those
whose lanes don't agree on the scales of a matrix product, and those that count on where their arrays lie in shared memory."""
import contextlib, io, sys, tempfile

import numpy as np

from inputs import tensor_map
from ptx import LIB, Call, Module, Pair, fixed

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
PLACES = [('apart', None, ()), ('both', 'the Rust kernel races', ()), ('box_128', OTHER, (128, 128)), ('box_512', OTHER, (128, 128)), ('box_1024', None, (128, 128)),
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
print(f'{"FAIL" if bad else "PASS"}: {(all := len(CASES) + len(SCALES) + len(PLACES)) - bad} of {all} cases'); sys.exit(bool(bad))
