"""Tests what `Pair.once` says of a kernel that is launched while the one before still runs, with small kernels in PTX."""
import sys, tempfile

import numpy as np

from ptx import Call, Module, Pair, fixed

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
print(f'{"FAIL" if bad else "PASS"}: {len(CASES) - bad} of {len(CASES)} cases'); sys.exit(bool(bad))
