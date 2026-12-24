"""Finds numbers that every byte test of a kernel leaves at 0: zeros.py [CRATE...]

A kernel that forgets to add its first row, or multiplies by the wrong thing for its rank, passes such tests. The mover
gives those numbers as ranks 1 to 3. Prints the parameter, and in how many cases it was 0. Needs no PTX.
"""
import glob, importlib, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = f'{HERE}/../../kernels'
# What says where something starts, or who reads it.
PLACES = re.compile(r'(^|_)(rank|own|first|from|start|at|offset|begin|base|lead|part)(_|$)')

def names(crate):
    """The parameters of each kernel, as `#[kernel]` functions or the calls of the macros that make them have them."""
    found = {}
    for path in glob.glob(f'{KERNELS}/{crate}/src/**/*.rs', recursive=True):
        text = re.sub(r'//[^\n]*', '', open(path).read())
        for m in re.finditer(r'\bfn (\w+)\s*(?:<[^>]*>)?\s*\(', text):
            depth, at = 1, m.end()
            while depth and at < len(text): depth += {'(': 1, ')': -1}.get(text[at], 0); at += 1
            found.setdefault(m[1], re.findall(r'(?:^|,)\s*(?:mut )?(\w+)\s*:', re.sub(r'<[^<>]*>|\[[^\[\]]*\]', '', text[m.end():at - 1])))
    return found

def main():
    import ptx
    bad = 0
    for crate in sys.argv[1:] or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{KERNELS}/*/kernels.txt')):
        if not os.path.exists(f'{HERE}/{crate}.py'): continue
        for name in [k for k, m in sys.modules.items() if m is not ptx and os.path.dirname(getattr(m, '__file__', '') or '') == HERE and k != '__main__']:
            del sys.modules[name]
        ptx.TESTS.clear()
        importlib.import_module(crate)
        known, seen = names(crate), {}
        for test, (_, make, how) in ptx.TESTS.items():
            for case in how.get('cases', ({},)):
                made = make(np.random.default_rng(0), **case)
                for call in made[2] if isinstance(made[2], (list, tuple)) else [made[2]]:
                    for i, it in enumerate(call.args):
                        if isinstance(it, (int, np.integer)) and not isinstance(it, bool):
                            seen.setdefault((call.name.split('<')[0], i), []).append(int(it))
        for (kernel, i), values in sorted(seen.items()):
            of = known.get(kernel) or known.get(re.sub(r'_\d+\w*$', '', kernel))
            what = of[i] if of and i < len(of) else f'number {i}'
            if any(values) or of and i < len(of) and not PLACES.search(what): continue
            bad += 1
            print(f'{crate}: {kernel}: {what} is 0 in all {len(values)} cases')
    print(f'{bad} numbers are 0 in every test')

if __name__ == '__main__':
    sys.argv, arguments = sys.argv[:1], sys.argv[1:]
    sys.argv += arguments
    main()
