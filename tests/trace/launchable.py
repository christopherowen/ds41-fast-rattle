"""Finds kernels that the host can't launch, though they compile: launchable.py [FOLDER]

`#[kernel]` makes a typed launch for each kernel. For a domain of two dimensions it asks that each `DisjointSlice` names
an index space of two dimensions. `DisjointSlice<T>` has one, and the launch is then missing without a message, until
somebody calls it. `DisjointSlice<T, Grid>` is the same bytes. For a domain of three dimensions there is no launch.

A kernel that a macro makes inside of a `cuda_module` has none either, since that sees only the call of the macro. The
macro has to make the whole module.

Two crates may not have kernels of the same name either: the mover has both, and then it can't be linked. The same goes
for functions with `#[device]` that have no parameters in angle brackets.

Every launch of the mover has to go through the method that checks its contract. So the mover's sources may name nothing
that launches a kernel without it, or that changes the grid or the arguments of a launch in a graph.
"""
import collections, pathlib, re, sys

def block(text, start):
    """From the first brace after `start` to the one that closes it."""
    first = text.index('{', start)
    depth = 0
    for at in range(first, len(text)):
        depth += {'{': 1, '}': -1}.get(text[at], 0)
        if not depth: return first, at
    return first, len(text)

folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[2] / 'kernels')
bad = good = 0
crates = collections.defaultdict(set)
for path in sorted(folder.glob('*/src/**/*.rs')):
    text = path.read_text()
    makers = {m[1]: block(text, m.start()) for m in re.finditer(r'macro_rules!\s*(\w+)', text)}
    makers = {name for name, (a, b) in makers.items() if '#[kernel' in text[a:b] and 'cuda_module]' not in text[a:b]}
    for module in re.finditer(r'#\[cuda_module\]\s*(?:pub )?mod \w+', text):
        a, b = block(text, module.end())
        for call in re.finditer(r'\b(\w+)!\s*[({]', text[a:b]):
            if call[1] in makers:
                print(f'{path.relative_to(folder)}:{text.count(chr(10), 0, a + call.start()) + 1}: {call[1]}! makes '
                      'kernels inside of a cuda_module')
                bad += 1
    for contract in re.finditer(r'launch_contract\(\s*domain = (\d|\$\w+)', text):
        kernel = re.search(r'fn (\$?\w+)\s*(?:<[^>]*>)?\s*\((.*?)\)\s*\{', text[contract.start():], re.S)
        if not kernel: continue
        plain = re.search(r'DisjointSlice<\s*[\w$]+\s*>', kernel[2])
        if contract[1] == '3' or contract[1] != '1' and plain:
            line = text.count('\n', 0, contract.start()) + 1
            print(f'{path.relative_to(folder)}:{line}: {kernel[1]} has domain {contract[1]}'
                  + (f' and {plain[0]}' if plain else ''))
            bad += 1
        else: good += 1
    crate = path.relative_to(folder).parts[0]
    # A module that a macro makes has the name of its kernel.
    inside = r'(?:[^\[\]]|\[[^\[\]]*\])*'
    between = rf'(?:(?:#\[{inside}\]|//[^\n]*)\s*)*'
    for name in (re.findall(rf'#\[kernel\b{inside}\]\s*{between}pub (?:unsafe )?fn (\w+)', text)
                 + re.findall(r'^    (\w+) = (?:\w+::)*\1,$', text, re.M)):
        crates[f'{name} is a kernel'].add(crate)
    for name in re.findall(rf'#\[device\]\s*{between}(?:pub(?:\([^)]*\))? )?(?:unsafe )?fn (\w+)\(', text):
        crates[f'{name} is a device function'].add(crate)
for name, both in sorted(crates.items()):
    if len(both) > 1:
        print(f'{name} of {" and ".join(sorted(both))}')
        bad += 1
print(f'{good} kernels can be launched, {bad} not')
AROUND = r'\w+_unchecked\(|launch_kernel|cuLaunch\w*|cuGraph(?:Exec)?(?:KernelNode|NodeSet|Update|Add)\w*'
ways = 0
for path in sorted(folder.parent.glob('mover*/src/**/*.rs')):
    # driver.rs asks whether the driver has the functions that cuda-core calls. It has them as text.
    for at, line in enumerate(re.sub(r'c"\w+"', '', path.read_text()).splitlines(), 1):
        if found := re.search(AROUND, re.sub(r'//.*', '', line)):
            print(f'{path.relative_to(folder.parent)}:{at}: {found[0]} goes round the contracts')
            ways += 1
print(f'{ways} ways round the contracts in the mover')
bad += ways
sys.exit(bad > 0)
