"""Finds kernels that the host can't launch, though they compile: launchable.py [FOLDER]

`#[kernel]` makes a typed launch for each kernel. For a domain of two dimensions it asks that each `DisjointSlice` names
an index space of two dimensions. `DisjointSlice<T>` has one, and the launch is then missing without a message, until
somebody calls it. `DisjointSlice<T, Grid>` is the same bytes. For a domain of three dimensions there is no launch.
"""
import pathlib, re, sys

folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[2] / 'kernels')
bad = good = 0
for path in sorted(folder.glob('*/src/**/*.rs')):
    text = path.read_text()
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
print(f'{good} kernels can be launched, {bad} not')
sys.exit(bad > 0)
