#!/usr/bin/env python3
"""What keeps a launch with too few blocks from leaving work out: rounds.py CRATE... [--write], beside ptx.py.

Many kernels of ds41-fast ask how many blocks were launched (`gridDim`), and go round until all rows are done. So ds41-fast
may launch them with a limit, such as 96 blocks. A port that does its rows once and gets the same limit leaves the others as
they were, and neither the traces nor a test with enough blocks shows it. So for each kernel of ds41-fast that reads the
number of blocks, this looks up what ours does, by the pairs of the byte tests:

  round     ours asks for the number of blocks too. That it also goes round is what one_block.py tries.
  contract  ours doesn't, and its launch is refused with too few blocks: `requires` names the grid, or `writes_all_elems`
            has the launcher compare the length with the grid
  other     neither, for a reason that is in REASONS

`kernels/rounds.txt` has the result, and `--write` makes it anew for the crates that are named. Without it, a line that isn't
as in the file is an error, and so is a kernel for which there is no answer. CPP and RUST are as for ptx.py."""
import glob, importlib, os, re, sys
import numpy as np
import ptx

REASONS = [
    (r'wait_|end_after_wait', 'one block does it all'),
    (r'(last_layers|up_tiles|down_tiles)(_|$)|down(_64)?(_coded|_two)?$', 'blocks take their work from a counter'),
    (r'forget', 'one block for each slot'),
]
HERE = os.path.dirname(os.path.abspath(__file__)); TABLE = f'{HERE}/../../kernels/rounds.txt'
HEAD = '# CRATE | KERNEL OF ds41-fast THAT READS THE NUMBER OF BLOCKS | OURS: WHAT KEEPS TOO FEW BLOCKS FROM LEAVING WORK OUT. Made by tests/ptx/rounds.py\n'

def kernels(crate):
    """For each kernel in the sources that a macro doesn't make: the names of its parameters, and what its contract says of the grid."""
    found = {}
    for path in glob.glob(f'{HERE}/../../kernels/{crate}/src/**/*.rs', recursive=True):
        with open(path) as file: text = re.sub(r'\s*//.*', '', file.read())
        starts = [it.start() for it in re.finditer(r'#\[kernel\b', text)] + [len(text)]
        for start, end in zip(starts, starts[1:]):
            name = re.search(r'pub (?:unsafe )?fn (\w+)(?:<[^(]*>)?\(([^{]*?)\) \{', text[start:end])
            if not name: continue
            above = re.sub(r'\s+', ' ', text[start:start + name.start()]); it = re.search(r'requires = \((.*?),? ?\)\)\]', above)
            found[name[1]] = re.findall(r'(\w+): ', name[2]), [part.strip() for part in it[1].split(',') if 'grid.' in part] if it else []
            if 'writes_all_elems(' in above: found[name[1]][1].append(re.search(r'writes_all_elems\(\w+\)', above)[0])
    return found

def table(crate):
    ptx.TESTS.clear(); importlib.import_module(crate)
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); cuda = {}; asks = {}; pairs = {}; said = {name: ', '.join(it) for name, (_, it) in kernels(crate).items() if it}
    def grid(module, name):
        if (key := (id(module), name)) not in asks: asks[key] = '%nctaid' in module.alone(name)
        return asks[key]
    for part, make, how in ptx.TESTS.values():
        if part not in cuda: cuda[part] = ptx.Module(f'{os.environ["CPP"]}/{part}.ptx')
        for sizes in how.get('cases', ({},)):
            _, theirs, ours, *_ = make(np.random.default_rng(0), **sizes)
            theirs, ours = ([it] if isinstance(it, ptx.Call) else it for it in (theirs, ours))
            for it in theirs:
                if not grid(cuda[part], it.name): continue
                short = re.search(r'(\w+)(<|\(|$)', re.sub(r'^(void )?(\w+::)*', '', it.name))[1]
                pairs.setdefault(short, {}).update({our.name.split('<')[0].split('::')[-1]: grid(rust, our.name) for our in ours})
    for theirs, ours in sorted(pairs.items()):
        answers = {}
        for name, reads in sorted(ours.items()):
            reason = next((text for pattern, text in REASONS if re.match(pattern, name)), None)
            what = 'round' if reads else f'contract {said[name]}' if name in said else f'other: {reason}' if reason else 'NOTHING'
            answers.setdefault(what, []).append(name)
        yield f'{crate} | {theirs} | ' + '; '.join(f'{", ".join(names)}: {what}' for what, names in sorted(answers.items())) + '\n'

def main():
    crates = [it for it in sys.argv[1:] if it != '--write']; write = '--write' in sys.argv; sys.argv = sys.argv[:1]
    with open(TABLE, 'a+') as file: file.seek(0); old = file.readlines()[1:]
    bad = 0
    for crate in crates:
        new = list(table(crate)); was = [it for it in old if it.startswith(crate + ' |')]
        for line in new:
            if 'NOTHING' in line: bad += 1; print('no answer:', line, end='')
        if write: old = sorted([it for it in old if it not in was] + new)
        else:
            for line in sorted(set(new) ^ set(was)): bad += 1; print('new:' if line in new else 'only in the file:', line, end='')
        print(f'{crate}: {len(new)} kernels of ds41-fast that read the number of blocks')
    if write:
        with open(TABLE, 'w') as file: file.writelines([HEAD, *old])
    print(f'{bad} bad'); return bad != 0

if __name__ == '__main__': sys.exit(main())
