#!/usr/bin/env python3
"""What did an update of ds41-fast change in its kernels? between.py OLD NEW [--all]

OLD and NEW are folders with the PTX that `original.sh` makes of two versions. Compares the text of each variant, apart from the
numbers of registers and labels and the names that nvcc makes from a file's checksum. So a kernel that is `same` computes the same.
One that has `changed` may do so too: it can have another order of instructions, or read a setting from another place. A variant
that got another parameter, such as the number of nodes, is `same` if one with the new name has its text.

It prints the kernels that crates have ported, with their crate (kernels/*/kernels.txt), and counts the others. --all prints those too."""
import collections, glob, os, re, subprocess, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')


def plain(text):
    """The text with registers, labels and made names numbered by where they first occur."""
    text = re.sub(r'//[^\n]*', '', text); seen = {}
    def number(it):
        kind = it[1] or it[2] or 'name'
        return seen.setdefault(it[0], f'{kind}{len(seen)}')
    return re.sub(r'\s+', ' ', re.sub(r'(%[a-z]+)\d+\b|(\$L_)\w+|\b_\w+', number, text))


def kernels(folder):
    """{demangled name: (module, plain text with that of the functions and tables it refers to)}"""
    out, made = {}, []
    for path in sorted(glob.glob(f'{folder}/*.ptx')):
        text = open(path).read(); bodies, tables = {}, {}
        for it in re.finditer(r'^[^\n]*\.(entry|func)\b', text, re.M):
            begin, end = text.find('\n{', it.start()), text.find(';', it.start())
            if begin < 0 or 0 <= end < begin: continue  # only declared here
            head = re.sub(r'\.func\s*\([^)]*\)', '.func ', text[it.start():begin])
            bodies[re.search(r'\.(?:entry|func)\s+([\w$]+)', head)[1]] = it[1], text[it.start():text.find('\n}', begin)]
        for it in re.finditer(r'^\.(?:visible |weak |extern |internal )*\.?(?:global|const)\b[^;=]*?([\w$]+)(?:\[\d*\])*\s*(?:=[^;]*)?;', text, re.M): tables[it[1]] = it[0]
        for name, (kind, body) in bodies.items():
            if kind != 'entry': continue
            reached, todo = [], [name]
            while todo:
                one = todo.pop()
                if one in reached: continue
                reached.append(one); own = bodies[one][1] if one in bodies else tables[one]
                todo += [word for word in dict.fromkeys(re.findall(r'[\w$]+', own)) if (word in bodies and bodies[word][0] == 'func') or word in tables]
            made.append((name, os.path.basename(path)[:-4], plain(' '.join(bodies[it][1] if it in bodies else tables[it] for it in reached))))
    names = subprocess.run(['c++filt'], input='\n'.join(it[0] for it in made), capture_output=True, text=True, check=True).stdout.splitlines()
    for (_, module, body), name in zip(made, names):
        name = re.sub(r'_INTERNAL_\w+::|\(anonymous namespace\)::|_GLOBAL__N_\w+::', '', name)
        out[module, name] = body
    return out


def short(name):
    """The kernel without its arguments and the names around it."""
    depth, end = 0, len(name)
    for i, c in enumerate(name):
        if c == '<': depth += 1
        elif c == '>': depth -= 1
        elif c == '(' and not depth and i and name[i - 1] != ' ': end = i; break
    head = name[:end]; base = head.split('<')[0]; return re.sub(r'^void ', '', head)[len(re.sub(r'^void ', '', base)) - len(re.split(r'::', base)[-1].removeprefix('void ')):]


def main():
    everything = '--all' in sys.argv; old, new = map(kernels, [it for it in sys.argv[1:] if it != '--all'])
    crates = {}
    for path in glob.glob(f'{ROOT}/kernels/*/kernels.txt'):
        for line in open(path):
            if line[0] != '#' and ' ported' in line: crates.setdefault(line.split()[1], path.split('/')[-2])
    states, count = collections.defaultdict(list), collections.Counter()
    short_old, short_new = ({}, {})
    for its, by in ((old, short_old), (new, short_new)):
        for (module, name), body in its.items(): by.setdefault(short(name), []).append(body)
    for name in sorted(set(short_old) - set(short_new)):
        again = [it for it in short_new if it not in short_old and it.split('<')[0] == name.split('<')[0] and sorted(short_new[it]) == sorted(short_old[name])]
        if again: short_new[name] = short_new.pop(again[0])
    for name in sorted(set(short_old) | set(short_new)):
        a, b = short_old.get(name), short_new.get(name); state = 'gone' if b is None else 'new' if a is None else 'same' if sorted(a) == sorted(b) else 'changed'
        crate = crates.get(name.split('<')[0]); count[crate is not None, state] += 1; states[state].append((crate, name))
    for state in 'changed', 'gone', 'new':
        for crate, name in sorted(states[state], key=lambda it: (it[0] or '~', it[1])):
            if crate or everything: print(f'{state:8}{crate or "-":12}{name}')
    for ported, what in ((True, 'of the kernels that are ported'), (False, 'of the others')):
        print(f'{what}: ' + ', '.join(f'{count[ported, it]} {it}' for it in ('same', 'changed', 'gone', 'new')))


if __name__ == '__main__': main()
