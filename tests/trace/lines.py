"""Which lines of ds41-fast's runtime a default launch runs: lines.py ORIG GCOV_JSON > default_lines.txt

    build.sh ORIG OBJ OUT             with MORE=--coverage, and folders of its own
    run.sh OUT OBJ PACK TRACE         leaves OBJ/runtime.gcda
    gcov --json-format --stdout OBJ/runtime.gcno | python3 lines.py ORIG - > default_lines.txt

For each function of `src/runtime` from 20 on it lists the lines that ran, as ranges, and how many of its lines that are
code did. Lines that aren't code are part of a range. What runs only when something fails is not there, since nothing
does. What runs only while ds41-fast starts and tries itself out is there too.
"""
import collections, json, os, re, sys

HEAD = re.compile(r'^(?!\s|//|#|\}|using|namespace|struct|class|enum|return|extern)(?:[\w:<>&*\s,\[\]]+?[\s&*])'
                  r'((?:\w+::)?~?\w+)\s*\(')

def functions(path):
    """The name, the first and the last line of each function that starts at the edge."""
    lines = open(path, errors='replace').read().split('\n')
    at = 0
    while at < len(lines):
        m = HEAD.match(lines[at])
        # Its end is a brace at the edge. A declaration has none before the next line that starts there.
        edge = (i for i in range(at + 1, len(lines)) if re.match(r'(?![){#]|//)\S', lines[i]))
        end = next(edge, len(lines) - 1) if m else at
        if m and lines[end].startswith('}'): yield m[1].split('::')[-1], at + 1, end + 1
        elif m and lines[at].rstrip().endswith('}'): yield m[1].split('::')[-1], at + 1, at + 1
        at = max(end, at + 1)

def ranges(lines, code):
    """`lines` as ranges, with gaps only where code didn't run."""
    found = []
    for line in sorted(lines):
        if found and not any(l in code for l in range(found[-1][1] + 1, line)): found[-1][1] = line
        else: found.append([line, line])
    return ' '.join(f'{a}-{b}' if a < b else str(a) for a, b in found)

def main():
    runtime = sys.argv[1] + '/src/runtime/'
    ran = collections.defaultdict(collections.Counter)
    for text in sys.stdin if sys.argv[2] == '-' else open(sys.argv[2]):
        for file in json.loads(text)['files'] if text.strip() else []:
            m = re.search(r'src/runtime/([23]\w+\.cuh)$', file['file'])
            for line in file['lines'] if m else []: ran[m[1]][line['line_number']] += line['count']
    print(__doc__.split('\n\n')[2], end='')
    for name in sorted(ran):
        code, lines = ran[name].keys(), {line for line, count in ran[name].items() if count}
        print(f'\n{name}: {len(lines)} of {len(code)}')
        never = []
        for title, start, end in functions(runtime + name):
            all_code = sum(start <= line <= end for line in code)
            mine = {line for line in lines if start <= line <= end}
            if mine: print(f'  {title} {start}-{end}: {len(mine)} of {all_code}: {ranges(mine, code)}')
            elif all_code: never.append(title)
        if never: print('  never: ' + ' '.join(never))

main()
