"""put_original.py FILE SOURCES: writes FILE with code of the original in it, so that a comparison runs that code itself.

A line `//@ NAME | START` stands for the item that begins with the line that begins with START in SOURCES/NAME, up to
the first `}` at the left. A line `//@ NAME | START | FIRST | PAST` stands for the lines in that item from the first one
that begins with FIRST, whatever its indent, to before the next one that begins with PAST. Without PAST it goes to the
end of the item, without its `}`.
"""
import sys
from pathlib import Path


def cut(sources, name, start, first=None, past=None):
    lines = (Path(sources) / name).read_text().split('\n')
    at = next(at for at, line in enumerate(lines) if line.startswith(start))
    end = at if lines[at].endswith((';', '}')) else lines.index('}', at)
    if first is None:
        return lines[at:end + 1]
    begin = next(n for n in range(at, end) if lines[n].strip().startswith(first))
    if past is not None:
        end = next(n for n in range(begin + 1, end) if lines[n].strip().startswith(past))
    return lines[begin:end]


if __name__ == '__main__':
    out = []
    for line in Path(sys.argv[1]).read_text().split('\n'):
        parts = line.strip()
        if parts.startswith('//@'):
            out += cut(sys.argv[2], *(part.strip() for part in parts[3:].split(' | ')))
        else:
            out.append(line)
    print('\n'.join(out))
