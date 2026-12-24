"""Whether two builds of a program have the same kernels in them: same.py PROGRAM OTHER

It takes the PTX out of the section `.oxart` of both, crate by crate, and compares the text of each function. The
compiler makes some names out of numbers for a crate, which differ between builds. Here they are counted instead.
"""
import re, struct, sys

def section(path, name=b'.oxart'):
    data = open(path, 'rb').read()
    at, = struct.unpack_from('<Q', data, 40)
    size, count, names = struct.unpack_from('<3H', data, 58)
    parts = [struct.unpack_from('<2I4Q', data, at + size * i) for i in range(count)]
    text = parts[names][4]
    for label, _, _, _, start, length in parts:
        if data[text + label:text + label + len(name) + 1] == name + b'\0':
            return data[start:start + length]
    sys.exit(f'{path} has no kernels')

def crates(path):
    """The PTX of each crate."""
    left, found = section(path), {}
    while left.startswith(b'OXIDEART'):
        length, name = struct.unpack_from('<IH', left, 12)
        blob, left = left[:length], left[length:].lstrip(b'\0')
        start = blob.index(b'.version ')
        end = blob.find(b'\0', start)
        text = blob[start:end if end > 0 else None]
        # The name of the first kernel may follow at once.
        text = text[:text.rindex(b'\n') + 1].decode()
        number = {}
        count = lambda made: f'made_{number.setdefault(made[0], len(number))}'
        text = re.sub(r'\b(?:__shared_mem_|__dynamic_smem_|__device_global_|_R)\w+', count, text)
        found[blob[32:32 + name].decode()] = text
    return found

def functions(text):
    """The parts of a text, each with its name."""
    parts = re.split(r'^(?=(?:\.visible |\.weak |\.extern )?\.(?:entry|func|global|const)\b)', text, flags=re.M)
    named = {}
    for i, part in enumerate(parts):
        name = re.search(r'\.(?:entry|func(?: \(.*?\))?)\s+([\w$]+)', part)
        named[name[1] if name else f'part {i}'] = part.strip()
    return named

one, other = map(crates, sys.argv[1:3])
wrong = set(one) ^ set(other)
if wrong: print('only in one of them:', *sorted(wrong))
kernels = 0
for crate in sorted(set(one) & set(other)):
    a, b = functions(one[crate]), functions(other[crate])
    differ = sorted(name for name in set(a) | set(b) if a.get(name) != b.get(name))
    entries = one[crate].count('.entry ')
    kernels += entries
    print(f'{crate}: {entries} kernels, {len(a)} parts, {len(differ)} differ', *differ[:8])
    wrong |= set(differ)
print(f'{kernels} kernels, ' + ('some differ' if wrong else 'all the same'))
sys.exit(bool(wrong))
