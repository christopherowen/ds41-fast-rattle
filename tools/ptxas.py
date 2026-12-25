"""Whether the kernels in a program were assembled by the `ptxas` that ours were checked with: ptxas.py PROGRAM...

`tools/mover-arm64.sh` runs it on what it made. It asks the machine code, which names its assembler, and not the toolkit
that is installed: cuda-oxide may find another one, or cargo may take a crate from a build before.
"""
import re, struct, sys

VERSION = '13.5.79'
WHY = f"""The Sparks' programs need ptxas {VERSION}. Two things in the kernels are right with it, and nobody has looked with another:
- Shared memory starts at 1024. The 16 kernels that copy boxes of a tensor map (`up_*` and `mapped_*` of prefill, `up_mapped`
  and `down_mapped` of moe) need a multiple of 1024 there, or they give wrong numbers without a word. They ask for it, and
  `tests/ptx/boxes.py` shows in the machine code whether they got it.
- It chooses which products and sums become one instruction, and that changes the last bits (tests/ptx/pairs.py).
Put {VERSION} into the toolkit's folder, or name it in CUDA_OXIDE_PTXAS. For a new version, check both and change VERSION here."""
CUBIN = 0x200


def crates(data):
    """For each crate in a program: its name, and its device code as [(kind, bytes)]."""
    at = data.find(b'OXIDEART')
    while at >= 0:
        version, header, total, name, target, payloads = struct.unpack_from('<2HI3H', data, at + 8)
        blob = data[at:at + total]
        if version not in (1, 2) or header != 32 or len(blob) != total:
            at = data.find(b'OXIDEART', at + 8)
            continue
        parts = [struct.unpack_from('<2H2I', blob, 32 + name + target + 24 * i) for i in range(payloads)]
        yield blob[32:32 + name].decode(), [(kind, blob[start:start + length]) for kind, _, start, length in parts]
        at = data.find(b'OXIDEART', at + total)


def wrong(path):
    """What isn't right in a program, as lines."""
    found = list(crates(open(path, 'rb').read()))
    if not found: return [f'{path} has no kernels']
    lines = []
    for name, parts in found:
        if [kind for kind, _ in parts] != [CUBIN]:
            lines.append(f'{path}: {name} holds something else than machine code, which the driver would assemble')
        for made in (image for kind, image in parts if kind == CUBIN):
            by = {hit.decode() for hit in re.findall(rb'Cuda compilation tools, release [\d.]+, V([\d.]+)', made)}
            if by != {VERSION}: lines.append(f'{path}: {name} was assembled by ptxas {" and ".join(sorted(by)) or "of no known version"}')
    if not lines: print(f'{path}: {len(found)} crates, assembled by ptxas {VERSION}')
    return lines


if __name__ == '__main__':
    lines = [line for path in sys.argv[1:] for line in wrong(path)]
    if lines or len(sys.argv) < 2: sys.exit('error: ' + '\n'.join(lines + [WHY]))
