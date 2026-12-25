"""Tries `try_pack` of `mover-pack` with made-up packs: try_pack.py PROGRAM FOLDER [CASE...]

For each limit there is a matrix that just fits and one that just doesn't, and there are packs with which a mover wouldn't
start for another reason. A pack is a file with holes that takes a few hundred megabytes in FOLDER. RUN is put in front of
the program, as in `RUN="qemu-aarch64 -L sysroot"`.
"""
import hashlib, os, random, re, struct, subprocess, sys

PROGRAM, FOLDER = os.path.abspath(sys.argv[1]), sys.argv[2]
RUN, HERE = os.environ.get('RUN', '').split(), os.path.dirname(os.path.abspath(__file__))
HEADER, ENTRY, HYBRID, SCALE = 112, 232, 5, 3

class Pack:
    """The table of a pack, whose tensors can be changed."""
    def __init__(self, path):
        self.path, self.file = path, open(path, 'r+b')
        self.rank, count = struct.unpack_from('<I8xQ', self.file.read(HEADER), 12)
        table = self.file.read(ENTRY * count)
        self.table = {}
        for at in range(count):
            name, kind, _, dims, _, *shape, start, stored, logical, _ = struct.unpack_from('<128sIIII4QQQQ32s', table, ENTRY * at)
            self.table[name.rstrip(b'\0').decode()] = [HEADER + ENTRY * at, kind, shape[:dims], start, stored, logical]

    def field(self, name, at, form, value):
        self.file.seek(self.table[name][0] + at); self.file.write(struct.pack(form, value))

    def zeros(self):
        """Checksums for tensors that are all zeros. That of coded scales is taken of the scales."""
        sums = {}
        for name, (_, _, _, _, _, logical) in self.table.items():
            if logical not in sums:
                sha, block = hashlib.sha256(), bytes(1 << 20)
                for _ in range(logical >> 20): sha.update(block)
                sha.update(bytes(logical & (1 << 20) - 1)); sums[logical] = sha.digest()
            self.field(name, 200, '32s', sums[logical])

    def put(self, name, data):
        _, _, _, start, stored, _ = self.table[name]
        assert len(data) == stored, name
        self.file.seek(start); self.file.write(data); self.field(name, 200, '32s', hashlib.sha256(data).digest())

    def matrix(self, name, tiles, rows=None, columns=None, others=False):
        """Writes a matrix. `tiles` has for some tiles of eight rows how many words of extra exponents they need, and
        what is over: one number more, which takes a word of its own. The rows and columns are those that a rank packs.
        With `others`, those of the other ranks can't be packed."""
        _, _, (all_rows, all_columns), *_ = self.table[name + '.weight']
        rows, columns = rows or range(all_rows), columns or range(all_columns)
        wide, often, extra = len(columns), *(bytes(n & 0x87 | codes[n >> 3 & 15] << 3 for n in range(256))
                                             for codes in ([0, 1, 2] * 5 + [0], [*range(3, 16), 3, 4, 5]))
        numbers = random.Random(name)
        its = bytearray(numbers.randbytes(len(rows) * wide).translate(often))
        pairs = wide // 128
        parts = [(pairs * at // 4 * 128, wide if at == 3 else pairs * (at + 1) // 4 * 128) for at in range(4)]
        for tile, (words, over) in tiles.items():
            left = words * 8 + over
            for start, end in parts:
                for row in range(8):
                    count = min(left, end - start); left -= count
                    at = (tile * 8 + row) * wide + start
                    its[at:at + count] = numbers.randbytes(count).translate(extra)
            assert not left, name
        if (len(rows), wide) != (all_rows, all_columns):
            whole = bytearray(numbers.randbytes(all_rows * all_columns) if others else all_rows * all_columns)
            for at, row in enumerate(rows):
                to = row * all_columns + columns.start
                whole[to:to + wide] = its[at * wide:(at + 1) * wide]
            its = whole
        self.put(name + '.weight', bytes(its))

def made():
    path = f'{FOLDER}/rank{RANK}.ds41'
    if os.path.exists(path): os.remove(path)
    subprocess.run([sys.executable, f'{HERE}/trace/fake_pack.py', path, str(RANK)], check=True, stdout=subprocess.DEVNULL)
    return Pack(path)

def tried(*given):
    run = subprocess.run([*RUN, PROGRAM, *given], capture_output=True, text=True)
    lines = run.stdout.splitlines()
    assert not run.stderr and lines[-1] in ('YES', 'NO') and run.returncode == (lines[-1] == 'NO'), (run, lines[-5:])
    return lines[-1], lines

def matrices(lines):
    """The words, the limit and the verdict of each matrix."""
    line = re.compile(r'((?:layers|mtp)\.\S+) +([\d.]+) % +(\d+) +(any|\d+)  (.*)')
    return {found[1]: (float(found[2]), int(found[3]), found[4], found[5]) for found in map(line.fullmatch, lines) if found}

RANK = 2
OWN, HEADS = range(RANK * 2048, RANK * 2048 + 2048), range(RANK * 8192, RANK * 8192 + 8192)

def limits(over):
    """A matrix at each limit, or one number over it. Those without a limit have as many extra exponents as there can be."""
    pack = made(); pack.zeros()
    pack.matrix('layers.2.attn.indexer.wq_b', {7: (1280, 0)})
    pack.matrix('layers.5.ffn.shared_experts.w2', {0: (576, 0)})
    # 5120 x 576 numbers with 2880 scales. Packed they have 2,225,664 bytes and the extra exponents, whose words go up
    # to a multiple of 256 bytes. With 152,000 words these are 95.99 %, and with one more just 96.
    pack.matrix('layers.6.ffn.shared_experts.w2', {tile: (237 + (tile < 320), over and tile == 639) for tile in range(640)})
    pack.matrix('mtp.0.attn.wq_b', {1023: (1280, 0)}, rows=HEADS, others=True)
    pack.matrix('mtp.1.attn.wo_a', {255: (1600, over)}, rows=OWN, others=True)
    pack.matrix('layers.9.attn.wo_b', {100: (2048, 0)}, columns=OWN, others=True)
    pack.matrix('mtp.1.ffn.shared_experts.w2', {639: (576, 0)})
    pack.file.close()
    said, lines = tried(FOLDER)
    found, want = matrices(lines), {
        'layers.2.attn.indexer.wq_b': (1280, 'any'), 'layers.5.ffn.shared_experts.w2': (576, 'any'),
        'layers.6.ffn.shared_experts.w2': (238, 'any'), 'mtp.0.attn.wq_b': (1280, 'any'),
        'mtp.1.attn.wo_a': (1600 + over, '1600'), 'layers.9.attn.wo_b': (2048, 'any'),
        'mtp.1.ffn.shared_experts.w2': (576, 'any')}
    for name, (words, limit) in want.items(): assert found[name][1:3] == (words, limit), (name, found[name])
    wrong = {name for name, it in found.items() if it[3] != 'fits'}
    assert wrong == ({'layers.6.ffn.shared_experts.w2', 'mtp.1.attn.wo_a'} if over else set()), wrong
    assert len(found) == 2 * 40 + 8 + 3 * 4 and said == ('NO' if over else 'YES') and 'all checksums are right' in lines[0]
    assert all(it[1:] == (0, limit, 'fits') for name, it in found.items() if name not in want for limit in [it[2]])
    share = 'packed it still has 2833920' if over else 'fits'
    assert share in found['layers.6.ffn.shared_experts.w2'][3], found['layers.6.ffn.shared_experts.w2']
    return f'{len(found)} matrices, {len(wrong)} of them don\'t fit'

def just_fit(): return limits(0)
def just_too_much(): return limits(1)

def like_noise():
    """Matrices with all exponents equally often can't be packed at all."""
    pack = made(); name = 'layers.39.attn.wo_b'
    pack.put(name + '.weight', random.Random(1).randbytes(5120 * 8192)); pack.file.close()
    said, lines = tried('--no-sums', FOLDER)
    share, words, _, why = matrices(lines)[name]
    assert said == 'NO' and share > 110 and words > 1600 and 'packed it still has' in why, (share, words, why)
    return why

def plain_scales(some):
    """Scales of the experts that aren't coded: of all of them, or of one."""
    pack = made()
    for name, (_, kind, _, _, _, logical) in pack.table.items():
        if name.startswith('layers.') and '.experts.' in name and kind == HYBRID and (not some or '.7.ffn.experts.5.w1.' in name):
            pack.field(name, 128, '<I', SCALE); pack.field(name, 184, '<Q', logical)
    pack.file.close(); return tried('--no-sums', FOLDER)

def all_scales_plain():
    said, lines = plain_scales(False)
    why = [line for line in lines if '14336' in line]
    assert said == 'NO' and len(why) == 1 and 'in 40 layers: DOES NOT FIT' in why[0], lines[-5:]
    assert all(it[3] == 'fits' for it in matrices(lines).values())
    return why[0]

def refused(change, why, sums=False):
    pack = made(); change(pack); pack.file.close()
    said, lines = tried(*([] if sums else ['--no-sums']), FOLDER)
    assert said == 'NO' and any(why in line for line in lines), lines[-5:]
    return next(line for line in lines if why in line)

def one_scale_plain():
    said, lines = plain_scales(True)
    assert said == 'NO' and 'bad scale encodings for `layers.7.ffn.experts.`' in lines[-3], lines[-5:]
    return lines[-3]

def gates_of_a_real_pack(over=0):
    """The gates of ds41-fast's converter: 512 rows, and 1 in the made-up packs. Both are right."""
    pack = made(); gates = [name for name in pack.table if name.endswith('.wgate.weight')]
    for name in gates:
        for at, value in (144, 512), (184, 512 * 10240), (192, 512 * 10240): pack.field(name, at, '<Q', value)
    pack.matrix('mtp.1.attn.wo_a', {255: (1600, over)}, rows=OWN, others=True); pack.file.close()
    said, lines = tried('--no-sums', FOLDER)
    assert said == ('NO' if over else 'YES') and len(gates) == 3 and len(matrices(lines)) == 100, lines[-5:]
    assert any(line.startswith('closest to their limit of words: mtp.1.attn.wo_a') for line in lines), lines[-5:]
    assert f'{over} of 100 matrices don\'t fit' in lines[-3], lines[-5:]
    return lines[-3]

def gates_and_a_matrix(): return gates_of_a_real_pack(1)

def another_gate():
    def change(pack):
        name = next(name for name in pack.table if name.endswith('.wgate.weight'))
        for at, value in (144, 511), (184, 511 * 10240), (192, 511 * 10240): pack.field(name, at, '<Q', value)
    return refused(change, 'invalid compressor gate')

def another_type():
    return refused(lambda pack: (pack.field('norm.weight', 128, '<I', 0), pack.field('norm.weight', 144, '<Q', 2560)),
                   '`norm.weight` is F32 of [2560]')

def one_missing():
    return refused(lambda pack: pack.field('mtp.2.norm.weight', 0, '4s', b'mtp3'), 'there is no `mtp.2.norm.weight` in the pack')

def small_weights_of_the_engram():
    def change(pack):
        for part in 'q', 'k':  # 2 ** -80 * 1.0078125, twice
            pack.put(f'layers.14.engram.{part}_weight', struct.pack('<H', 47 << 7 | 1) * 20480)
    return refused(change, "20480 products of the weights of `layers.14.engram` don't fit a float")

def wrong_checksum():
    def change(pack):
        pack.zeros(); at = pack.table['layers.20.attn.wq_a.weight'][3]
        pack.file.seek(at + 12345); pack.file.write(b'\1')
    return refused(change, 'the checksum of `layers.20.attn.wq_a.weight` is wrong', sums=True)

def of_another_rank():
    pack = made(); pack.file.close(); other = f'{FOLDER}/rank{RANK + 1}.ds41'
    os.rename(pack.path, other); said, lines = tried('--no-sums', other); os.remove(other)
    assert said == 'NO' and f'rank{RANK + 1}.ds41 is the pack of rank {RANK}' in lines[0], lines
    return lines[0]

def cut_off():
    return refused(lambda pack: pack.file.truncate(60_000_000_000), 'the file ends after 60000000000 of')

def nothing_there():
    said, lines = tried(f'{FOLDER}/none'); assert said == 'NO' and 'open: No such file' in lines[0], lines
    said, more = tried('/proc/self/fd'); assert said == 'NO' and 'has no rank0.ds41' in more[0], more
    said, usage = tried(); assert said == 'NO', usage
    return lines[0]

CASES = [just_fit, just_too_much, gates_of_a_real_pack, gates_and_a_matrix, like_noise, all_scales_plain, one_scale_plain,
         another_type, another_gate, one_missing,
         small_weights_of_the_engram, wrong_checksum, of_another_rank, cut_off, nothing_there]
wrong = 0
for case in CASES:
    if sys.argv[3:] and case.__name__ not in sys.argv[3:]: continue
    try: print(f'ok   {case.__name__}: {case()}', flush=True)
    except AssertionError as why: wrong += 1; print(f'BAD  {case.__name__}: {why}', flush=True)
if os.path.exists(f'{FOLDER}/rank{RANK}.ds41'): os.remove(f'{FOLDER}/rank{RANK}.ds41')
print('PASS' if not wrong else f'{wrong} are wrong'); sys.exit(wrong > 0)
