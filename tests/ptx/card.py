#!/usr/bin/env python3
"""Does the launches that `record.py` wrote down on this computer's GPU, and compares what both sides write.

    tests/ptx/card.py LIBRARY MOVER RECORDED... [--only PART-OF-A-NAME] [--without PART-OF-A-NAME] [--names NAME,...] [--all]

LIBRARY is `libds41_fast.so`, and MOVER the mover, or one of the programs with its kernels. So the machine code is that of the real
programs, and not made again from PTX. RECORDED is OUT of `record.py`, without an ending. Needs `cuobjdump`, and nothing else beside
Python and the driver. It uses the GPU: nothing else may be measured there meanwhile.

The tests in `tests/ptx` compare the same launches with an interpreter. This shows what that can't: what a GPU makes of both. Tests with
tensor maps are left out: theirs are made for the interpreter, and a GPU wants its own."""
import argparse, collections, ctypes as c, glob, json, os, re, struct, subprocess, sys, tempfile

CUBIN = 0x200
MOST_SHARED = 8     # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
PAST = 256          # bytes after each buffer that have to stay as they are
MAP = struct.pack('<Q', 0x74656E736F72)
driver = c.CDLL('libcuda.so.1')


def check(status, what):
    if status:
        text = c.c_char_p(); driver.cuGetErrorName(status, c.byref(text)); raise SystemExit(f'{(text.value or b"").decode()} ({status}): {what}')


def kernels_in(cubin):
    """The kernels of a cubin: its sections `.text.NAME`."""
    sections = struct.unpack_from('<Q', cubin, 40)[0]; size, count, names = struct.unpack_from('<3H', cubin, 58)
    head = lambda i: struct.unpack_from('<2I4Q', cubin, sections + i * size)
    text = head(names)[4]
    for i in range(count):
        at = text + head(i)[0]; name = cubin[at:cubin.index(b'\0', at)].decode()
        if name.startswith('.text.'): yield name[6:]


def of_mover(path):
    data = open(path, 'rb').read(); at = data.find(b'OXIDEART')
    while at >= 0:
        version, header, total, name, target, payloads, _, _ = struct.unpack_from('<2HI4HQ', data, at + 8)
        blob = data[at:at + total]
        if version in (1, 2) and header == 32 and len(blob) == total:
            for i in range(payloads):
                kind, _, start, length, _, _ = struct.unpack_from('<2H3IH', blob, 32 + name + target + 24 * i)
                if kind == CUBIN: yield blob[start:start + length]
            at += total
        else: at += 8
        at = data.find(b'OXIDEART', at)


def of_library(path):
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([os.environ.get('CUOBJDUMP', '/usr/local/cuda/bin/cuobjdump'), '-xelf', 'all', os.path.abspath(path)], cwd=folder, check=True, stdout=subprocess.DEVNULL)
        for one in sorted(glob.glob(f'{folder}/*.cubin')): yield open(one, 'rb').read()


def plain(name):
    """A name without what depends on the file that was compiled."""
    return re.sub(r'\d*_GLOBAL__N__[0-9a-f]+_\d+_\w+?_cu_[0-9a-f]+(_\d+)?|_INTERNAL_[0-9a-f]+_\d+_\w+?_cu_[0-9a-f]+(_\d+)?', 'HERE', name)


class Side:
    def __init__(self, cubins):
        self.places, self.loaded, self.modules, self.cubin = collections.defaultdict(list), {}, {}, {}
        for cubin in cubins:
            for name in kernels_in(cubin): self.places[plain(name)].append((name, cubin))

    def find(self, name):
        if name not in self.loaded:
            it = self.places.get(plain(name))
            if not it: return None
            # Each cubin only once: the room for code is small, and kernels break without a word when it's full.
            module, function = self.modules.get(id(it[0][1])) or c.c_void_p(), c.c_void_p()
            if not module: check(driver.cuModuleLoadData(c.byref(module), it[0][1]), f'load {name}'); self.modules[id(it[0][1])] = module; self.cubin[module.value] = it[0][1]
            check(driver.cuModuleGetFunction(c.byref(function), module, it[0][0].encode()), f'find {name}')
            self.loaded[name] = module, function
        return self.loaded[name]


def run(side, case, calls, data):
    """The buffers after the launches, and what is behind each."""
    places = []
    for _, _, at, size in case['buffers']:
        place = c.c_uint64(); check(driver.cuMemAlloc_v2(c.byref(place), c.c_size_t(size + PAST)), 'memory')
        check(driver.cuMemsetD8_v2(place, c.c_ubyte(0xA5), c.c_size_t(size + PAST)), 'fill')
        places.append(place.value)
    for number, (place, (_, _, at, size)) in enumerate(zip(places, case['buffers'])):
        mine = bytearray(data[at:at + size])
        for buffer, there, to, offset in case['links']:
            if buffer == number: struct.pack_into('<Q', mine, there, places[to] + offset)
        if size: check(driver.cuMemcpyHtoD_v2(c.c_uint64(place), bytes(mine), c.c_size_t(size)), 'copy')
    before = {}
    for call in calls:
        if min(call['grid']) < 1: continue      # The interpreter does nothing then, and a GPU refuses.
        module, function = side.find(call['kernel'])
        raw = bytearray.fromhex(call['data'])
        for at, buffer, offset in call['moved']: struct.pack_into('<Q', raw, at, places[buffer] + offset)
        for variable, buffer in call['sets']:
            place, size = c.c_uint64(), c.c_size_t()
            names = {variable.encode(), *re.findall(rb'[\w$]*' + variable.encode() + rb'\w*', side.cubin[module.value])}
            if all(driver.cuModuleGetGlobal_v2(c.byref(place), c.byref(size), module, it) for it in names): raise SystemExit(f'{case["name"]}: no variable {variable}')
            if place.value not in before:
                was = (c.c_char * 8)(); check(driver.cuMemcpyDtoH_v2(was, place, c.c_size_t(8)), variable); before[place.value] = was.raw
            check(driver.cuMemcpyHtoD_v2(place, struct.pack('<Q', places[buffer]), c.c_size_t(8)), variable)
        held = (c.c_char * len(raw)).from_buffer(raw); size = c.c_size_t(len(raw))
        extra = (c.c_void_p * 5)(1, c.addressof(held), 2, c.addressof(size), 0)
        what = f'{case["name"]} {case["sizes"]}: {call["kernel"]}'
        if call['shared']: check(driver.cuFuncSetAttribute(function, MOST_SHARED, call['shared']), what)
        check(driver.cuLaunchKernel(function, *call['grid'], *call['block'], call['shared'], None, None, extra), f'launch {what}')
        check(driver.cuCtxSynchronize(), what)
    # The next test may not set them, and gets this memory.
    for place, was in before.items(): check(driver.cuMemcpyHtoD_v2(c.c_uint64(place), was, c.c_size_t(8)), 'put a variable back')
    out = []
    for place, (_, _, _, size) in zip(places, case['buffers']):
        held = (c.c_char * (size + PAST))(); check(driver.cuMemcpyDtoH_v2(held, c.c_uint64(place), c.c_size_t(size + PAST)), 'copy back')
        out.append(held.raw); check(driver.cuMemFree_v2(c.c_uint64(place)), 'free')
    for buffer, at, to, offset in case['links']:
        # An address is another one on the other side.
        if out[buffer][at:at + 8] == struct.pack('<Q', places[to] + offset): out[buffer] = out[buffer][:at] + bytes(8) + out[buffer][at + 8:]
    return out


def numbers(raw, kind):
    size = {'float16': 2, 'uint16': 2, 'int16': 2, 'uint8': 1, 'int8': 1, 'bool': 1, 'uint64': 8, 'int64': 8, 'float64': 8}.get(kind, 4)
    form = {'float32': '<f', 'float64': '<d', 'uint8': '<B', 'int32': '<i', 'uint32': '<I', 'uint64': '<Q'}.get(kind)
    return size, (lambda at: repr(struct.unpack_from(form, raw, at * size)[0])) if form else (lambda at: raw[at * size:at * size + size][::-1].hex())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('library'); parser.add_argument('mover'); parser.add_argument('recorded', nargs='+')
    parser.add_argument('--only', default=''); parser.add_argument('--names', type=lambda it: it.split(','), help='only these, by their whole names'); parser.add_argument('--without', action='append', default=[]); parser.add_argument('--all', action='store_true', help='name the cases that are the same too')
    asked = parser.parse_args()
    check(driver.cuInit(0), 'start the driver'); device, context = c.c_int(), c.c_void_p()
    check(driver.cuDeviceGet(c.byref(device), 0), 'device'); check(driver.cuCtxCreate_v2(c.byref(context), 0, device), 'context')
    sides = Side(of_library(asked.library)), Side(of_mover(asked.mover))
    print(f'{len(sides[0].places)} kernels in {asked.library}, {len(sides[1].places)} in {asked.mover}', flush=True)
    same, bad, varies, missing = 0, 0, 0, collections.Counter(); cases = []
    for path in asked.recorded:
        data = open(f'{path}.bin', 'rb').read()
        for case in json.load(open(f'{path}.json')):
            if asked.only not in case['name'] or any(it in case['name'] for it in asked.without): continue
            if asked.names and case['name'] not in asked.names: continue
            if any(MAP in data[at:at + size] for _, _, at, size in case['buffers']) or any(MAP in bytes.fromhex(call['data']) for calls in case['sides'] for call in calls):
                missing[f'tensor maps: {case["name"]}'] += 1; continue
            gone = {f'{which}: {call["kernel"]}' for which, side, calls in zip(('ds41-fast', 'the port'), sides, case['sides']) for call in calls if not side.find(call['kernel'])}
            if gone: missing.update(gone)
            else: cases.append((path, case))
    # All kernels are loaded by now, as the engines have it. Loaded between two launches, some have broken code in the end.
    for path in asked.recorded:
        data = open(f'{path}.bin', 'rb').read()
        for case in [it for where, it in cases if where == path]:
            what = f'{case["name"]} {case["sizes"]}'
            theirs, ours = (run(side, case, calls, data) for side, calls in zip(sides, case['sides'])); wrong = []
            for (name, kind, at, size), a, b in zip(case['buffers'], theirs, ours):
                if name in case['loose'] or a == b: continue
                width, of_a = numbers(a, kind); _, of_b = numbers(b, kind)
                places = [k for k in range(len(a) // width) if a[k * width:k * width + width] != b[k * width:k * width + width]]
                k = places[0]; wrong.append(f'{name}: {len(places)} of {size // width} {kind}, the first at {k}: {of_a(k)} in ds41-fast, {of_b(k)} here')
            untouched = all(a[:size] == data[at:at + size] for (_, _, at, size), a in zip(case['buffers'], theirs))
            if wrong and any(a != b for it, a, b in zip(case['buffers'], theirs, run(sides[0], case, case['sides'][0], data)) if it[0] not in case['loose']):
                varies += 1; print(f'varies  {what}: ds41-fast gives other bytes the second time', flush=True)
            elif wrong: bad += 1; print(f'DIFFERS {what}\n        ' + '\n        '.join(wrong), flush=True)
            else:
                same += 1
                if asked.all or untouched: print(f'same    {what}' + ', but nothing was written' * untouched, flush=True)
    for it, count in missing.items(): print(f'not tried, {count} cases, {it}')
    print(f'{"FAIL" if bad else "PASS"}: {same} cases the same, {bad} not, {varies} vary by themselves, {sum(missing.values())} not tried'); sys.exit(bool(bad))


if __name__ == '__main__': main()
