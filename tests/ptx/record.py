"""Writes down the launches of the tests of one crate, so that `card.py` can do them on a real GPU: record.py OUT CRATE [PART-OF-A-NAME...]

Needs what `ptx.py` needs: CPP with the PTX of ds41-fast, and RUST with that of the crates. Nothing is run here. OUT.json has the
launches of both sides with their parameters, and OUT.bin the buffers. An address in a parameter or a buffer is written as the
number of a buffer and an offset."""
import importlib, json, os, struct, sys
import ptx
import numpy as np


class Told(Exception): pass


def main():
    out, crate, only = sys.argv[1], sys.argv[2], sys.argv[3:]
    importlib.import_module(crate)
    rust = ptx.Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); modules = {}; cases = []; left = []
    launch = {}

    def px_run(handle, kernel, grid, block, data, size, shared, *rest):
        launch.update(kernel=kernel.decode(), grid=list(grid), block=list(block), data=data, shared=shared.value)
        return 0
    ptx.LIB.px_run = px_run; ptx.LIB.px_early = lambda: b'--' + bytes(48 for _ in range(200))

    def where(value, mine):
        for past in 0, 1:
            for k, it in enumerate(mine.values()):
                if it.ctypes.data <= value < it.ctypes.data + it.nbytes + past: return [k, value - it.ctypes.data]

    with open(f'{out}.bin', 'wb') as raw:
        def keep(it):
            at = raw.tell(); raw.write(it.tobytes()); return [at, it.nbytes]
        for name, (module, make, how) in ptx.TESTS.items():
            if only and not any(it in name for it in only): continue
            if module not in modules: modules[module] = ptx.Module(f'{os.environ["CPP"]}/{module}.ptx')
            for sizes in how.get('cases', ({},)):
                try:
                    buffers, cpp, port, *rest = make(np.random.default_rng(0), **sizes)
                    loose, links = rest[0] if rest else (), rest[1] if len(rest) > 1 else {}
                    case = dict(name=name, sizes=str(sizes), loose=list(loose), buffers=[], links=[], sides=[])
                    names = list(buffers)
                    for n, b in buffers.items(): case['buffers'].append([n, str(b.dtype), *keep(ptx.fresh(b))])
                    for n, it in links.items(): case['links'] += [[names.index(n), at, names.index(to), offset] for at, (to, offset) in it.items()]
                    for side, calls in ((modules[module], cpp), (rust, port)):
                        mine = ptx.linked({n: ptx.fresh(b) for n, b in buffers.items()}, links); all_of = []
                        for it in [calls] if isinstance(calls, ptx.Call) else calls:
                            if it.only is not None: raise Told('only some blocks')
                            for a in it.args:
                                if isinstance(a, ptx.Slice): a.size = buffers[a.name].itemsize
                            side.run(it.name, it.grid, it.block, it.args, mine, it.shared)
                            data = launch['data']; moved = []
                            for at in range(0, len(data) // 8 * 8, 8):
                                found = where(struct.unpack_from('<Q', data, at)[0], mine)
                                if found: moved.append([at, *found])
                            sets = [[variable, names.index(to)] for variable, to in (it.sets or {}).items()]
                            all_of.append(dict(kernel=launch['kernel'], grid=launch['grid'], block=launch['block'], shared=launch['shared'],
                                               data=data.hex(), moved=moved, sets=sets))
                        case['sides'].append(all_of)
                    cases.append(case)
                except (Told, ptx.Wrong) as e: left.append(f'{name} {sizes}: {str(e)[:150]}')
    with open(f'{out}.json', 'w') as file: json.dump(cases, file)
    print(f'{crate}: {len(cases)} cases of {len({it["name"] for it in cases})} tests, {os.path.getsize(out + ".bin") >> 20} MiB, {len(left)} left out')
    for it in left: print(f'  left out: {it}')


if __name__ == '__main__': main()
