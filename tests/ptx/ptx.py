"""Runs kernels from PTX on the CPU, and compares two of them. See README.md."""
import ctypes as c, os, pathlib, re, struct, subprocess, sys, tempfile, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def library():
    source = f'{HERE}/interpret.cpp'
    made = f'{os.environ.get("PTX_BUILD", tempfile.gettempdir())}/interpret-{zlib.crc32(open(source, "rb").read()):08x}.so'
    if not os.path.exists(made):
        subprocess.run(['g++', '-std=c++20', '-O2', '-march=native', '-frounding-math', '-fno-fast-math', '-ffp-contract=off', '-shared', '-fPIC',
                        '-Wall', '-Wno-misleading-indentation', '-Wno-parentheses', source, '-o', f'{made}.{os.getpid()}', '-lpthread'], check=True)
        os.replace(f'{made}.{os.getpid()}', made)
    lib = c.CDLL(made)
    for name in 'px_error px_find px_names px_params px_notes px_cover px_line px_early px_alone px_sums px_traced px_ordering'.split(): getattr(lib, name).restype = c.c_char_p
    lib.px_open.restype = c.c_void_p; lib.px_hinted.restype = c.c_uint64; lib.px_ways.restype = lib.px_weak.restype = None; lib.px_trace.restype = None; lib.px_unlucky.restype = lib.px_outside.restype = lib.px_ticks.restype = None
    return lib


LIB = library()


class Wrong(Exception): pass


def text(it):
    if it is None: raise Wrong(LIB.px_error().decode())
    return it.decode()


class Slice:
    """An array as Rust has it: where it is, and how many elements. `offset` is in bytes. The parameter of a `DisjointSlice` doesn't say how large its elements are. Then they are those of the buffer, `size` bytes each."""
    def __init__(self, name, length=None, offset=0): self.name, self.length, self.offset, self.size = name, length, offset, 1


class At:
    """An address inside of a buffer, for a C++ kernel."""
    def __init__(self, name, offset=0): self.name, self.offset = name, offset


class Struct:
    """A struct by value, for a C++ kernel: its layout as `struct.pack` has it, and numbers, None, names of buffers and `At`s."""
    def __init__(self, layout, *fields): self.layout, self.fields = layout, fields

    def raw(self, buffers):
        def field(it): return 0 if it is None else buffers[it].ctypes.data if isinstance(it, str) else buffers[it.name].ctypes.data + it.offset if isinstance(it, At) else it
        return struct.pack('<' + self.layout, *map(field, self.fields))


# Kernels that have got one more parameter in v0.19.0, and what stands for how they were: four nodes, or without what is new.
# The one of all three layers got it in v0.20, and is launched with it: it only brings the next weights into the cache sooner.
ADDED = {
    'ds41_ring_wait_peer_flags_1thread_kernel': '4', 'ds41_ring_stage_tx_alltoall_bytes_kernel': '4',
    'ds41_ring_unpack_alltoall_bytes_kernel': '4', 'rt_mhc_p21b_128t_kernel': '0',
    'rt_prefill_moe_w1w3_p24d_384t_kernel': 'false', 'rt_prefill_moe_w1w3_p24d_ws_kernel': 'false',
    'rt_prefill_moe_w1w3_pipe_kernel': 'false', 'dspark_markov_asym_p17f_part_kernel': 'false',
    'rt_prefill_moe_w2_p24a_kernel': 'false', 'rt_csa2_write_compressed_pool_kernel': 'false', 'g16d_select_kernel': '',
    'g16d_refine_gemv_kernel': 'ds41::p37d::HeadView', 'g16d_refine_tc_kernel': 'ds41::p37d::HeadView',
    'rt_split_experts_kernel': 'true',
}

# These have got a last argument there. For the experts it is a mask of rows that need none, or the scales of a wave, and both
# are null without the offload to disk. For the drafter it says how many rows stay in the cache, if a new setting asks for that.
LONGER = {
    'rt_router_topk6_canonical_kernel', 'rt_router_topk6_pack_csr_fused_kernel', 'rt_moe_pack_csr_kernel',
    'rt_router_gemv_topk6_csr_fused_kernel', 'rt_prefill_moe_w1w3_pipe_kernel', 'dspark_markov_asym_p17f_part_kernel',
}


class Module:
    def __init__(self, path):
        self.path, self.handle = path, c.c_void_p(LIB.px_open(path.encode()))
        if not self.handle: raise Wrong(LIB.px_error().decode())
        self.found = {}
        # ds41-fast has kernels that need more than they declare (docs/ds41-fast-bugs.md, 25). Ours must work wherever the driver puts their arrays.
        if path.startswith(os.environ.get('RUST', '\0')): LIB.px_unlucky(self.handle)

    def names(self): return LIB.px_names(self.handle).decode().split('\n')[:-1]

    def kernel(self, name):
        if name not in self.found:
            found, (plain, _, args) = LIB.px_find(self.handle, name.encode()), name.partition('<')
            if found is None and plain in ADDED:
                found = LIB.px_find(self.handle, f'{plain}<{args[:-1]}{", " * bool(args)}{ADDED[plain]}>'.encode())
            self.found[name] = text(found)
        return self.found[name].encode()

    def params(self, name):
        first, *rest = text(LIB.px_params(self.handle, self.kernel(name))).strip().split('\n')
        return [(n, int(at), int(size), ptr == '1', int(align)) for n, at, size, ptr, align in map(str.split, rest)]

    def set(self, variable, data):
        """Sets a variable of the module, such as a table or a pointer."""
        n = LIB.px_set(self.handle, variable.encode(), bytes(data), c.c_uint64(len(data)))
        if n < 1: raise Wrong(f'no variable {variable}')

    def align(self, name, variable, n):
        """Places an array of a kernel in shared memory at a multiple of `n`, whatever its declaration asks for."""
        if LIB.px_align(self.handle, self.kernel(name), variable.encode(), c.c_uint64(n)) != 1: raise Wrong(f'{name} has no variable {variable}')

    def tick(self, name):
        """Lets time pass in a kernel. In the others all clocks stand still."""
        LIB.px_ticks(self.handle, self.kernel(name))

    def run(self, name, grid, block, args, buffers, shared=0, jobs=None, limit=20_000_000_000, flip=-1, reverse=False, races=False, seed=0, constant=(), only=None, sets=None, fuse=0, scales=(0, 0)):
        """`args` are numbers, numpy scalars, bytes, None, names of `buffers`, `At`s and `Slice`s. Returns how many instructions ran.
        `only` lists the blocks to run, of the whole grid. `sets` gives pointers of the module the address of a buffer.
        `fuse` makes one instruction of a sum and its first (1) or second (2) product, where ptxas may. With 3 it's as `ways` said.
        `scales` says which lane of each four has the scales of a matrix product, for A (0 or 2) and for B (0 to 3)."""
        def three(it): return (c.c_int * 3)(*((tuple(it) if hasattr(it, '__len__') else (it,)) + (1, 1))[:3])
        params = self.params(name); data = bytearray(); k = 0
        def next_param():
            nonlocal k
            if k >= len(params): raise Wrong(f'{name} has only {len(params)} parameters')
            k += 1; return params[k - 1]
        def put(raw, p):
            if len(raw) != p[2]: raise Wrong(f'parameter {k - 1} of {name} has {p[2]} bytes, not {len(raw)}')
            data.extend(bytes(p[1] - len(data)) + raw)
        for arg in args:
            p = next_param()
            if isinstance(arg, Slice):
                b = buffers[arg.name]; put(struct.pack('<Q', b.ctypes.data + arg.offset), p); size = (b.nbytes - arg.offset) // (p[4] if p[4] > 1 else arg.size) if arg.length is None else arg.length; put(struct.pack('<Q', size), next_param())
            elif isinstance(arg, str): put(struct.pack('<Q', buffers[arg].ctypes.data), p)
            elif isinstance(arg, At): put(struct.pack('<Q', buffers[arg.name].ctypes.data + arg.offset), p)
            elif isinstance(arg, Struct): put(arg.raw(buffers), p)
            elif arg is None: put(bytes(p[2]), p)
            elif isinstance(arg, bytes): put(arg, p)
            elif isinstance(arg, np.generic): put(arg.tobytes(), p)
            elif isinstance(arg, bool): put(bytes([arg]) + bytes(p[2] - 1), p)
            elif isinstance(arg, float): put(struct.pack('<f' if p[2] == 4 else '<d', arg), p)
            else: put((int(arg) & (1 << 8 * p[2]) - 1).to_bytes(p[2], 'little'), p)
        if k == len(params) - 1 and name.split('<')[0] in LONGER: k += 1; put(bytes(params[-1][2]), params[-1])
        if k != len(params): raise Wrong(f'{name} has {len(params)} parameters, not {k}: {[p[0][-12:] + ":" + str(p[2]) for p in params]}')
        flat = [x for n, b in buffers.items() for x in (b.ctypes.data, b.nbytes, int(n not in constant))]
        for variable, name_of in (sets or {}).items(): self.set(variable, struct.pack('<Q', buffers[name_of].ctypes.data))
        out = c.c_uint64(); LIB.px_only((c.c_int * len(only or ()))(*(only or ())), len(only or ()))
        LIB.px_fuse(fuse); LIB.px_scales(*scales)
        bad = LIB.px_run(self.handle, self.kernel(name), three(grid), three(block), bytes(data), c.c_uint64(len(data)), c.c_uint64(shared), (c.c_uint64 * len(flat))(*flat),
                         len(buffers), '\n'.join(buffers).encode(), jobs or int(os.environ.get('PTX_JOBS', '4')), c.c_uint64(limit), flip, int(reverse), int(races), c.c_uint64(seed), c.byref(out))
        for variable in sets or {}: self.set(variable, bytes(8))
        self.notes = LIB.px_notes().decode().strip(); self.hinted = LIB.px_hinted(); self.differ = LIB.px_differ()
        if bad: raise Wrong(f'{name}: {LIB.px_error().decode()}')
        early = LIB.px_early().decode(); self.waited = early[0] == 'w'; self.lets_go = early[1] == 'g'; self.early = dict(zip(buffers, map(int, early[2:])))
        return out.value

    def cover(self, name, reset=False): return LIB.px_cover(self.handle, self.kernel(name), int(reset)).decode()
    def ordering(self, name): return LIB.px_ordering(self.handle, self.kernel(name)).decode()
    def line(self, name, at): return LIB.px_line(self.handle, self.kernel(name), at).decode()
    def fusable(self, name): return LIB.px_fusable(self.handle, self.kernel(name))
    def alone(self, name): return LIB.px_alone(self.handle, self.kernel(name)).decode()

    def sums(self, name):
        """The sums that ptxas may fuse with a product: (the instruction, its line in `alone`, and for both operands (what, the product, its line)). See `px_sums`."""
        out = []
        for line in text(LIB.px_sums(self.handle, self.kernel(name))).splitlines():
            at, line, *w = line.split(); out.append((int(at), int(line), [(w[k], int(w[k + 1]), int(w[k + 2])) for k in (0, 3)]))
        return out

    def ways(self, name, how):
        """Says for `fuse=3` which product each sum is fused with: {instruction: 1 or 2}."""
        size = len(self.cover(name)); LIB.px_ways(self.handle, self.kernel(name), bytes(48 + how.get(k, 0) for k in range(size)))
    def rounded(self, name, at): return LIB.px_rounded(self.handle, self.kernel(name), at)
    def has_result(self, name, at): return bool(LIB.px_dest(self.handle, self.kernel(name), at))


class Call:
    """One launch: the kernel, its grid and block, and its arguments. For `only` and `sets` see `Module.run`. A kernel that takes places in a list wants `jobs=1`, for the same order each time. `aligned` names arrays in shared memory that the C++ accesses in larger pieces than it declares them for, and says how large. With `ticks` each clock that the kernel reads after the first one is 1000 cycles later."""
    def __init__(self, name, grid, block, args, shared=0, only=None, sets=None, jobs=None, aligned=None, ticks=False): self.name, self.grid, self.block, self.args, self.shared, self.only, self.sets, self.jobs, self.aligned, self.ticks = name, grid, block, list(args), shared, only, sets, jobs, aligned or {}, ticks


class Fixed(np.ndarray): pass


def fixed(array):
    """The same numbers, marked as ones that no launch writes, like the weights. A kernel may read them while the one before still runs."""
    return np.asarray(array).view(Fixed)


class Spared(np.ndarray): pass


def spared(array):
    """The same numbers, marked as ones that only the original writes, and nobody of ours needs. The Rust must leave them as they are. With `spared` an array has the places of such bytes, and how many there are."""
    it = np.asarray(array).view(Spared); it.spared = [(0, it.nbytes)]; return it


def expects(array, *its):
    """The same numbers, with what only ours writes, and what has to be there at the end by what our CPU side reads: (offset, numbers) each."""
    it = np.asarray(array).view(Spared); it.expected = [(at, np.asarray(more).reshape(-1).view(np.uint8)) for at, more in its]; return it


def corrected(result, buffers):
    """What the C++ left, but with the bytes that `spared` and `expects` have for ours."""
    for n, b in buffers.items():
        for at, size in getattr(b, 'spared', ()): result[n][at:at + size] = np.asarray(b).reshape(-1).view(np.uint8)[at:at + size]
        for at, more in getattr(b, 'expected', ()): result[n][at:at + len(more)] = more
    return result


class Paged(np.ndarray): pass


def paged(array):
    """The same numbers, for memory that has to begin with a page of 2 MiB."""
    return np.asarray(array).view(Paged)


def fresh(array):
    """A copy at an address that is a multiple of 128, or of 2 MiB if it is `paged`."""
    size = 1 << 21 if isinstance(array, Paged) else 128
    raw = np.empty(array.nbytes + size, np.uint8); at = -raw.ctypes.data % size; it = raw[at:at + array.nbytes]; it[:] = np.ascontiguousarray(array).reshape(-1).view(np.uint8); return it


def outside(buffers, mine):
    """Tells the next launch with clocks what the CPU and the network card did before it, if a test has the ring's control block. `mine` has the buffers of the run.
    The ring says which bytes they wrote or read before they raised which flags, see `Ring.handed` in ring.py."""
    for name, b in buffers.items():
        ring = getattr(b, 'ring', None)
        if ring is None: continue
        slab = next(n for n, it in buffers.items() if it is ring.slab); flags, spans = ring.handed(); order = {at: k for k, at in enumerate(flags)}
        raised = [x for at, up in flags.items() for x in (mine[name].ctypes.data + at, int(up))]
        its = [x for at, size, sent, by in spans for x in (mine[slab].ctypes.data + at, size, int(sent), len(by), *(y for flag, first in by for y in (order[flag], int(first))))]
        LIB.px_outside((c.c_uint64 * len(raised))(*raised), len(flags), (c.c_uint64 * len(its))(*its), len(spans))


def linked(mine, links):
    """Puts addresses into buffers. `links` has for some buffers {offset: (another buffer, an offset in it)}. With True as a third part it is the number of a page of 2 MiB, in four bytes."""
    for name, it in links.items():
        for at, (to, offset, *is_page) in it.items():
            address = mine[to].ctypes.data + offset; raw = struct.pack('<I', address >> 21) if is_page else struct.pack('<Q', address)
            mine[name][at:at + len(raw)] = np.frombuffer(raw, np.uint8)
    return mine


def unlinked(mine, links):
    """The buffers to compare. Two runs have theirs at other places, so an address in one that has links becomes the number of its buffer and an offset."""
    out = dict(mine)
    for name in links:
        out[name] = it = mine[name].copy(); words = it[:it.nbytes // 8 * 8].view(np.uint64); was = words.copy()
        for k, b in enumerate(mine.values()):
            inside = (was >= b.ctypes.data) & (was < b.ctypes.data + b.nbytes); words[inside] = was[inside] - np.uint64(b.ctypes.data) + np.uint64((0xADD0 + k) << 48)
    return out


def listed(mine, buffers, lists):
    """The buffers with the new entries of each list in a fixed order. A list is (its count's buffer, the count's place there, the buffers with a part of each entry).
    Which entry comes first is up to the GPU. Its parts stay together, and what isn't an entry stays where it is."""
    out = dict(mine)
    for count, at, names in lists:
        first, last = (int(it[count].reshape(-1).view(buffers[count].dtype)[at]) for it in (buffers, mine))
        parts = [mine[n].view(buffers[n].dtype)[first:last] for n in names]; order = np.lexsort(parts)
        for n, it in zip(names, parts): out[n] = mine[n].copy(); out[n].view(buffers[n].dtype)[first:last] = it[order]
    return out


def differ(a, b, like):
    """The first place where two buffers differ, in elements of `like`."""
    at = np.flatnonzero(a != b); size = like.dtype.itemsize; k = int(at[0]) // size
    show = lambda it: it[k * size:(k + 1) * size].view(like.dtype)[0]
    return f'{len(set((at // size).tolist()))} of {like.size} elements differ, the first at {np.unravel_index(k, like.shape)}: {show(a)!r} in C++, {show(b)!r} in Rust'


SCOPES = dict(cta=1, cluster=2, gpu=3, gl=3, sys=4); SEMS = 'relaxed volatile mmio acquire release acq_rel sc'.split()


def orders(lines):
    """What the instructions do for the order of memory, as (what, scope): the operators of atomics, acquires, releases, fences, and single loads and stores that aren't plain."""
    out = set()
    for line in lines:
        w = re.sub(r'^@\S+\s+', '', line.strip()).split()[0].rstrip(';').split('.'); near = 'shared' in w
        if 'proxy' in w or w[0] not in ('atom', 'red', 'ld', 'st', 'membar', 'fence'): continue
        sem = next((x for x in w[1:] if x in SEMS), None); scope = next((SCOPES[x] for x in w[1:] if x in SCOPES), 1 if near else 4 if sem == 'volatile' else 3)
        if near: scope = 1
        if w[0] in ('membar', 'fence'): out |= {('acquire', scope), ('release', scope), ('fence', scope)} | ({('full fence', scope)} if w[0] == 'membar' or sem == 'sc' else set()); continue
        if w[0] in ('atom', 'red'): out |= {('atomic ' + x, scope) for x in w[1:] if x in 'and or xor cas exch add inc dec min max'.split()}
        elif sem: out.add(({'ld': 'load', 'st': 'store'}[w[0]] + ' not plain', scope))
        if sem in ('acquire', 'acq_rel', 'sc'): out.add(('acquire', scope))
        if sem in ('release', 'acq_rel', 'sc'): out.add(('release', scope))
    return out


def weaker(cpp, rust):
    """What the C++ asks of the order of memory and the Rust doesn't. No comparison of bytes would notice it. For an `or` a `cas` will do: a few kernels of the C++ still OR the reason of a fault onto another one, and ours keep the first."""
    names = {v: k for k, v in SCOPES.items() if k != 'gl'}
    return [f'{what} at scope {names[scope]}' for what, scope in sorted(cpp) if not any((w == what or (what, w) == ('atomic or', 'atomic cas')) and x >= scope for w, x in rust)]


LOOSE = {tuple(line.split()[:2]) for line in (pathlib.Path(__file__).parent / 'loose.txt').read_text().splitlines() if line and line[0] != '#'}  # the kernels and buffers in it

class Pair:
    """A kernel in C++ and its port. `make(rng, **sizes)` returns the buffers, the C++ launch or launches, the Rust ones, buffers that may differ, and `linked`'s links."""
    lists = ()  # See `listed`.

    def __init__(self, cuda, rust): self.cuda, self.rust, self.ran, self.failed, self.compared, self.variants = cuda, rust, 0, 0, set(), set(); self.overs = [set(), set()]; self.stills = [set(), set()]; self.unsent = [set(), set()]; self.bells = [set(), set()]; self.loose = [set(), set()]

    def once(self, make, seed, flip=None, reverse=False, races=False, fuse=0, scales=(0, 0), **sizes):
        rust_ran = self.differ = 0
        buffers, cpp, port, *rest = make(np.random.default_rng(seed), **sizes); loose = rest[0] if rest else (); links = rest[1] if len(rest) > 1 else {}
        cpp, port = ([it] if isinstance(it, Call) else it for it in (cpp, port)); sides = []; hinted = []; soon = [{}, {}]; waited = [False, False]; go = [False, False]
        for module, calls in ((self.cuda, cpp), (self.rust, port)):
            if flip and module is self.cuda and self.kept is not None: sides.append(self.kept[0]); hinted.append(self.kept[1]); continue
            hinted.append(0); mine = linked({n: fresh(b) for n, b in buffers.items()}, links)
            for it in calls:
                for a in it.args:
                    if isinstance(a, Slice): a.size = buffers[a.name].itemsize
                for a, n in it.aligned.items(): module.align(it.name, a, n)
                if it.ticks: module.tick(it.name)
                if races: outside(buffers, mine)
                ran = module.run(it.name, it.grid, it.block, it.args, mine, it.shared, flip=flip[1] if flip and module is self.rust and it.name == flip[0] else -1, reverse=reverse, races=races, seed=seed, limit=flip[2] if flip else 20_000_000_000, only=it.only, sets=it.sets, jobs=it.jobs, fuse=fuse, scales=scales)
                if module is self.rust: rust_ran = max(rust_ran, ran)
                hinted[-1] += module.hinted; self.differ |= module.differ; k = module is self.rust; waited[k] |= module.waited; go[k] |= module.lets_go
                for n, bits in module.early.items(): soon[k][n] = soon[k].get(n, 0) | bits
                if races: self.races[module is self.rust] |= {n for n in module.notes.split('\n') if n.startswith('unordered')}; self.unsent[k] |= {n.split(':')[0][7:] for n in module.notes.split('\n') if n.startswith('unsent')}; self.bells[k] |= {n[5:] for n in module.notes.split('\n') if n.startswith('bell ')}; self.loose[k] |= {(it.name, n[6:]) for n in module.notes.split('\n') if n.startswith('loose ')}; self.overs[k] |= {n[5:] for n in module.notes.split('\n') if n.startswith('over ')}; self.notes |= {f'in {"Rust" if k else "C++"}: {n}' for n in module.notes.split('\n') if n and not n.startswith(('unordered', 'unsent', 'bell ', 'loose ', 'over ', 'still: '))}; self.stills[k] |= {n[7:] for n in module.notes.split('\n') if n.startswith('still: ')}
            sides.append(listed(unlinked(mine, links), buffers, self.lists))
            if module is self.cuda: corrected(sides[-1], buffers)
        self.kept = sides[0], hinted[0]; self.port = port; self.cpp = cpp; self.compared |= {x.name.split('<')[0].split('::')[-1] for x in cpp}; self.variants |= {self.cuda.kernel(x.name) for x in cpp}
        if self.hints and (hinted[0] - hinted[1]) % 2 ** 64: return 'the two prefetch different lines'
        if go[0] != go[1] and not flip and not self.early: return f'only the {"C++" if go[0] else "Rust"} lets the next kernel start early (griddepcontrol.launch_dependents)'
        if waited[0] and not flip and not self.early:
            if not waited[1]: return "it doesn't wait for the kernel before, as the C++ does (griddepcontrol.wait)"
            for n, bits in soon[1].items():
                more = bits & ~soon[0].get(n, 0)
                # Which tasks a block takes before it waits depends on the other blocks, so the C++ may read weights early that it didn't here.
                if isinstance(buffers[n], Fixed): more &= 2
                # The same goes for all else that a block may read once another one has said so: in one run it gets there, and in the next it stops before.
                # So the C++ runs again, up to 60 times and with the blocks in both orders, until it has done the same. Looking for races slows the blocks down, and so more orders of them come up.
                for turn in range(60 if more else 0):
                    mine = linked({n: fresh(b) for n, b in buffers.items()}, links)
                    for it in cpp: self.cuda.run(it.name, it.grid, it.block, it.args, mine, it.shared, reverse=turn % 2 == 0, races=True); more &= ~self.cuda.early.get(n, 0)
                    if not more: break
                if more: return f'it {"writes" if more & 2 else "reads"} {n} before it waits for the kernel before, and the C++ only after'
        if not flip: self.longest = max(getattr(self, 'longest', 0), rust_ran)
        for n, b in buffers.items():
            if n not in loose and not np.array_equal(sides[0][n], sides[1][n]): return f'{n}: {differ(sides[0][n], sides[1][n], np.ascontiguousarray(b))}'
        first = unlinked(linked({n: fresh(b) for n, b in buffers.items()}, links), links)
        self.changed = [n for n in buffers if not np.array_equal(sides[0][n], first[n])]
        written = [n for n in self.changed if isinstance(buffers[n], Fixed)]
        if written: return f'{written[0]} is marked as fixed, and the kernel writes to it'
        return None

    def check(self, name, make, cases=({},), seeds=2, flips=24, handover=None, hints=False, order=None, fused=None, early=None, pairs=None, named=None, over=(), later=(), by_grid=(), lists=(), bells=None):
        """`by_grid` names what depends on how many blocks there are, for `least.py`. `handover` says what blocks hand on to others, for `one_block.py`. `over` names the buffers in which blocks write over each other's results in turn, where the C++ of the test has other buffers. `later` names those that a flag for the CPU says nothing about, so that they may come after it. `bells` says where ours has a flag for the CPU that the C++ of the test has at another place. `lists` names lists whose order is up to the GPU, see `listed`. With `hints`, prefetches count too. `order` says why the order of memory may be weaker than in C++, `fused` why it doesn't matter what ptxas fuses, `early` why it may do otherwise than the C++ while the kernel before still runs, `pairs` why it doesn't matter what `pairs.py` can't tell, and `named` why it's right what `named.py` finds. Compares in all cases. Then corrupts instructions of the Rust kernel one at a time, and counts how many are noticed."""
        start = time.time(); self.longest = 0; self.hints = hints; self.early = early; self.lists = lists; changes = False; self.races = [set(), set()]; self.overs = [set(), set()]; self.stills = [set(), set()]; self.unsent = [set(), set()]; self.bells = [set(), set()]; self.loose = [set(), set()]; self.notes = set(); again = 0
        try:
            for sizes in cases:
                for seed in range(seeds):
                    self.kept = None; wrong = self.once(make, seed, reverse=seed % 2 == 1, races=seed == 0, **sizes); changes |= bool(wrong or self.changed or hints and self.kept[1])
                    if wrong: raise Wrong(f'{wrong} (case {sizes}, seed {seed})')
                    # Which lane has the scales that a GPU reads isn't known, so both have to agree with those of each lane.
                    for scales in [(a, b) for a in ((0, 2) if self.differ & 1 else (0,)) for b in (range(4) if self.differ & 2 else (0,))][1:]:
                        self.kept = None; again += 1; wrong = self.once(make, seed, reverse=seed % 2 == 1, scales=scales, **sizes)
                        if wrong: raise Wrong(f'lanes disagree on scales, and with those of lanes 4g + {scales[0]} for A and 4g + {scales[1]} for B, {wrong} (case {sizes}, seed {seed})')
            if not changes: raise Wrong('the kernel changes nothing')
            free = [sum(m.fusable(n) for n in {x.name for x in calls}) for m, calls in ((self.cuda, self.cpp), (self.rust, self.port))]
            for sizes in cases if any(free) and not fused else ():
                for fuse in 1, 2:
                    self.kept = None; wrong = self.once(make, 0, fuse=fuse, **sizes)
                    if wrong: raise Wrong(f'ptxas may fuse {free[0]} sums of the C++ and {free[1]} of the Rust with a product, and then {wrong} (case {sizes})')
            weak = weaker(*(orders(m.line(n, i) for n in {x.name for x in calls} for i, x in enumerate(m.cover(n)) if x == '1' or m is self.rust) for m, calls in ((self.cuda, self.cpp), (self.rust, self.port))))
            if weak and not order: raise Wrong('orders memory less than the C++: no ' + ', no '.join(weak))
            # If two blocks write the same byte, then it depends on the GPU which one is last, also where one knows of the other.
            # If they take turns, one block may have done it all by chance, and then nobody came after it. So look again before that counts.
            for turn, sizes in ((turn, sizes) for turn in range(8) for sizes in cases):
                if not self.overs[1] - self.overs[0] - set(over): break
                self.kept = None; self.once(make, 0, reverse=turn % 2 == 1, races=True, **sizes)
            if more := self.overs[1] - self.overs[0] - set(over): raise Wrong(f'blocks of the Rust kernel write over what others wrote in {", ".join(sorted(more))}, and those of the C++ don\'t')
            if self.stills[1]: raise Wrong('the Rust kernel writes what it also reads with .nc, which sees no write for sure\n  ' + '\n  '.join(sorted(self.stills[1])))
            if self.races[1]: raise Wrong('nothing orders this in the Rust kernel\n  ' + '\n  '.join(sorted(self.races[1])))
            if os.environ.get('LOOSE'):
                for k in 0, 1:
                    for n, it in sorted(self.loose[k]): print(f'     LOOSE {"Rust" if k else "C++"} {name} {n}: {it}')
            if more := {f'{n}: {it}' for n, it in self.loose[1] if not {(n, it.split()[0]), (n, it.split('+')[0])} & LOOSE}: raise Wrong('the Rust kernel reads what another block may have written, and nothing orders this read. If it only needs this one number, whenever it is from, `loose.txt` can say so\n  ' + '\n  '.join(sorted(more)))
            if more := {(bells or {}).get(it, it) for it in self.bells[0]} - self.bells[1]: raise Wrong(f'the C++ tells the CPU or the network card with {", ".join(sorted(more))} that all before it is there. The Rust kernel doesn\'t, or not in order')
            if more := self.unsent[1] - self.unsent[0] - set(later): raise Wrong(f'the Rust kernel rings for the network card, and what it wrote to {", ".join(sorted(more))} may come later. In C++ it can\'t')
        except Wrong as e:
            self.failed += 1; print(f'FAIL {name}: {e}', flush=True); return False
        for it in sorted(self.races[0]): print(f'     {name}, in C++: {it}')
        for it in sorted(self.stills[0]): print(f'     {name}, in C++, a load with .nc of what the launch writes: {it}')
        for it in sorted(self.notes): print(f'     {name}, {it}')
        if again: print(f'     {name}: the same in {again} more runs, with the scales of the other lanes')
        _, share = self.cover()
        caught = self.flips(make, cases, flips) if flips else 'not tried'
        self.ran += 1; print(f'ok   {name}: {len(cases) * seeds} runs, ran {share}, {caught}, {time.time() - start:.1f} s', flush=True); return True

    def has(self, name):
        """Whether a test compared this C++ kernel, with these template arguments. The trace has just the number of an enum's value, and a kernel's full name has its type too. And `by_default` leaves an empty list of arguments out."""
        try: return self.cuda.kernel(name) in self.variants
        except Wrong: number = lambda it: re.sub(r'\((?:\w+::)*\w+\)(?=-?\d)', '', it)
        return any(self.cuda.kernel(it) in self.variants for it in self.cuda.names() if f'::{name}(' in number(it).replace('<>(', '('))

    def cover(self):
        out = []
        for side, module, calls in (('C++', self.cuda, self.cpp), ('Rust', self.rust, self.port)):
            it = ''.join(module.cover(n) for n in dict.fromkeys(x.name for x in calls)); out.append(f'{100 * it.count("1") // len(it)}% of the {side}')
        return None, ' and '.join(out)

    def missed(self, kernel, side='C++', most=40):
        """The instructions that no test reached."""
        module = self.cuda if side == 'C++' else self.rust
        return [(i, module.line(kernel, i)) for i, x in enumerate(module.cover(kernel)) if x == '0'][:most]

    def flips(self, make, cases, most):
        rng = np.random.default_rng(1); left = [(it.name, i) for it in {x.name: x for x in self.port}.values() for i, x in enumerate(self.rust.cover(it.name)) if x == '1' and self.rust.has_result(it.name, i)]
        picked = [left[i] for i in rng.permutation(len(left))[:most]]; caught = 0; self.unnoticed = []
        kept = {}
        for flip in picked:
            hit = False
            for k, sizes in enumerate(cases):
                self.kept = kept.get(k)
                if self.kept is None: self.once(make, 0, **sizes); kept[k] = self.kept
                try: hit = self.once(make, 0, flip=(*flip, 10 * self.longest + 100_000), **sizes) is not None
                except Wrong: hit = True
                if hit: break
            caught += hit
            if not hit: self.unnoticed.append((flip[0], flip[1], self.rust.line(*flip)))
        return f'noticed {caught} of {len(picked)} flipped results'

    def done(self):
        print(f'{"FAIL" if self.failed else "PASS"}: {self.ran} kernels the same, {self.failed} not'); sys.exit(bool(self.failed))


TESTS = {}


def by_default(kernels):
    """The variants of these kernels that ds41-fast launches with its usual settings, as tests/trace recorded them."""
    path = f'{HERE}/../trace/default_variants.txt'
    if not os.path.exists(path): print('no list of the default variants: tests/trace has none'); return []
    lines = [line.split(None, 1)[1].split(' block ')[0].removesuffix('<>') for line in open(path) if line[0] != '#']
    return [it for it in dict.fromkeys(lines) if it.split('<')[0] in kernels]


def test(name, module='runtime', **how):
    """Marks a function that makes the buffers and launches of a kernel. `module` has the C++ one."""
    taken = {it for sizes in how.get('cases', ()) for it in sizes} & {'flip', 'reverse', 'races', 'fuse', 'scales', 'seed'}
    if taken: raise Wrong(f'the cases of {name} set {taken}, which `once` has for itself')
    def keep(make): TESTS[name] = (module, make, how); return make
    return keep


def main(crate):
    """Runs the tests whose names have one of the arguments in them, or all. CPP is the folder with the PTX of ds41-fast, and RUST that of kernels/."""
    only = sys.argv[1:]; rust = Module(f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx'); pairs = {}; bad = n = 0
    for name, (module, make, how) in TESTS.items():
        if only and not any(it in name for it in only): continue
        if module not in pairs: pairs[module] = Pair(Module(f'{os.environ["CPP"]}/{module}.ptx'), rust)
        n += 1; bad += not pairs[module].check(name, make, **how)
    if not only:
        said = [line.split()[1] for line in open(f'{os.environ["RUST"]}/{crate}/kernels.txt') if ' ported' in line and line[0] != '#']
        alone = [it for it in said if not any(it in pair.compared for pair in pairs.values())]
        if alone: bad += 1; print('FAIL: the list calls these ported, and no test compared them: ' + ', '.join(alone))
        left = [it for it in by_default(said) if not any(pair.has(it) for pair in pairs.values())]
        if left: bad += 1; print('FAIL: ds41-fast launches these by default, and no test compared them:\n  ' + '\n  '.join(left))
        import widths
        if widths.check([f'{os.environ["RUST"]}/{crate}/ds41_{crate}.ptx']): bad += 1; print('FAIL: arrays are declared for less than a kernel needs, see above')
    print(f'{"FAIL" if bad else "PASS"}: {n - bad} of {n} kernels'); sys.exit(bool(bad or not n))
