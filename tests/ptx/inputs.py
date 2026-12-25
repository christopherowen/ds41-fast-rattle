"""Random inputs, in the formats of the model."""
import numpy as np

HIDDEN = 5120


# With a generator of random numbers in it, some of what the functions below make is infinite, no number, or too small to have
# a leading bit, and some codes and scales are the first or the last ones. A model has none of these unless something is wrong.
STRANGE = []


def strange(it, *values):
    """Puts one of the values into about a third of the rows, at a few places. If there is one row, it gets several of them."""
    if STRANGE and it.size:
        rng = STRANGE[0]
        if it.ndim < 2: it[rng.integers(0, it.size, 1 + it.size // 200)] = rng.choice(np.array(values, it.dtype), 1 + it.size // 200); return it
        rows = it.reshape(-1, it.shape[-1])
        for row in np.flatnonzero(rng.random(len(rows)) < 0.3): rows[row, rng.integers(0, rows.shape[1], 1 + rows.shape[1] // 1000)] = rng.choice(np.array(values, it.dtype))
    return it


def floats(rng, shape, low=-8, high=4, zeros=0.02):
    """Numbers from 2^low to 2^high with a sign, and some zeros."""
    it = np.ldexp(rng.uniform(1, 2, shape), rng.integers(low, high, shape)) * rng.choice([-1, 1], shape); it[rng.random(shape) < zeros] = 0
    return strange(np.atleast_1d(it.astype(np.float32)), np.inf, -np.inf, np.nan, 1e-42, -1e-40, 1e-38, 3e38, -3e38, -0.0).reshape(np.shape(it))


def bf16(rng, shape, low=-8, high=4, zeros=0.02): return (floats(rng, shape, low, high, zeros).view(np.uint32) >> 16).astype(np.uint16)
def raw(rng, shape, dtype=np.uint8): return rng.integers(0, 256, (*np.atleast_1d(shape)[:-1], np.atleast_1d(shape)[-1] * np.dtype(dtype).itemsize), np.uint8).view(dtype)


def bf16_any(rng, shape):
    """All bf16 values but infinities and NaNs."""
    it = raw(rng, shape, np.uint16); return np.where((it & 0x7F80) == 0x7F80, it & 0xBFFF, it).astype(np.uint16)


def fp8(rng, shape):
    """e4m3 codes that aren't NaN."""
    it = raw(rng, shape); return strange(np.where((it & 0x7F) == 0x7F, it & 0xFE, it).astype(np.uint8), 0x7F, 0xFF, 0x80, 1)


def scales(rng, shape, low=117, high=133): return strange(rng.integers(low, high, shape).astype(np.uint8), 0, 1, 254, 255)
def junk(rng, shape, dtype): return raw(rng, np.prod(shape), dtype).reshape(shape)
def i32(*it): return np.array(it, np.int32)


def tensor_map(rows, columns, box, swizzle=0, stride=None):
    """A tensor map as `interpret.cpp` reads it, of bytes. Its second word is for the address, which `linked` puts there."""
    return np.frombuffer(np.array([0x74656E736F72, 0, 2 | 1 << 32, columns | rows << 32, box[0] << 32, box[1], columns if stride is None else stride, 0, swizzle] + [0] * 7, np.uint64).tobytes(), np.uint8)


def to_bf16(it):
    """The nearest bf16 of an f32, as a number."""
    bits = np.asarray(it, np.float32).view(np.uint32); up = (bits & 0xFFFF) + (bits >> 16 & 1) > 0x8000
    return ((bits >> 16) + up << 16).astype(np.uint32).view(np.float32)


def close_pair(rng, sine, cosine, coarse=True):
    """Two bf16 `a` and `b` whose `a * sine + b * cosine` lies next to the middle between two bf16, so that it matters which product
    is rounded before the sum: the results have two neighbouring bf16 then. One of these is `scale` times the middle between two
    codes of e2m1, or of e4m3 if not `coarse`, and the codes differ as well. Returns `a`, `b` and `scale`, or None if a few
    thousand tries find none. The other number of the turned pair stays below 6 times `scale`, the largest for it in e2m1."""
    s, c = np.float64(np.float32(sine)), np.float64(np.float32(cosine))
    # The code to which each of these middles goes is the one below or the one above. The other bf16 has to be on the other side.
    codes = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]) if coarse else (np.arange(8, 16) + 0.5) / 8; away = np.resize([1, -1], len(codes))
    k = rng.integers(0, len(codes), (4096, 1)); scale = (8 + rng.integers(0, 8, (4096, 1)) * coarse) / 2.0 ** rng.integers(4, 7, (4096, 1)); it = codes[k] * scale
    aim = it + away[k] * np.ldexp(1, np.frexp(it)[1] - 9)
    a = to_bf16(rng.uniform(0.2, 4, (4096, 64)) * rng.choice([-1, 1], (4096, 64))).astype(np.float64); b = to_bf16((aim - a * s) / c).astype(np.float64)
    first, second = np.float32(a * s + np.float32(b * c)), np.float32(b * c + np.float32(a * s))
    good = (to_bf16(first) != to_bf16(second)) & (abs(a * c - b * s) < 5.7 * scale)
    if not good.any(): return None
    y, x = np.argwhere(good)[0]; return a[y, x], b[y, x], scale[y, 0]


def angles(position, speeds):
    angle = (np.float32(position) * speeds).astype(np.float64); return np.sin(angle), np.cos(angle)


def bits(it): return (to_bf16(it).view(np.uint32) >> 16).astype(np.uint16)


def close_turns(rng, rows, positions, speeds):
    """Puts such pairs into the last 64 numbers of rows of 512, which are turned by the angle of their position and written as
    e2m1. The bytes of other numbers rarely show which product is fused with the sum. Each 16 numbers have a scale of their own."""
    for row, position in enumerate(positions):
        for block, (sine, cosine) in enumerate(zip(*(it.reshape(4, 8) for it in angles(position, speeds)))):
            k, largest = rng.permutation(8)[:2]; found = close_pair(rng, sine[k], cosine[k]) if abs(cosine[k]) > 0.1 else None
            if not found: continue
            its = np.zeros(16); its[2 * k:2 * k + 2] = found[:2]; its[2 * largest] = 6 * found[2] / max(abs(sine[largest]), abs(cosine[largest]))
            rows[row, 448 + 16 * block:464 + 16 * block] = bits(its)


def close_turns_of_one(rng, rows, positions, speeds):
    """The same for rows of 512 that a kernel first divides by their root mean square, and that end up as e4m3. It is one here, so
    the numbers stay as they are."""
    for row, position in enumerate(positions):
        its = np.zeros(512)
        for k, (sine, cosine) in enumerate(zip(*angles(position, speeds))):
            found = close_pair(rng, sine, cosine, False) if abs(cosine) > 0.1 else None
            if found and (its ** 2).sum() + found[0] ** 2 + found[1] ** 2 < 400: its[448 + 2 * k:450 + 2 * k] = found[:2]
        for many in range(448, 0, -8): its[448 - many:456 - many] = to_bf16(np.sqrt((512 - (its ** 2).sum()) / many))
        rows[row] = bits(its)


# ---------------------------------------------------------------- a row's six experts
def six(rng, rows, experts=384):
    """Six different ones for each row, in order, as the router leaves them. Some are popular, and some are never picked."""
    odds = np.log(rng.permutation(1 / np.arange(1, experts + 1))) + np.where(rng.random(experts) < 0.8, 0, -np.inf)
    return np.sort(np.argsort(-(odds + rng.gumbel(size=(rows, experts))), 1)[:, :6], 1).astype(np.uint32)


# Experts that no row can have, as old bytes may say after a fault of the ring: 384, one twice, two in the wrong order, and
# those of a buffer that nothing has come into.
BROKEN = dict(none=(3, 9, 20, 77, 300, 384), twice=(3, 9, 9, 77, 300, 383), order=(9, 3, 20, 77, 300, 383), empty=(0,) * 6)


def broken(experts, weights, row, how):
    """Rows of which `row` is broken: the experts as they come, and the experts and weights that our kernels leave. ds41-fast's
    kernels would take the row as it is, so they get what ours leave."""
    old, mine, its = experts.copy(), experts.copy(), weights.copy(); old[row] = BROKEN[how]; mine[row] = range(6); its[row] = 0; return old, mine, its


def saying(row):
    """For `says`: `bad`, which our kernels write, and what has to be there in the end."""
    return dict(bad=np.zeros(1, np.uint32), said=np.array([(row or 0) + 1], np.uint32))
