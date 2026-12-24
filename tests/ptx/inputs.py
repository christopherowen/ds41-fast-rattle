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
