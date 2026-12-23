"""Random inputs, in the formats of the model."""
import numpy as np

HIDDEN = 5120


def floats(rng, shape, low=-8, high=4, zeros=0.02):
    """Numbers from 2^low to 2^high with a sign, and some zeros."""
    it = np.ldexp(rng.uniform(1, 2, shape), rng.integers(low, high, shape)) * rng.choice([-1, 1], shape); it[rng.random(shape) < zeros] = 0; return it.astype(np.float32)


def bf16(rng, shape, low=-8, high=4, zeros=0.02): return (floats(rng, shape, low, high, zeros).view(np.uint32) >> 16).astype(np.uint16)
def raw(rng, shape, dtype=np.uint8): return rng.integers(0, 256, (*np.atleast_1d(shape)[:-1], np.atleast_1d(shape)[-1] * np.dtype(dtype).itemsize), np.uint8).view(dtype)


def bf16_any(rng, shape):
    """All bf16 values but infinities and NaNs."""
    it = raw(rng, shape, np.uint16); return np.where((it & 0x7F80) == 0x7F80, it & 0xBFFF, it).astype(np.uint16)


def fp8(rng, shape):
    """e4m3 codes that aren't NaN."""
    it = raw(rng, shape); return np.where((it & 0x7F) == 0x7F, it & 0xFE, it).astype(np.uint8)


def scales(rng, shape, low=117, high=133): return rng.integers(low, high, shape).astype(np.uint8)
def junk(rng, shape, dtype): return raw(rng, np.prod(shape), dtype).reshape(shape)
def i32(*it): return np.array(it, np.int32)


def tensor_map(rows, columns, box, swizzle=0, stride=None):
    """A tensor map as `interpret.cpp` reads it, of bytes. Its second word is for the address, which `linked` puts there."""
    return np.frombuffer(np.array([0x74656E736F72, 0, 2 | 1 << 32, columns | rows << 32, box[0] << 32, box[1], columns if stride is None else stride, 0, swizzle] + [0] * 7, np.uint64).tobytes(), np.uint8)
