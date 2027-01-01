"""How ANE multiplies FP16 matrices: every product to a multiple of 2^-16, an exact sum, one rounding to FP16."""
import numpy as np


def exponent(x):
    """As FP16 stores it: subnormals share the lowest exponent, -14."""
    return np.where(x != 0, np.maximum(np.frexp(x)[1] - 1, -14), -10**6)


def fp16(x):
    """Nearest FP16, ties away from zero."""
    size = np.abs(x)
    unit = np.ldexp(1.0, np.maximum(np.frexp(size)[1] - 1, -14) - 10)
    return np.sign(x) * np.floor(size / unit + .5) * unit


def matmul(a, b):
    """a [rows, n] @ b [n, columns] as ANE computes it."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ea, eb, out = exponent(a), exponent(b), np.empty((a.shape[0], b.shape[1]))
    for i in range(len(a)):
        steps = a[i][:, None] * b * 65536
        steps = np.sign(steps) * np.floor(np.abs(steps) + .5)
        steps[ea[i][:, None] + eb < -16] = 0
        out[i] = steps.sum(0)
    return fp16(out / 65536)


def standard(a, b):
    """Ordinary FP16: an exact sum, rounded once."""
    return fp16(np.asarray(a, np.float64) @ np.asarray(b, np.float64))
