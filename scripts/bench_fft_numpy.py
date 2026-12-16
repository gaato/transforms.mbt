"""pocketfft (NumPy) on the lengths of bench/src/speed, for comparison.

Run pinned like the MoonBit benchmark:
  taskset -c 4 uv run --no-project --with numpy python -I scripts/bench_fft_numpy.py
"""

import timeit

import numpy as np

COMPLEX = [1024, 65536, 1048576, 6561, 15625, 16807, 15015, 97, 101, 1009, 10007]
REAL = [
    1024, 2048, 4096, 8192, 16384, 32768, 65536, 1000, 3840, 48000,
    1048576, 6561, 1009,
]


def measure(f):
    t = timeit.Timer(f)
    n, _ = t.autorange()
    runs = [t.timeit(n) / n for _ in range(10)]
    m = sum(runs) / len(runs)
    s = (sum((r - m) ** 2 for r in runs) / len(runs)) ** 0.5
    return m, s


def show(name, m, s):
    unit, k = ("ms", 1e3) if m >= 1e-3 else ("µs", 1e6)
    print(f"{name:<22} {m * k:9.2f} {unit} ± {s * k:7.2f} {unit}")


def samples(n):
    # Match MoonBit's Int32 wrap and signed remainder even at 2**20.
    i = np.arange(n, dtype=np.int32)
    return np.fmod(i * 7919 + 13, 1021) / 512.0 - 1.0


for n in COMPLEX:
    x = samples(2 * n)
    z = x[0::2] + 1j * x[1::2]
    show(f"complex n={n}", *measure(lambda: np.fft.fft(z, norm="ortho")))
for n in REAL:
    x = samples(n)
    show(f"real n={n}", *measure(lambda: np.fft.rfft(x)))
    y = np.fft.rfft(x)
    show(f"inverse n={n}", *measure(lambda: np.fft.irfft(y, n=n)))
