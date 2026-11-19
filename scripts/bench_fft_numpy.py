"""pocketfft (NumPy) on the lengths of bench/src/speed, for comparison.

Run pinned like the MoonBit benchmark:
  taskset -c 4 uv run --no-project --with numpy python -I scripts/bench_fft_numpy.py
"""

import timeit

import numpy as np

COMPLEX = [1024, 65536, 1048576, 6561, 15625, 16807, 15015, 97, 101, 1009, 10007]
REAL = [1024, 65536, 1048576, 6561, 1009]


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


for n in COMPLEX:
    x = (np.arange(2 * n) * 7919 + 13) % 1021 / 512.0 - 1.0
    z = x[0::2] + 1j * x[1::2]
    show(f"complex n={n}", *measure(lambda: np.fft.fft(z, norm="ortho")))
for n in REAL:
    x = (np.arange(n) * 7919 + 13) % 1021 / 512.0 - 1.0
    show(f"real n={n}", *measure(lambda: np.fft.rfft(x)))
