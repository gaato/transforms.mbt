"""Generate the DCT/DST tests of gaato/fft from mpmath.

The eight transforms are evaluated at 40 digits from their definitions; the
scaled forms (norm, orthogonalize, inverse) follow SciPy's rules, and
generation fails unless scipy.fft.dct/idct/dst/idst agree, so the tests pin
SciPy's conventions. Inputs are exact dyadic doubles made by the same
formula in the tests. The check is the RMS error over the stored values
relative to the RMS of the expected ones, in units of eps*log2 n, against
TOL (about twice the worst measured).

Run: uv run --no-project --with mpmath --with scipy python -I scripts/gen_fft_r2r_tests.py
"""

import math
import pathlib

import mpmath as mp
import numpy as np
import scipy.fft as sf

mp.mp.dps = 40
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "fft/src/r2r/r2r_oracle_test.mbt"
TOL = 2.5
SQRT2 = mp.sqrt(2)


def mbt(x):
    r = repr(float(x))
    mant, sep, exp = r.partition("e")
    if sep and "." not in mant:
        r = f"{mant}.0e{exp}"
    return r


def value(i):
    return ((i * 7919 + 13) % 1021) / 512.0 - 1.0


def raw(kind, t, x, ks):
    n = len(x)
    pi = mp.pi
    out = []
    for k in ks:
        if kind == "dct" and t == 1:
            s = x[0] + (-1) ** k * x[n - 1] + 2 * sum(x[j] * mp.cos(pi * k * j / (n - 1)) for j in range(1, n - 1))
        elif kind == "dct" and t == 2:
            s = 2 * sum(x[j] * mp.cos(pi * k * (2 * j + 1) / (2 * n)) for j in range(n))
        elif kind == "dct" and t == 3:
            s = x[0] + 2 * sum(x[j] * mp.cos(pi * j * (2 * k + 1) / (2 * n)) for j in range(1, n))
        elif kind == "dct" and t == 4:
            s = 2 * sum(x[j] * mp.cos(pi * (2 * j + 1) * (2 * k + 1) / (4 * n)) for j in range(n))
        elif kind == "dst" and t == 1:
            s = 2 * sum(x[j] * mp.sin(pi * (k + 1) * (j + 1) / (n + 1)) for j in range(n))
        elif kind == "dst" and t == 2:
            s = 2 * sum(x[j] * mp.sin(pi * (k + 1) * (2 * j + 1) / (2 * n)) for j in range(n))
        elif kind == "dst" and t == 3:
            s = (-1) ** k * x[n - 1] + 2 * sum(x[j] * mp.sin(pi * (2 * k + 1) * (j + 1) / (2 * n)) for j in range(n - 1))
        else:
            s = 2 * sum(x[j] * mp.sin(pi * (2 * j + 1) * (2 * k + 1) / (4 * n)) for j in range(n))
        out.append(s)
    return out


INV = {1: 1, 2: 3, 3: 2, 4: 4}


def scaled(kind, t, x, norm, orth, inverse):
    """SciPy's scaled transform (all bins)."""
    n = len(x)
    algo = INV[t] if inverse else t
    if orth is None:
        orth = norm == "ortho"
    x = list(x)
    if orth:
        if kind == "dct" and algo == 1:
            x[0] *= SQRT2
            x[n - 1] *= SQRT2
        elif kind == "dct" and algo == 3:
            x[0] *= SQRT2
        elif kind == "dst" and algo == 3:
            x[n - 1] *= SQRT2
    y = raw(kind, algo, x, range(n))
    if orth:
        if kind == "dct" and algo == 1:
            y[0] /= SQRT2
            y[n - 1] /= SQRT2
        elif kind == "dct" and algo == 2:
            y[0] /= SQRT2
        elif kind == "dst" and algo == 2:
            y[n - 1] /= SQRT2
    f = {("dct", 1): 2 * (n - 1), ("dst", 1): 2 * (n + 1)}.get((kind, algo), 2 * n)
    if norm == "ortho":
        c = 1 / mp.sqrt(f)
    elif (norm == "backward") == inverse:
        c = mp.mpf(1) / f
    else:
        c = mp.mpf(1)
    return [v * c for v in y]


def scipy_ref(kind, t, x, norm, orth, inverse):
    fn = {("dct", False): sf.dct, ("dct", True): sf.idct, ("dst", False): sf.dst, ("dst", True): sf.idst}[(kind, inverse)]
    return fn(np.array(x, dtype=float), type=t, norm=norm, orthogonalize=orth)


def bins(n):
    if n <= 256:
        return list(range(n))
    picks = {0, 1, n // 2, n - 2, n - 1}
    picks.update(range(3, n, n // 16))
    return sorted(picks)


def ctor(kind, t):
    return f"{'Dct' if kind == 'dct' else 'Dst'}({['I', 'II', 'III', 'IV'][t - 1]})"


def opt(o):
    return "None" if o is None else f"Some({str(o).lower()})"


def block(kind, t, n, inverse, norm, orth, ks, exp):
    nm = {"backward": "Backward", "ortho": "Ortho", "forward": "Forward"}[norm]
    name = f"{'i' if inverse else ''}{kind}{t} n={n} {norm} orth={orth}"
    vals = ", ".join(mbt(v) for v in exp)
    return (
        f'///|\ntest "{name}" {{\n'
        f"  check_r2r({ctor(kind, t)}, {n}, {str(inverse).lower()}, {nm}, {opt(orth)}, "
        f"[{', '.join(map(str, ks))}], [{vals}])\n}}\n"
    )


def main():
    blocks = []
    # Accuracy: unscaled forward transforms.
    for kind in ("dct", "dst"):
        for t in (1, 2, 3, 4):
            for n in list(range(1, 21)) + [64, 101, 210, 1000]:
                if kind == "dct" and t == 1 and n < 2:
                    continue
                x = [mp.mpf(value(i)) for i in range(n)]
                ks = bins(n)
                exp = raw(kind, t, x, ks)
                ref = scipy_ref(kind, t, [value(i) for i in range(n)], "backward", None, False)
                scale = max(1.0, max(abs(float(v)) for v in exp))
                gap = max(abs(float(e) - ref[k]) for k, e in zip(ks, exp)) / scale
                if gap > 1e-12:
                    raise SystemExit(f"SciPy disagrees on {kind}{t} n={n}: {gap}")
                blocks.append(block(kind, t, n, False, "backward", None, ks, exp))
    # Conventions: every norm, orthogonalize setting and the inverses.
    for kind in ("dct", "dst"):
        for t in (1, 2, 3, 4):
            for n in (2, 3, 8, 9):
                xs = [value(i) for i in range(n)]
                x = [mp.mpf(v) for v in xs]
                for inverse in (False, True):
                    for norm in ("backward", "ortho", "forward"):
                        for orth in (None, True, False):
                            exp = scaled(kind, t, x, norm, orth, inverse)
                            ref = scipy_ref(kind, t, xs, norm, orth, inverse)
                            gap = max(abs(float(e) - r) for e, r in zip(exp, ref))
                            if gap > 1e-12:
                                raise SystemExit(
                                    f"SciPy disagrees on {'i' if inverse else ''}{kind}{t} n={n} {norm} orth={orth}: {gap}"
                                )
                            blocks.append(block(kind, t, n, inverse, norm, orth, list(range(n)), exp))
    header = (
        "// Generated by scripts/gen_fft_r2r_tests.py with mpmath; do not edit.\n\n"
        f"///|\nlet tolerance : Double = {mbt(TOL)}\n\n"
    )
    OUT.write_text(header + "\n".join(blocks))
    print(f"wrote {len(blocks)} cases to", OUT.relative_to(ROOT))


main()
