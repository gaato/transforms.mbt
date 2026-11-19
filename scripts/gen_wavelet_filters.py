"""Generate gaato/wavelet's filter tables from their definitions.

Daubechies wavelets, symlets and the biorthogonal (CDF) families all come
from the roots of the Daubechies polynomial
    P_l(y) = sum_{k<l} C(l-1+k, k) y^k,   y = sin^2(w/2),
found with mpmath at high precision. With the filter written as a
polynomial in w = e^{-iw}, each root y_i of P gives a pair of zeros
r, 1/r of w^2 - (2 - 4 y_i) w + 1; a filter keeps one of each pair (a
complex root and its conjugate together, so the coefficients stay real).

- dbN keeps the zeros outside the unit circle (minimum phase).
- symN keeps the choice that reproduces PyWavelets' table, found by trying
  every choice; the distance to the next best is printed, so the choice is
  not a near tie.
- biorNr.Nd splits (1 + w)^(Nr + Nd) and the roots of P_l,
  l = (Nr + Nd) / 2, between the reconstruction and the decomposition
  filter; each is scaled to sum sqrt 2. Usually the reconstruction filter
  takes (1 + w)^Nr, but bior5.5 and bior6.8 split the power otherwise
  (their filters have odd lengths), so the power, the roots and the
  placement in PyWavelets' zero-padded arrays are the ones that reproduce
  its tables, found by search (the spline variants give every root to the
  decomposition filter).
- coifN solves the coiflet equations (orthonormality, 2N vanishing moments
  of the wavelet, 2N - 1 of the scaling function about an integer centre)
  by Gauss-Newton, starting from PyWavelets' values.
- dmey has no closed form: it is PyWavelets' FIR table (MIT licence,
  Copyright (c) 2006-2012 Filip Wasilewski, (c) 2012- The PyWavelets
  Developers), copied as it is.

Every generated filter is checked for orthonormality or perfect
reconstruction and for its vanishing moments at the working precision, and
against PyWavelets 1.8.0; generation fails if any differs from PyWavelets
by more than MATCH. The tables hold the doubles nearest to the exact
values.

Run: uv run --no-project --with mpmath --with PyWavelets==1.8.0 python -I scripts/gen_wavelet_filters.py
"""

import itertools
import pathlib

import mpmath as mp
import pywt

mp.mp.dps = 60
ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "wavelet/src/internal/filters/filters_table.mbt"
MATCH = 1e-9
EXACT = mp.mpf(10) ** -40
SQRT2 = mp.sqrt(2)

BIOR = [
    (1, 1), (1, 3), (1, 5),
    (2, 2), (2, 4), (2, 6), (2, 8),
    (3, 1), (3, 3), (3, 5), (3, 7), (3, 9),
    (4, 4), (5, 5), (6, 8),
]


def mbt(x):
    r = repr(float(x))
    mant, sep, exp = r.partition("e")
    if sep and "." not in mant:
        r = f"{mant}.0e{exp}"
    return r


def poly_mul(a, b):
    out = [mp.mpc(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def daubechies_roots(l):
    """Roots of P_l, grouped so a group's zeros keep coefficients real:
    a real root alone, a complex root with its conjugate."""
    if l <= 1:
        return []
    coeffs = [mp.binomial(l - 1 + k, k) for k in range(l)]
    roots = mp.polyroots(coeffs[::-1], maxsteps=4000, extraprec=800)
    groups, used = [], [False] * len(roots)
    for i, y in enumerate(roots):
        if used[i]:
            continue
        used[i] = True
        if abs(mp.im(y)) < EXACT * 10**10:
            groups.append([mp.mpf(mp.re(y))])
            continue
        j = min(
            (j for j in range(len(roots)) if not used[j]),
            key=lambda j: abs(roots[j] - mp.conj(y)),
        )
        assert abs(roots[j] - mp.conj(y)) < EXACT * 10**10
        used[j] = True
        groups.append([y, roots[j]])
    return groups


def zero_pair(y):
    """The zeros r, 1/r in w of the factor for root y, |r| > 1 first."""
    b = 2 - 4 * y
    d = mp.sqrt(b * b - 4)
    r1, r2 = (b + d) / 2, (b - d) / 2
    return (r1, r2) if abs(r1) >= abs(r2) else (r2, r1)


def build(degree, zeros):
    """sqrt2 ((1 + w)/2)^degree prod (w - r)/(1 - r), ascending powers."""
    p = [mp.mpc(1)]
    for _ in range(degree):
        p = poly_mul(p, [mp.mpf(1) / 2, mp.mpf(1) / 2])
    for r in zeros:
        p = poly_mul(p, [-r / (1 - r), 1 / (1 - r)])
    out = []
    for c in p:
        assert abs(mp.im(c)) < EXACT
        out.append(SQRT2 * mp.re(c))
    return out


def orthogonal_from(n, choice, groups):
    zeros = []
    for outside, group in zip(choice, groups):
        for y in group:
            pair = zero_pair(y)
            zeros.append(pair[0] if outside else pair[1])
    return build(n, zeros)


def distance(h, reference):
    if len(h) != len(reference):
        return float("inf")
    return max(abs(float(a) - float(b)) for a, b in zip(h, reference))


def check_orthonormal(h, name):
    for m in range(len(h) // 2):
        s = mp.fsum(h[k] * h[k + 2 * m] for k in range(len(h) - 2 * m))
        assert abs(s - (1 if m == 0 else 0)) < EXACT, (name, m, s)
    assert abs(mp.fsum(h) - SQRT2) < EXACT, name


def check_moments(h, count, name, centre=None, alternating=True):
    """sum_k s_k (k - centre)^p h[k] = 0 for the moments asked for, relative
    to the size of the terms."""
    ps = range(count) if alternating else range(1, count)
    c = centre if centre is not None else 0
    for p in ps:
        terms = [
            ((-1) ** k if alternating else 1) * (k - c) ** p * h[k]
            for k in range(len(h))
        ]
        scale = mp.fsum(abs(t) for t in terms) or 1
        assert abs(mp.fsum(terms)) < EXACT * scale, (name, p)


def daubechies(n):
    groups = daubechies_roots(n)
    h = orthogonal_from(n, [True] * len(groups), groups)
    name = f"db{n}"
    check_orthonormal(h, name)
    check_moments(h, n, name)
    d = distance(h, pywt.Wavelet(name).rec_lo)
    assert d < MATCH, (name, d)
    return h, d


def symlet(n):
    groups = daubechies_roots(n)
    reference = pywt.Wavelet(f"sym{n}").rec_lo
    ranked = sorted(
        (distance(orthogonal_from(n, choice, groups), reference), choice)
        for choice in itertools.product([True, False], repeat=len(groups))
    )
    d, choice = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else float("inf")
    h = orthogonal_from(n, choice, groups)
    name = f"sym{n}"
    check_orthonormal(h, name)
    check_moments(h, n, name)
    assert d < MATCH, (name, d)
    assert runner_up > 1e-3, (name, runner_up)
    return h, d, runner_up


def coiflet(n):
    name = f"coif{n}"
    size = len(pywt.Wavelet(name).rec_lo)
    # The moment rows reach size^(2n - 1), about 10^66 for coif17; the
    # solve carries those digits on top of the working precision, or its
    # steps stall above EXACT.
    with mp.workdps(mp.mp.dps + int(2 * n * mp.log10(size)) + 10):
        h = solve_coiflet(n, name, size)
    centre = int(mp.nint(mp.fsum(k * h[k] for k in range(size)) / SQRT2))
    check_orthonormal(h, name)
    check_moments(h, 2 * n, name)
    check_moments(h, 2 * n, name, centre=centre, alternating=False)
    d = distance(h, pywt.Wavelet(name).rec_lo)
    assert d < MATCH, (name, d)
    return h, d


def solve_coiflet(n, name, size):
    sqrt2 = mp.sqrt(2)
    h = [mp.mpf(x) for x in pywt.Wavelet(name).rec_lo]
    centre = int(mp.nint(mp.fsum(k * h[k] for k in range(size)) / sqrt2))

    def residuals(h):
        r = [mp.fsum(h) - sqrt2]
        for m in range(size // 2):
            s = mp.fsum(h[k] * h[k + 2 * m] for k in range(size - 2 * m))
            r.append(s - (1 if m == 0 else 0))
        for p in range(2 * n):
            r.append(mp.fsum((-1) ** k * mp.mpf(k) ** p * h[k] for k in range(size)))
        for p in range(1, 2 * n):
            r.append(mp.fsum(mp.mpf(k - centre) ** p * h[k] for k in range(size)))
        return r

    def jacobian(h):
        rows = [[mp.mpf(1)] * size]
        for m in range(size // 2):
            row = [mp.mpf(0)] * size
            for k in range(size - 2 * m):
                row[k] += h[k + 2 * m]
                row[k + 2 * m] += h[k]
            rows.append(row)
        for p in range(2 * n):
            rows.append([(-1) ** k * mp.mpf(k) ** p for k in range(size)])
        for p in range(1, 2 * n):
            rows.append([mp.mpf(k - centre) ** p for k in range(size)])
        return rows

    for _ in range(40):
        r = residuals(h)
        rows = jacobian(h)
        # Scale each equation so the moment rows, with k^p up to
        # size^(2n - 1), do not swamp the others.
        scales = [max(abs(x) for x in row) for row in rows]
        a = mp.matrix([[x / s for x in row] for row, s in zip(rows, scales)])
        b = mp.matrix([-x / s for x, s in zip(r, scales)])
        step, _ = mp.qr_solve(a, b)
        h = [h[k] + step[k] for k in range(size)]
        largest = max(abs(step[k]) for k in range(size))
        if largest < EXACT:
            return h
    raise AssertionError(f"{name}: Gauss-Newton did not converge, step {largest}")


def symmetric_factor(y):
    """w (y - y_i) as a polynomial in w, y = (2 - w - 1/w) / 4."""
    return [mp.mpf(-1) / 4, (2 - 4 * y) / 4, mp.mpf(-1) / 4]


def spline_part(degree, roots):
    p = [mp.mpc(1)]
    for _ in range(degree):
        p = poly_mul(p, [1, 1])
    for y in roots:
        p = poly_mul(p, symmetric_factor(y))
    total = mp.fsum(p)
    out = []
    for c in p:
        assert abs(mp.im(c)) < EXACT
        out.append(SQRT2 * mp.re(c) / mp.re(total))
    return out


def placed(taps, length, reference):
    best = None
    for offset in range(length - len(taps) + 1):
        h = [mp.mpf(0)] * length
        h[offset : offset + len(taps)] = taps
        d = distance(h, reference)
        if best is None or d < best[0]:
            best = (d, h)
    return best


def check_perfect_reconstruction(rec, dec, name):
    """PyWavelets' alignment: dec_lo*rec_lo + dec_hi*rec_hi = 2 delta at
    length - 1, and the aliased terms cancel."""
    size = len(rec)
    dec_hi = [(-1) ** (size - 1 - i) * rec[i] for i in range(size)]
    rec_hi = [(-1) ** i * dec[i] for i in range(size)]
    for alias in (False, True):
        sign = [(-1) ** k if alias else 1 for k in range(size)]
        total = [mp.mpf(0)] * (2 * size - 1)
        for i in range(size):
            for j in range(size):
                total[i + j] += sign[i] * (dec[i] * rec[j] + dec_hi[i] * rec_hi[j])
        for k, v in enumerate(total):
            want = 2 if (not alias and k == size - 1) else 0
            assert abs(v - want) < EXACT, (name, alias, k, v)


def biorthogonal(nr, nd):
    name = f"bior{nr}.{nd}"
    w = pywt.Wavelet(name)
    length = len(w.rec_lo)
    groups = daubechies_roots((nr + nd) // 2)
    total = nr + nd
    best = None
    for power, split in itertools.product(
        range(total + 1),
        itertools.product([True, False], repeat=len(groups)),
    ):
        mine = [y for take, g in zip(split, groups) if take for y in g]
        rest = [y for take, g in zip(split, groups) if not take for y in g]
        rec_taps = spline_part(power, mine)
        dec_taps = spline_part(total - power, rest)
        if len(rec_taps) > length or len(dec_taps) > length:
            continue
        d_rec, rec = placed(rec_taps, length, w.rec_lo)
        d_dec, dec = placed(dec_taps, length, w.dec_lo)
        d = max(d_rec, d_dec)
        if best is None or d < best[0]:
            best = (d, rec, dec)
    d, rec, dec = best
    assert d < MATCH, (name, d)
    check_perfect_reconstruction(rec, dec, name)
    return rec, dec, d


def table(name, rows):
    lines = [f"let {name} : FixedArray[FixedArray[Double]] = ["]
    for row in rows:
        lines.append("  [")
        for x in row:
            lines.append(f"    {mbt(x)},")
        lines.append("  ],")
    lines.append("]")
    return "\n".join(lines)


def main():
    db, sym, coif, bior_rec, bior_dec = [], [], [], [], []
    for n in range(1, 39):
        h, d = daubechies(n)
        db.append(h)
        print(f"db{n}: {d:.1e} from PyWavelets")
    for n in range(2, 21):
        h, d, runner_up = symlet(n)
        sym.append(h)
        print(f"sym{n}: {d:.1e} from PyWavelets, next choice {runner_up:.1e}")
    for n in range(1, 18):
        h, d = coiflet(n)
        coif.append(h)
        print(f"coif{n}: {d:.1e} from PyWavelets")
    for nr, nd in BIOR:
        rec, dec, d = biorthogonal(nr, nd)
        bior_rec.append(rec)
        bior_dec.append(dec)
        print(f"bior{nr}.{nd}: {d:.1e} from PyWavelets")
    dmey = list(pywt.Wavelet("dmey").rec_lo)

    parts = [
        "// Generated by scripts/gen_wavelet_filters.py with mpmath; do not edit.",
        "// dmey_table is PyWavelets' table (MIT licence, Copyright (c) 2006-2012",
        "// Filip Wasilewski, (c) 2012- The PyWavelets Developers).",
        "",
        "///|",
        "/// Reconstruction low-pass filters of db1 … db38.",
        table("db_table", db),
        "",
        "///|",
        "/// Reconstruction low-pass filters of sym2 … sym20.",
        table("sym_table", sym),
        "",
        "///|",
        "/// Reconstruction low-pass filters of coif1 … coif17.",
        table("coif_table", coif),
        "",
        "///|",
        "/// The orders of `bior_rec_table` and `bior_dec_table`, in their order.",
        "let bior_orders : FixedArray[(Int, Int)] = ["
        + ", ".join(f"({nr}, {nd})" for nr, nd in BIOR)
        + "]",
        "",
        "///|",
        "/// Reconstruction low-pass filters of biorNr.Nd, zero-padded as",
        "/// PyWavelets stores them.",
        table("bior_rec_table", bior_rec),
        "",
        "///|",
        "/// Decomposition low-pass filters of biorNr.Nd, zero-padded as",
        "/// PyWavelets stores them.",
        table("bior_dec_table", bior_dec),
        "",
        "///|",
        "/// Reconstruction low-pass filter of dmey.",
        "let dmey_table : FixedArray[Double] = [",
        *[f"  {mbt(x)}," for x in dmey],
        "]",
        "",
    ]
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
