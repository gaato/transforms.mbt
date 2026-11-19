"""Generate the oracle tests of gaato/wavelet from mpmath.

The transforms are evaluated exactly (mpmath, 40 digits) from their
definitions, on the module's own filters (read from the generated
filters_table.mbt) and exact dyadic inputs made by the same formula in the
tests. Generation fails unless PyWavelets 1.8.0 agrees with each result to
1e-10 of its scale, so the tests pin PyWavelets' conventions (alignment,
extension, lengths, ordering). Each case carries its scale, the largest
sum of |filter tap * input| over its outputs; the tests measure the
largest error in units of eps times that scale, against tolerances about
twice the worst measured.

Run: uv run --no-project --with mpmath --with PyWavelets==1.8.0 python -I scripts/gen_wavelet_tests.py
"""

import pathlib
import re

import mpmath as mp
import numpy as np
import pywt

mp.mp.dps = 40
ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLE = ROOT / "wavelet/src/internal/filters/filters_table.mbt"
OUT = ROOT / "wavelet/src/wavelet_oracle_test.mbt"
PACKET_OUT = ROOT / "wavelet/src/packet/packet_oracle_test.mbt"
AGREE = 1e-10
TOL_DWT = 5.0
TOL_IDWT = 2.0
TOL_SWT = 2.0
TOL_UPCOEF = 1.5
TOL_ND = 1.0

MODES = [
    "zero", "constant", "symmetric", "reflect", "periodic", "smooth",
    "antisymmetric", "antireflect", "periodization",
]
MBT_MODES = [
    "Zero", "Edge", "Symmetric", "Reflect", "Periodic", "Smooth",
    "Antisymmetric", "Antireflect", "Periodization",
]
BIOR = [
    (1, 1), (1, 3), (1, 5), (2, 2), (2, 4), (2, 6), (2, 8),
    (3, 1), (3, 3), (3, 5), (3, 7), (3, 9), (4, 4), (5, 5), (6, 8),
]


def mbt(x):
    r = repr(float(x))
    mant, sep, exp = r.partition("e")
    if sep and "." not in mant:
        r = f"{mant}.0e{exp}"
    return r


def array(xs):
    return "[" + ", ".join(mbt(x) for x in xs) + "]"


def value(i):
    return ((i * 7919 + 13) % 1021) / 512.0 - 1.0


def signal(n, offset=0):
    return [value(i + offset) for i in range(n)]


def read_tables():
    text = TABLE.read_text()
    tables = {}
    for name in ["db_table", "sym_table", "coif_table", "bior_rec_table",
                 "bior_dec_table"]:
        block = re.search(rf"let {name} [^=]*= \[\n(.*?)\n\]", text, re.S).group(1)
        rows = re.findall(r"\[\n(.*?)\n  \]", block, re.S)
        tables[name] = [[float(v) for v in re.findall(r"[-0-9.e]+(?=,)", r)] for r in rows]
    block = re.search(r"let dmey_table [^=]*= \[\n(.*?)\n\]", text, re.S).group(1)
    tables["dmey_table"] = [float(v) for v in re.findall(r"[-0-9.e]+(?=,)", block)]
    return tables


TABLES = read_tables()


def filters(name):
    """The module's four filters for a PyWavelets name, as doubles."""
    def scaling(h):
        f = len(h)
        return (
            [h[f - 1 - i] for i in range(f)],
            [(-h[i] if (f - 1 - i) % 2 else h[i]) for i in range(f)],
            list(h),
            [(-h[f - 1 - i] if i % 2 else h[f - 1 - i]) for i in range(f)],
        )

    def pair(rec, dec):
        f = len(rec)
        return (
            list(dec),
            [(-rec[i] if (f - 1 - i) % 2 else rec[i]) for i in range(f)],
            list(rec),
            [(-dec[i] if i % 2 else dec[i]) for i in range(f)],
        )

    if name == "haar":
        return scaling(TABLES["db_table"][0])
    if name == "dmey":
        return scaling(TABLES["dmey_table"])
    for prefix, table, first in [("db", "db_table", 1), ("sym", "sym_table", 2),
                                 ("coif", "coif_table", 1)]:
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return scaling(TABLES[table][int(name[len(prefix):]) - first])
    nr, nd = (int(c) for c in name[4:].split("."))
    i = BIOR.index((nr, nd))
    rec, dec = TABLES["bior_rec_table"][i], TABLES["bior_dec_table"][i]
    if name.startswith("bior"):
        return pair(rec, dec)
    return pair(dec[::-1], rec[::-1])


def custom(name):
    dec_lo, dec_hi, rec_lo, rec_hi = filters(name)
    return pywt.Wavelet(name, filter_bank=(dec_lo, dec_hi, rec_lo, rec_hi))


def extended(x, mode, left, right):
    """Exact extension, PyWavelets' definitions (mode not periodization)."""
    n = len(x)
    x = [mp.mpf(v) for v in x]
    e = [mp.mpf(0)] * left + x + [mp.mpf(0)] * right
    if mode == "smooth" and n < 2:
        mode = "constant"
    if mode == "antireflect":
        le, pos = x[0], left - 1
        while pos >= 0:
            tmp, k = le, 1
            while k < n and pos >= 0:
                tmp = le - (x[k] - x[0]); e[pos] = tmp; pos -= 1; k += 1
            le, k = tmp, 1
            while k < n and pos >= 0:
                tmp = le + (x[n - 1 - k] - x[n - 1]); e[pos] = tmp; pos -= 1; k += 1
            le = tmp
        re_, pos = x[n - 1], left + n
        while pos < len(e):
            tmp, k = re_, 1
            while k < n and pos < len(e):
                tmp = re_ - (x[n - 1 - k] - x[n - 1]); e[pos] = tmp; pos += 1; k += 1
            re_, k = tmp, 1
            while k < n and pos < len(e):
                tmp = re_ + (x[k] - x[0]); e[pos] = tmp; pos += 1; k += 1
            re_ = tmp
        return e

    def at(p):
        if mode == "zero":
            return mp.mpf(0)
        if mode == "constant":
            return x[0] if p < 0 else x[n - 1]
        if mode == "smooth":
            if p < 0:
                return x[0] + (-p) * (x[0] - x[1])
            return x[n - 1] + (p - n + 1) * (x[n - 1] - x[n - 2])
        if mode in ("symmetric", "antisymmetric"):
            m = p % (2 * n)
            if m < n:
                return x[m]
            v = x[2 * n - 1 - m]
            return v if mode == "symmetric" else -v
        if mode == "reflect":
            period = 2 * n - 2
            m = p % period
            return x[m] if m < n else x[period - m]
        if mode == "periodic":
            return x[p % n]
        raise ValueError(mode)

    for i in range(left):
        e[i] = at(i - left)
    for i in range(right):
        e[left + n + i] = at(n + i)
    return e


def dwt_band(x, f, mode):
    """(outputs, scale): exact coefficients and the largest sum |f x|."""
    n, size = len(x), len(f)
    out, scale = [], mp.mpf(0)
    if mode == "periodization":
        xp = [mp.mpf(v) for v in x] + ([mp.mpf(x[-1])] if n % 2 else [])
        np_ = len(xp)
        for o in range((n + 1) // 2):
            terms = [f[j] * xp[(size // 2 + 2 * o - j) % np_] for j in range(size)]
            out.append(mp.fsum(terms))
            scale = max(scale, mp.fsum(abs(t) for t in terms))
        return out, scale
    pad = size - 1
    e = extended(x, mode, pad, pad)
    for o in range((n + size - 1) // 2):
        i = pad + 2 * o + 1
        terms = [f[j] * e[i - j] for j in range(size)]
        out.append(mp.fsum(terms))
        scale = max(scale, mp.fsum(abs(t) for t in terms))
    return out, scale


def idwt_ref(a, d, lo, hi, mode):
    n, f = len(a), len(lo)
    half = f // 2
    scale = mp.mpf(0)
    if mode == "periodization":
        out = [mp.mpf(0)] * (2 * n)
        sums = [mp.mpf(0)] * (2 * n)
        start, shift = f // 4, 1 if half % 2 == 0 else 0
        for c, g in ((a, lo), (d, hi)):
            for i in range(n):
                m = (2 * i + shift - 2 * start) % (2 * n)
                for par, idx in ((0, m), (1, (m + 1) % (2 * n))):
                    terms = [g[2 * j + par] * c[(i - j) % n] for j in range(half)]
                    out[idx] += mp.fsum(terms)
                    sums[idx] += mp.fsum(abs(t) for t in terms)
        return out, max(sums)
    out = [mp.mpf(0)] * (2 * n - f + 2)
    sums = [mp.mpf(0)] * len(out)
    for c, g in ((a, lo), (d, hi)):
        for t in range(n - half + 1):
            i = t + half - 1
            for par in (0, 1):
                terms = [g[2 * j + par] * c[i - j] for j in range(half)]
                out[2 * t + par] += mp.fsum(terms)
                sums[2 * t + par] += mp.fsum(abs(t_) for t_ in terms)
    return out, max(sums)


def swt_pass(x, f, level):
    n, step = len(x), 1 << (level - 1)
    half = len(f) * step // 2
    out, scale = [], mp.mpf(0)
    for o in range(n):
        terms = [f[t] * x[(half + o - t * step) % n] for t in range(len(f))]
        out.append(mp.fsum(terms))
        scale = max(scale, mp.fsum(abs(t) for t in terms))
    return out, scale


def upsample_full(c, g):
    n, f = len(c), len(g)
    out = [mp.mpf(0)] * (2 * n + f - 2)
    sums = [mp.mpf(0)] * len(out)
    for k in range(n):
        for m in range(f):
            out[2 * k + m] += g[m] * c[k]
            sums[2 * k + m] += abs(g[m] * c[k])
    return out, max(sums)


def close(ours, theirs, scale, what):
    theirs = np.asarray(theirs, dtype=float)
    assert len(ours) == len(theirs), (what, len(ours), len(theirs))
    worst = max((abs(float(a) - b) for a, b in zip(ours, theirs)), default=0.0)
    assert worst <= AGREE * float(scale) + 1e-300, (what, worst, float(scale))


DWT_WAVELETS = ["haar", "db3", "sym4", "coif1", "bior3.5", "rbio2.4", "dmey"]
DWT_LENGTHS = [1, 2, 5, 13]


def dwt_cases():
    rows = []
    for name in DWT_WAVELETS:
        dec_lo, dec_hi, _, _ = filters(name)
        w = custom(name)
        for m, mode in enumerate(MODES):
            for n in DWT_LENGTHS:
                if n == 1 and mode in ("reflect", "antireflect"):
                    continue
                x = signal(n, offset=n)
                a, sa = dwt_band(x, [mp.mpf(v) for v in dec_lo], mode)
                d, sd = dwt_band(x, [mp.mpf(v) for v in dec_hi], mode)
                ca, cd = pywt.dwt(np.array(x), w, mode=mode)
                close(a, ca, sa, (name, mode, n, "a"))
                close(d, cd, sd, (name, mode, n, "d"))
                rows.append(
                    f'  ("{name}", {m}, {n}, {mbt(max(sa, sd))}, {array(a)}, {array(d)}),'
                )
    return rows


IDWT_WAVELETS = ["haar", "db3", "sym4", "bior3.5", "rbio2.4", "coif2"]


def idwt_cases():
    rows = []
    for name in IDWT_WAVELETS:
        _, _, rec_lo, rec_hi = filters(name)
        w = custom(name)
        f = len(rec_lo)
        for m, mode in [(2, "symmetric"), (8, "periodization")]:
            for n in sorted({f // 2, f // 2 + 3, 1, 4}):
                if mode != "periodization" and n < f // 2:
                    continue
                a, d = signal(n, offset=3 * n), signal(n, offset=5 * n + 1)
                out, scale = idwt_ref(
                    [mp.mpf(v) for v in a], [mp.mpf(v) for v in d],
                    [mp.mpf(v) for v in rec_lo], [mp.mpf(v) for v in rec_hi], mode)
                theirs = pywt.idwt(np.array(a), np.array(d), w, mode=mode)
                close(out, theirs, scale, (name, mode, n))
                rows.append(
                    f'  ("{name}", {m}, {n}, {mbt(scale)}, {array(out)}),')
    return rows


SWT_WAVELETS = ["haar", "db2", "sym3", "bior2.2"]


def swt_cases():
    rows = []
    n = 16
    for name in SWT_WAVELETS:
        dec_lo, dec_hi, _, _ = filters(name)
        w = custom(name)
        for norm in (False, True):
            for start in (0, 1):
                level = 2
                x = signal(n, offset=7)
                sf = 1 / np.sqrt(2) if norm else 1.0
                lo = [mp.mpf(v * sf) for v in dec_lo]
                hi = [mp.mpf(v * sf) for v in dec_hi]
                data = [mp.mpf(v) for v in x]
                levels, scale = [], mp.mpf(0)
                for i in range(start + 1, start + level + 1):
                    d, s1 = swt_pass(data, hi, i)
                    a, s2 = swt_pass(data, lo, i)
                    scale = max(scale, s1, s2)
                    levels.append((a, d))
                    data = a
                levels.reverse()
                theirs = pywt.swt(np.array(x), w, level=level, start_level=start,
                                  norm=norm)
                for (a, d), (ta, td) in zip(levels, theirs):
                    close(a, ta, scale, (name, norm, start))
                    close(d, td, scale, (name, norm, start))
                flat = [v for a, d in levels for v in a + d]
                rows.append(
                    f'  ("{name}", {str(norm).lower()}, {start}, {mbt(scale)}, {array(flat)}),')
    return rows


def upcoef_cases():
    rows = []
    for name in ["db2", "bior2.2", "coif1"]:
        _, _, rec_lo, rec_hi = filters(name)
        w = custom(name)
        for part in ("a", "d"):
            for level in (1, 3):
                c = signal(5, offset=11)
                out = [mp.mpf(v) for v in c]
                scale = mp.mpf(0)
                for i in range(level):
                    g = rec_hi if (part == "d" and i == 0) else rec_lo
                    out, s = upsample_full(out, [mp.mpf(v) for v in g])
                    # Later levels see earlier errors through their filters:
                    # carry the scale through the convolution.
                    scale = s if i == 0 else scale * sum(abs(v) for v in g) + s
                theirs = pywt.upcoef(part, np.array(c), w, level=level)
                close(out, theirs, scale, (name, part, level))
                rows.append(
                    f'  ("{name}", {str(part == "a").lower()}, {level}, {mbt(scale)}, {array(out)}),')
    return rows


def dwtn_cases():
    """2-D dwtn on a 5 x 6 grid: rows then columns, exact composition."""
    rows = []
    shape = (5, 6)
    x = signal(30, offset=13)
    grid = np.array(x).reshape(shape)
    for name, mode in [("db2", "symmetric"), ("bior2.2", "periodization"),
                       ("haar", "smooth")]:
        dec_lo, dec_hi, _, _ = filters(name)
        w = custom(name)
        lo = [mp.mpf(v) for v in dec_lo]
        hi = [mp.mpf(v) for v in dec_hi]
        theirs = pywt.dwtn(grid, w, mode=mode)
        flat, scale = [], mp.mpf(0)
        for key in ("aa", "ad", "da", "dd"):
            f0 = lo if key[0] == "a" else hi
            f1 = lo if key[1] == "a" else hi
            # Along axis 0 first, then axis 1, as PyWavelets does.
            cols = []
            s0 = mp.mpf(0)
            for c in range(shape[1]):
                col, s = dwt_band([grid[r, c] for r in range(shape[0])], f0, mode)
                cols.append(col)
                s0 = max(s0, s)
            m0 = len(cols[0])
            out = []
            for r in range(m0):
                row, s = dwt_band_exact([cols[c][r] for c in range(shape[1])], f1, mode)
                out.append(row)
                scale = max(scale, s0 * sum(abs(v) for v in f1) + s)
            close([v for row in out for v in row], theirs[key].ravel(), scale,
                  (name, mode, key))
            flat.extend(v for row in out for v in row)
        m = MODES.index(mode)
        rows.append(f'  ("{name}", {m}, {mbt(scale)}, {array(flat)}),')
    return rows


def dwt_band_exact(x, f, mode):
    """dwt_band on exact (mpf) inputs: the extension is exact too."""
    return dwt_band(x, f, mode)


def wavefun_cases():
    rows = []
    for name, level, rec in [("db2", 3, False), ("coif1", 2, False),
                             ("bior2.2", 3, False), ("bior2.2", 3, True),
                             ("rbio1.3", 2, True)]:
        w = custom(name)
        w.orthogonal = name.startswith(("db", "coif"))
        w.biorthogonal = True
        if not w.orthogonal:
            # PyWavelets flips ψ's sign by the builtin's vanishing moments,
            # which a filter-bank wavelet does not carry.
            ref = pywt.Wavelet(name)
            got = ref.wavefun(level=level)
        else:
            got = w.wavefun(level=level)
        if w.orthogonal:
            phi, psi, x = got
        else:
            phi_d, psi_d, phi_r, psi_r, x = got
            phi, psi = (phi_r, psi_r) if rec else (phi_d, psi_d)
        rows.append(
            f'  ("{name}", {level}, {str(rec).lower()}, {array(phi)}, {array(psi)}, {array(x)}),')
    return rows


def main():
    parts = [
        "// Generated by scripts/gen_wavelet_tests.py with mpmath; do not edit.",
        "",
        "///|",
        f"let tol_dwt : Double = {mbt(TOL_DWT)}",
        "",
        "///|",
        f"let tol_idwt : Double = {mbt(TOL_IDWT)}",
        "",
        "///|",
        f"let tol_swt : Double = {mbt(TOL_SWT)}",
        "",
        "///|",
        f"let tol_upcoef : Double = {mbt(TOL_UPCOEF)}",
        "",
        "///|",
        f"let tol_nd : Double = {mbt(TOL_ND)}",
        "",
        "///|",
        "/// (wavelet, mode index, signal length, scale, approx, detail)",
        "let dwt_oracle : Array[(String, Int, Int, Double, FixedArray[Double], FixedArray[Double])] = [",
        *dwt_cases(),
        "]",
        "",
        "///|",
        "/// (wavelet, mode index, coefficient length, scale, signal)",
        "let idwt_oracle : Array[(String, Int, Int, Double, FixedArray[Double])] = [",
        *idwt_cases(),
        "]",
        "",
        "///|",
        "/// (wavelet, norm, start level, scale, levels coarsest first as",
        "/// approx then detail, 16 values each); level 2 on 16 values",
        "let swt_oracle : Array[(String, Bool, Int, Double, FixedArray[Double])] = [",
        *swt_cases(),
        "]",
        "",
        "///|",
        "/// (wavelet, approximation part, level, scale, result) for 5 values",
        "let upcoef_oracle : Array[(String, Bool, Int, Double, FixedArray[Double])] = [",
        *upcoef_cases(),
        "]",
        "",
        "///|",
        "/// (wavelet, mode index, scale, subbands aa ad da dd row-major) on 5 x 6",
        "let dwtn_oracle : Array[(String, Int, Double, FixedArray[Double])] = [",
        *dwtn_cases(),
        "]",
        "",
        "///|",
        "/// PyWavelets' wavefun: (wavelet, level, reconstruction, phi, psi, x)",
        "let wavefun_reference : Array[(String, Int, Bool, FixedArray[Double], FixedArray[Double], FixedArray[Double])] = [",
        *wavefun_cases(),
        "]",
        "",
    ]
    OUT.write_text("\n".join(parts))
    print(f"wrote {OUT}")
    write_packet()


def write_packet():
    """Packet nodes from PyWavelets, which composes dwt exactly as the
    module does, so they are compared to the same tolerance as dwt."""
    x = signal(24, offset=29)
    wp = pywt.WaveletPacket(np.array(x), custom("db2"), mode="symmetric",
                            maxlevel=3)
    rows = [f'  ("{p}", {array(wp[p].data)}),' for p in ["a", "d", "ad", "dd", "dad", "aaa"]]
    freq = [n.path for n in wp.get_level(3, order="freq")]
    parts = [
        "// Generated by scripts/gen_wavelet_tests.py from PyWavelets; do not edit.",
        "",
        "///|",
        "/// db2, symmetric, 24 values: (path, PyWavelets' node data)",
        "let packet_nodes : Array[(String, FixedArray[Double])] = [",
        *rows,
        "]",
        "",
        "///|",
        "/// PyWavelets' frequency order of level 3",
        "let packet_frequency_order : Array[String] = ["
        + ", ".join(f'"{p}"' for p in freq) + "]",
        "",
    ]
    PACKET_OUT.write_text("\n".join(parts))
    print(f"wrote {PACKET_OUT}")


if __name__ == "__main__":
    main()
