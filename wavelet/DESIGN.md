# gaato/wavelet design

## Scope

Discrete wavelets with PyWavelets' families and conventions: `Wavelet`
(db1–38, sym2–20, coif1–17, bior/rbio, dmey, Haar, custom filters), `dwt` /
`idwt`, `wavedec` / `waverec` (coarsest approximation first), `upcoef`,
`swt` / `iswt`, `mra` / `imra`, `dwtn` / `wavedecn` on a row-major `Grid`,
wavelet packets (`packet`) and `threshold`. CDF 5/3 and 9/7 are `bior2.2`
and `bior4.4`; a lifting implementation may serve them inside `dwt`, with
the filter bank's results, rather than as a separate API.

Out of scope: choosing a denoising threshold (needs a noise estimate:
statistics), best-basis search, continuous wavelets (`gaato/wavelet_cwt`),
and JPEG 2000's reversible integer 5/3 lifting with the rest of that
format (T.800 fixes its integer steps bit for bit, so the codec owns it).

## Filters

Generated into `internal/filters` by `scripts/gen_wavelet_filters.py`, not
copied: Daubechies, symlets and the biorthogonal families from the roots of
the Daubechies polynomial with mpmath, coiflets by Gauss–Newton on their
defining equations. Where a family's definition leaves a choice (the roots
a symlet keeps, how bior4.4, 5.5 and 6.8 split the polynomial and its
(1 + w) factors, where PyWavelets pads), the generator takes the one that
reproduces PyWavelets' table and fails if none does; each table holds the
doubles nearest to the exact filter.

dmey has no closed form: its 62 taps are PyWavelets' table (MIT), copied
with attribution in the generated file. That table is an FIR approximation,
orthonormal only to 2.2e-3, so dmey reconstructs to about 5e-3, as in
PyWavelets; the exact properties are tested without it.

## Conventions kept, and where this module differs

The convolution alignment, extension modes (including past one period),
coefficient lengths, `swt`'s circular alignment, `iswt`'s averaging,
`upcoef`, `wavefun`'s grid, the key order of `dwtn` and the packet's
frequency order are PyWavelets', pinned by the generated tests. On purpose
it differs in:

- **Levels past `dwt_max_level` raise.** PyWavelets warns and goes on.
- **`waverec` and `waverecn` cut to the original length.** The
  decomposition records it; PyWavelets returns one extra value after an odd
  length.
- **No `trim_approx`.** Every `SwtLevel` keeps its approximation; `iswt`
  reads only the coarsest one.
- **`swt`'s default level counts from `start_level`.** PyWavelets' default
  ignores it and then rejects its own level.
- **Custom wavelets are checked.** `from_filters` verifies perfect
  reconstruction and works out orthogonality and symmetry; PyWavelets
  takes the filters as they come and reports neither.
- **The packet tree keeps what the caller set.** Computing a missing node
  fills only absent siblings (PyWavelets recomputes both), and
  `reconstruct` leaves the tree as it was.

## Verification

- mpmath oracles for `dwt` (every mode, filters longer than the signal),
  `idwt`, `swt`, `upcoef` and `dwtn`, on the module's own filters, with
  PyWavelets checked against each at generation time.
- Perfect reconstruction for every wavelet in every mode, Parseval under
  `Periodization`, orthonormality of the tables, and a hash of output bits
  that must match on every backend.

## Open decisions

- A streaming DWT. No codec needs one now.
- A lifting path for bior2.2 and bior4.4, if speed asks for it.
