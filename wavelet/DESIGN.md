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

Generated into `internal/filters`, not copied: Daubechies by spectral
factorisation with mpmath (minimum-phase roots), symlets by the root choice
closest to linear phase, CDF biorthogonal from closed forms, each checked
against PyWavelets' tables. Coiflets need a nonlinear solve (mpmath
`findroot` from PyWavelets' values, then verified by their defining
moment conditions). dmey is a fixed FIR approximation with no closed form.

## Verification

- PyWavelets for every function's output layout, lengths and modes.
- Perfect reconstruction, orthogonality (Parseval under `Periodization`),
  vanishing moments of the generated filters at high precision.

## Open decisions

- dmey: generate an equivalent approximation, or take PyWavelets' table
  (MIT, with attribution).
- A streaming DWT. No codec needs one now.
