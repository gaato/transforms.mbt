# gaato/wavelet design

## Scope

Discrete wavelets with PyWavelets' families and conventions: `Wavelet`
(db1–38, sym2–20, coif1–17, bior/rbio, dmey, Haar, custom filters), `dwt` /
`idwt`, `wavedec` / `waverec` (coarsest approximation first), `upcoef`,
`swt` / `iswt`, `mra` / `imra`, `dwtn` / `wavedecn` on a row-major `Grid`,
wavelet packets (`packet`), `threshold`, and the JPEG 2000 lifting
transforms (`lifting`: integer LeGall 5/3, CDF 9/7).

Out of scope: choosing a denoising threshold (needs a noise estimate:
statistics), best-basis search, continuous wavelets (`gaato/wavelet_cwt`),
JPEG 2000's tiling, quantisation and code-blocks (a codec).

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
- Whether `lifting` belongs here or in the JPEG 2000 codec. Here because
  the 5/3 and 9/7 lifting steps are standard wavelets, not format details.
- A streaming DWT for codecs.
