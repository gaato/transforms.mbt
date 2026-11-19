# gaato/wavelet_cwt design

## Scope

The continuous wavelet transform: PyWavelets' continuous families (gaus,
mexh, morl, cgau, cmor, shan, fbsp) and MATLAB's analytic ones (analytic
Morlet, generalized Morse, bump), with ψ in time and frequency, scale ↔
frequency, geometric scales, direct or FFT computation, explicit
normalisation across scales (L1, L2, or PyWavelets' scheme), the cone of
influence, and the single-integral inverse. The `stockwell` package holds
the S-transform and its exact inverse.

Out of scope: synchrosqueezing and ridge extraction (later, on top of
this), wavelet coherence and significance tests (statistics).

## Conventions

`cwt` defaults to the FFT method and L2 normalisation (Torrence and
Compo). `cwt_pywavelets` reproduces `pywt.cwt` exactly, including its
integrate-then-differentiate scheme, and is tested against it.

## Open decisions

- The module's name, now that it also holds the Stockwell transform, which
  is not a wavelet transform.
- The inverse: Morlet's single-integral formula only, or also a
  least-squares inverse on the given scales.
