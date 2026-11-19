# transforms.mbt design

The repository holds one module per family of transforms on uniform grids.
This page fixes what they share; each module's `DESIGN.md` covers the rest.

| Module | Depends on | Contents |
|---|---|---|
| `gaato/fft` | core | FFT, real FFT, DCT/DST I–IV, MDCT, windows, STFT, FFT convolution |
| `gaato/wavelet` | core | discrete wavelets: families, DWT, multilevel, stationary, MRA, N-D, packets |
| `gaato/wavelet_cwt` | core, `gaato/fft` | continuous wavelet transform, Stockwell transform |

## Shared conventions

- Each module depends on `moonbitlang/core` and, at most, on modules of
  this repository, so a codec or a statistics library can use one without
  pulling in anything else. `gaato/wavelet` does not need the FFT and does
  not depend on it.
- Values are `Double`. Complex values are interleaved in
  `FixedArray[Double]`; no module exports a complex type. Kernels may be
  generic over a minimal real trait; public APIs are `Double`.
- Every convention is an explicit, named argument, with the reference
  library's name and default where one exists: NumPy and SciPy for Fourier
  transforms, PyWavelets for discrete wavelets and `pywt.cwt`, MATLAB for
  the analytic continuous wavelets, librosa for the STFT preset.
- Boundary extension has one set of names across modules, describing the
  result: `Zero`, `Edge`, `Symmetric` (half-sample), `Reflect`
  (whole-sample), `Periodic`, and the wavelet-only `Smooth`,
  `Antisymmetric`, `Antireflect`, `Periodization`. PyWavelets' "constant"
  is `Edge` and numpy's "constant" is `Zero`; the enums document each
  mapping.
- Each module has one error type, raised when a plan or call starts and
  never inside a kernel. Misuse raises too, as in NumPy, unlike gaato/codecs
  (which aborts on misuse).
- Enums that may grow are `#non_exhaustive`, so adding a variant after
  publishing breaks no caller; closed sets stay exhaustive.
- Results whose storage order is an implementation choice hide their data.
- Streaming types follow the `step` contract of gaato/codecs (`Status`,
  `last_consumed`, `last_produced`, `reset`), over samples, with the same
  piecewise tests.
- Results are checked against a high-precision oracle (mpmath) generated
  into tests, and against the reference library for conventions.
- The same input gives the same bits on every backend: no backend `sin`,
  `cos`, `exp` or `log` inside a transform; constants and coefficient
  tables are generated.
