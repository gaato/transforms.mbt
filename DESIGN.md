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
- Each module has one error type, its subpackages' included, raised when a
  plan or call starts and never inside a kernel. Misuse raises too, as in
  NumPy, unlike gaato/codecs (which aborts on misuse). The constructors are
  shared where they mean the same: `InvalidParameter(name~, reason~)` names
  the argument as the signature does, `InvalidAxis`, `InvalidDimension` and
  `ShapeMismatch` carry the numbers. Callers branch on the constructor and
  its numbers; a `reason` is text for people and may change.
- N-dimensional inputs are a row-major values array with a shape, as in
  NumPy; complex ones stay so, since interleaving makes them twice as many
  as the cells. A real result whose shape is not the input's is a `Grid`
  (shape and data, checked when built), never a tuple.
- A result that an inverse takes (a spectrogram, a scalogram, a
  decomposition) can be built and edited by the caller, so a transform can
  be masked, thresholded or denoised and then inverted. Where its validity
  depends on things it does not carry (band lengths depend on the wavelet
  and mode), the inverse checks it.
- Enums that may grow are `#non_exhaustive`, so adding a variant after
  publishing breaks no caller; closed sets stay exhaustive.
- Results whose storage order is an implementation choice hide their data.
- Streaming types follow the `step` contract of gaato/codecs (`Status`,
  `last_consumed`, `last_produced`, `reset`, errors that stick until
  `reset`), over samples, with the same piecewise tests. A stream that
  writes whole frames says how much room one needs (`room_needed`), as
  gaato/codec_image does for rows.

- Results are checked against a high-precision oracle (mpmath) generated
  into tests, and against the reference library for conventions.
- The same input gives the same bits on every backend: no backend `sin`,
  `cos`, `exp` or `log` inside a transform; constants and coefficient
  tables are generated.
