# gaato/fft design

## Scope

Transforms on a uniform grid built on the Fourier basis, and the operations
that are only those transforms applied: FFT of any length, real FFT,
DCT/DST I–IV, MDCT, windows, STFT and FFT convolution.

Out of scope, with where it belongs instead:

| Not here | Where |
|---|---|
| Mel filters, MFCC, other audio features | a features module (moonmel) |
| Filter design, resampling, Welch and other spectral estimators | a signal-processing module |
| Windows tied to one format (Vorbis power-sine) | that format's codec |
| File and stream I/O | gaato/codecs |
| NTT and exact arithmetic | a sibling module |
| Wavelets (DWT; CWT on top of this module), CQT, NUFFT | sibling modules in this repository |
| Griffin–Lim phase reconstruction | a later package on top of `stft` |
| Fourier series as mathematical objects | Luna-Flow (see below) |
| GPU | — |

## Principles

1. Transforms only; no I/O.
2. Depends on `moonbitlang/core` only, so a codec or a statistics library
   can use it without pulling in anything else.
3. Kernels are generic over a minimal `Real` trait (`Double`, `Float`); the
   public API is `Double`. Measured: the generic kernel costs nothing.
4. Complex values are interleaved in `FixedArray[Double]` (re, im, re, …).
   No complex type is exported: arrays of structs are 2–5× slower on native
   without `#valtype` and about 6× on js. Callers see their own type through
   a `ComplexCodec` view.
5. Every convention (scaling, output layout, window symmetry, STFT padding)
   is an explicit argument and named after NumPy/SciPy, or librosa where
   SciPy has no equivalent.
6. Streaming follows the `step` contract of gaato/codecs, over samples.
7. Speed tricks stay inside the kernels, in target-specific files where
   needed; no virtual packages.
8. The same input gives the same bits on every backend. Twiddles come from
   our own sin/cos polynomials on an exactly reduced rational argument, so
   no backend's `sin` or `cos` is called; the rest is IEEE arithmetic.

## Packages

```
internal/kernel  Real, twiddles, factorisation, Stockham passes, Bluestein
fft (root)       ComplexPlan, RealPlan, NdPlan, fft/ifft/rfft/irfft, fftn…,
                 fftfreq, fftshift, next_fast_len, ComplexCodec views, Status
r2r              DCT/DST I–IV (SciPy scaling and orthogonalize)
mdct             MDCT through DCT-IV, sine and KBD windows, Princen–Bradley
window           general windows, symmetric or periodic; overlap sums, COLA
stft             StftConfig (with SciPy and librosa presets), stft, istft,
                 streaming both ways
conv             convolve/correlate (full, same, valid), N-D, overlap-add
                 and overlap-save streams
```

Imports point one way: `kernel ← fft ← {r2r, window, conv}`,
`r2r ← mdct`, `window ← stft`.

## Algorithms

| Part | Choice | Why |
|---|---|---|
| Complex FFT | Stockham auto-sort, ping-ponging two buffers | no bit reversal; reads in order, which matters on wasm-gc and js |
| Radices | 4, 2, 3 specialised; 5, 7 and other odd radices through the generic O(r²) pass for now; 4 first | pocketfft's set; radix 4 is fastest for powers of two; dedicated 5 and 7 when measured |
| Large prime factors | Bluestein above a measured threshold, convolution length `next_smooth(2n − 1)` | O(n log n) for every n |
| Bluestein chirp | k² reduced modulo 2n in integers before rounding | πk²/n in floating point loses the phase for large k |
| Twiddles | `cospi_sinpi(p, q)`: exact integer reduction to an octant, one IEEE division to u in [0, 1/4], degree-6 polynomials in u² fitted with mpmath (`scripts/gen_fft_twiddle.py`) | accuracy and principle 8; Horner in doubles bottoms out near 1.2–1.5 ulp at any degree, measured 1.33 (sin) and 1.16 (cos) |
| Real FFT, even n | complex FFT of n/2 plus a post-twiddle | smaller than dedicated real passes, about as fast |
| Real FFT, odd n | complex FFT of n with zero imaginary parts | until a dedicated pass is measured to be worth it |
| Strided and N-D | gather each line into contiguous scratch, transform, scatter | kernels never see a stride |
| DCT/DST II, III | real FFT of n with Makhoul's pre/post-twiddles | |
| DCT/DST IV, MDCT | complex FFT of n/2 with twiddles | |
| DCT/DST I | real FFT of 2(n − 1) | |
| DST | matching DCT with alternated input signs and reversed output | |

Plans own their scratch; use one plan per caller at a time. MoonBit has
almost no shared-memory threads, so simplicity wins; copy a plan for
parallel use.

## Accuracy and verification

- Oracle: mpmath DFT at 40 digits, generated into tests by
  `scripts/gen_fft_tests.py` (exact dyadic inputs, so only the expected
  values are written out).
- Conventions: NumPy and SciPy (pocketfft) for scaling, layout and every
  DCT/DST type; SciPy and librosa for the STFT presets.
- Measure: RMS error over the checked bins relative to ‖x‖ (the spectrum's
  RMS by Parseval), in units of ε·log₂ n. Measured worst 0.29; NumPy's
  pocketfft on the same cases 0.37. The tests allow 0.6, about twice ours.
- Lengths: every n in 1–64 (all bins), and 100, 101, 127, 210, 1000, 1009,
  2003, 4096, 15015 = 3·5·7·11·13, 2¹⁶ (sampled bins), covering every pass
  and Bluestein; inverse and real transforms on subsets.
- Properties: inverse round trip, Parseval, linearity.
- Backends: one test hashes the bit patterns of many outputs and expects a
  fixed value on wasm-gc, js, native and wasm; it passes on all four
  (x86-64). A C compiler that contracts a·b + c into a fused multiply-add
  would break this on native; GCC does so by default where FMA is in the
  base ISA (AArch64). To check on ARM, and to pin with
  `-ffp-contract=off` if needed.
- Speed: against pocketfft on native; against a naive DFT and across
  lengths on wasm-gc and js.

## Consumers and Luna-Flow

- gaato/stats: periodograms, exact rank-test nulls by convolution,
  inversion of characteristic functions.
- Chebyshev and Clenshaw–Curtis quadrature (DCT-I).
- gaato/codecs audio (MDCT, windows).
- Luna-Flow: calculus-numerical's architecture RFC lists "Fourier series
  and the boundary with the FFT ecosystem" as a follow-up and treats the FFT
  as outside Luna-Flow. Its integration guide (linear-algebra
  `doc/manual/integration`) lets an independent library take part as it is,
  and puts an adapter in a small bridge package when neither side should
  depend on the other. This module stays core-only, so a bridge is the
  expected shape once the RFC defines the capability. A Luna-Flow
  `Complex[Double]` codec is a few lines a caller can write today.

## Status

Implemented and tested against the oracle: the kernel (twiddles,
factorisation, Stockham passes, Bluestein), `ComplexPlan`, `RealPlan`,
`NdPlan`, `fft`, `ifft`, `rfft`, `irfft`, `fftn`, `ifftn`, the frequency
helpers, `next_fast_len`, the complex views and the stream resets.

Still `...`: `rfftn`, `irfftn` and the packages `r2r`, `mdct`, `window`,
`stft` and `conv`. Not measured yet: speed.

## Open decisions

- MDCT scaling: `Orthonormal` and `Unscaled` only, or also the conventions
  of specific codecs (Vorbis, AAC, FFmpeg).
- A shared `Stream` trait over the streaming types, like codecs' `Decode`,
  or methods only.
- Spectrogram layout: frame-major (stream-friendly, chosen) with
  `to_bin_major`, or bin-major like SciPy and librosa.
- When to publish the `Float` API.
- The Bluestein threshold (now 100), dedicated radix-5 and radix-7 passes,
  and dedicated passes for odd real lengths: all from speed measurements.
- Bit identity on native AArch64 (see Accuracy and verification).
