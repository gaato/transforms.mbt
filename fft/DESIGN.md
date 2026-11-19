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
| Radices | 4, 2, 3, 5, 7, generic odd; 4 first | pocketfft's set; radix 4 is fastest for powers of two |
| Large prime factors | Bluestein above a measured threshold, convolution length `next_smooth(2n − 1)` | O(n log n) for every n |
| Bluestein chirp | k² reduced modulo 2n in integers before rounding | πk²/n in floating point loses the phase for large k |
| Twiddles | `cospi_sinpi(p, q)`: exact reduction to [0, 1/4], minimax polynomials from mpmath | accuracy and principle 8 |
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

- Oracle: mpmath DFT at 50 digits, generated into tests by a script.
- Conventions: NumPy and SciPy (pocketfft) for scaling, layout and every
  DCT/DST type; SciPy and librosa for the STFT presets.
- Target: relative RMS error ≤ c·ε·log₂ n, with c set from pocketfft's
  measured error.
- Lengths: every n in 1–64, primes through Bluestein (101, 1009, 2003, …),
  2¹⁶.
- Properties: inverse round trip, Parseval, linearity.
- Backends: a hash of the outputs is the same on wasm-gc, js, native and
  wasm.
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

Every public type and signature is in place; bodies are `...` except the
complex views and the stream resets.

## Open decisions

- MDCT scaling: `Orthonormal` and `Unscaled` only, or also the conventions
  of specific codecs (Vorbis, AAC, FFmpeg).
- A shared `Stream` trait over the streaming types, like codecs' `Decode`,
  or methods only.
- Spectrogram layout: frame-major (stream-friendly, chosen) with
  `to_bin_major`, or bin-major like SciPy and librosa.
- When to publish the `Float` API.
- The Bluestein threshold and whether odd real lengths get dedicated passes:
  both from measurements.
