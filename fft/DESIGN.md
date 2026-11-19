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
| Radices | 4, 2, 3, 5, 7 specialised (constants generated with mpmath); other odd radices up to 100 through a generic pass pairing j with r − j over a table of r roots; 4 first | pocketfft's set; the generic O(r²) pass made 5⁶ and 7⁵ 30 times slower than pocketfft before 5 and 7 had their own |
| Bounds checks in the passes | none (`unsafe_get`/`unsafe_set`): the plan fixes every index | 10–20% on native; the oracle and hash tests cover every pass |
| Large prime factors | Bluestein above a measured threshold, convolution length `next_smooth(2n − 1)` | O(n log n) for every n |
| Bluestein chirp | k² reduced modulo 2n in integers before rounding | πk²/n in floating point loses the phase for large k |
| Elementary functions in windows | the kernel's `cospi_sinpi_real` (exact reduction of a double modulo 2) and `exp` (Cody–Waite reduction, degree-9 polynomial from `scripts/gen_fft_exp.py`, measured 0.96 ulp) | principle 8 reaches the windows too |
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
- Streams: the same input split into pieces of 1, 16 and arbitrary
  samples gives the same output as one call, as the codecs'
  `decode_in_pieces` checks.
- Backends: one test hashes the bit patterns of many outputs and expects a
  fixed value on wasm-gc, js, native and wasm; it passes on all four
  (x86-64). A C compiler that contracts a·b + c into a fused multiply-add
  would break this on native; GCC does so by default where FMA is in the
  base ISA (AArch64). To check on ARM, and to pin with
  `-ffp-contract=off` if needed.
- Speed: against pocketfft on native; against a naive DFT and across
  lengths on wasm-gc and js.

## Consumers and Luna-Flow

- gaato/stats, the first expected user: periodograms, exact rank-test
  nulls by convolution, inversion of characteristic functions.
- Chebyshev and Clenshaw–Curtis quadrature: the real users of `r2r`
  (DCT-I).
- gaato/codecs, only for lossy audio (AAC, Vorbis, Opus CELT, MP3): `mdct`
  and `window`, one call per frame, within the formats' error bounds. No
  audio codec is planned yet. Images do not use this module: JPEG's 8×8
  transforms must match libjpeg's integer steps bit for bit, and WebP,
  AVIF and HEIC specify integer transforms; so `r2r` has no 8×8 special
  case. Byte-stream compression uses no transforms.
- Luna-Flow: calculus-numerical's architecture RFC lists "Fourier series
  and the boundary with the FFT ecosystem" as a follow-up and treats the FFT
  as outside Luna-Flow. Its integration guide (linear-algebra
  `doc/manual/integration`) lets an independent library take part as it is,
  and puts an adapter in a small bridge package when neither side should
  depend on the other. This module stays core-only, so a bridge is the
  expected shape once the RFC defines the capability. A Luna-Flow
  `Complex[Double]` codec is a few lines a caller can write today: its
  struct is `pub(all)` with `re` and `im`, and its `float_backend.pack`
  uses the same interleaved layout. (Checked against luna-complex 0.3.2
  and linear-algebra 0.5.3.)
- Where the conventions differ, on purpose. Luna-Flow returns
  `Result` with a struct of a kind and a message, and avoids `suberror`;
  this module raises, as gaato/stats and MoonBit's core do, and a bridge
  turns a call into a `Result` with one `try`. The idea it shares is that
  the kind (here the constructor and its numeric fields) is what callers
  branch on, and the text may change. Luna-Flow also rejects a bundled
  `Real` trait; this module's `Real` lives in `internal/kernel`, so the
  question only arises if the `Float` API is published.

## Contracts shared with gaato/codecs

- Streaming types follow the codecs' `step` rules (`Status`,
  `last_consumed`, `last_produced`, `reset`) as methods. There is no shared
  `Stream` trait: codecs drive plans frame by frame and would not use one,
  and a trait can be added later without breaking callers.
- A stream that writes whole units (`StftStream`, whole frames) follows
  gaato/codec_image, which writes whole rows: `NeedMoreOutput` means the
  next unit does not fit, and `room_needed` says how many values it takes,
  so a caller cannot spin on too small a slice. The other streams write
  sample by sample and progress with any room.
- Errors stick (codecs' rule 4): once `IstftStream` raises, every later
  call raises the same error, consuming and writing nothing, until
  `reset`. The convolution streams and `StftStream` cannot fail once
  built. There is no `memory_usage`: the codecs bound memory against
  untrusted input, and here memory is fixed by the configuration.
- Unlike the codecs, which raise only for malformed input and abort on
  misuse, this module raises `FftError` for misuse too (a bad length,
  stride or parameter), as NumPy and SciPy do: in numerical code the
  arguments are often computed, and a caller can recover.
- Enums that may grow (`Window`, `Padding`, `Scaling`, `conv.Method`,
  `FftError`) are `#non_exhaustive`; closed sets (`Norm`, `Status`,
  `conv.Mode`, `r2r.Kind`, `Transform`, `Symmetry`, `mdct.Scale`) are not.
  `mdct.Scale` stays `Orthonormal` and `Unscaled`: a codec's constant factor
  folds into its window.
- Result types whose storage order is an implementation choice
  (`Spectrogram`) hide their data behind `at` and explicit copies, and
  can be built (`from_frames`, `from_bin_major`) and written (`set`), so a
  masked or denoised spectrogram can be inverted. A spectrogram records
  its fft_len and whether it is one-sided: the two kinds can have the same
  number of bins and invert differently (`istft`, `istft_complex`).
- `FftError`'s constructors are the contract (`InvalidParameter` with the
  argument's name, `InvalidAxis`, `InvalidDimension`, `ShapeMismatch`);
  the `reason` text is for people. Every check runs at the entry of a call:
  the passes skip bounds checks and rely on them.

## Status

Implemented and tested against the oracle: the kernel (twiddles,
factorisation, Stockham passes, Bluestein), `ComplexPlan`, `RealPlan`,
`NdPlan`, `fft`, `ifft`, `rfft`, `irfft`, `fftn`, `ifftn`, the frequency
helpers, `next_fast_len`, the complex views and the stream resets.

`window` is implemented and tested: every window at lengths 1–33, both
symmetries, against mpmath at 40 digits, with SciPy's `get_window` checked
against mpmath when the tests are generated (`scripts/gen_fft_window_tests.py`).
Errors stay within about 1 ulp except Kaiser (up to 7 ulp at β = 14, set by
conditioning: x·I1/I0 ≈ β amplifies the rounding of its argument) and Tukey
(3 ulp); tolerances are per kind. Dolph–Chebyshev is left out until the
kernel has its own cosh and arccosh; `Window` is `#non_exhaustive`, so it
can return without breaking callers.

`stft` is implemented end to end: `stft`, `stft_complex`, `istft`,
`istft_complex` and both streams. Writing it changed the configuration: SciPy and librosa differ in
where the window sits in an FFT frame (start, zero-padded after; or
centred) and in how far the signal is extended (half the window; or half
of fft_len), so `center : Bool` became `placement` (`Start`, `Centered`)
and `boundary` (samples per end); librosa's default hop is win_len/4. Tests
against SciPy's `stft`/`istft` and librosa's `stft`/`istft`
(`scripts/gen_fft_stft_tests.py`: both presets, a zero-padded FFT, PSD
scaling, every padding mode, an odd fft_len, the inverse with and without
`length`, complex samples two-sided both ways) agree to 6.8e-16 of the
largest magnitude; they allow 2e-15. The
streams give the same bits as the one-shot functions for input split into
1, 7, 16 or all samples and output room of one frame, 3.5 frames or more,
including signals shorter than the boundary and the empty signal.
`StftStream` refuses periodic boundary padding, which needs the end of the
signal before the first frame.

`r2r` is implemented: all eight DCT/DST types with SciPy's norms,
`orthogonalize` and inverses, on the real and complex plans with exact
rational twiddles (bit-identical across backends, hash-tested). Against
mpmath at 40 digits (`scripts/gen_fft_r2r_tests.py`: lengths 1–20, 64, 101,
210, 1000, and every norm × orthogonalize × inverse at 2, 3, 8, 9, where
generation also checks SciPy) the worst error is 1.27 ε·log₂ n, at n = 2
with the √2 rescaling; the tests allow 2.5. `transform_n` gained `inverse`,
since an inverse is not `transform.inverse()` under SciPy's scaling.

`mdct` is implemented: the block folded to a DCT-IV of n and unfolded
back (n even), sine and Kaiser–Bessel-derived windows (β as in SciPy's
`kaiser_bessel_derived`, which generation checks), and the Princen–Bradley
check. Against mpmath's direct sums the worst error is 0.47 ε·log₂ n (the
tests allow 1.0), windows 2 ulp (allow 4); windowed overlap-add with either
window returns the signal to 1e-14.

`conv` is implemented: `convolve`, `correlate` and their complex forms
with SciPy's `full`/`same`/`valid` (same is the centred slice of n₁;
valid starts at min(n₁, n₂) − 1, for either order; correlation is
convolution with the reversed conjugate, also when swapped), direct or by
FFT, `convolve_n` (as `fftconvolve`), and the overlap-add and overlap-save
streams. The tests are exact: dyadic inputs make every sum exact in
doubles, so `scripts/gen_fft_conv_tests.py` computes the results in
integers and reads each mode's offset from SciPy. The direct method
matches them bit for bit; the FFT method and both streams stay within
0.28 ε·log₂ L·‖a‖‖b‖ (the tests allow 0.6). The streams process fixed
blocks, so every split of the input gives the same bits. `Auto`'s
crossover (direct up to 32 values in the shorter input or 4096 products)
is provisional until measured.

`rfftn` and `irfftn` follow NumPy (a real transform along the last of
the axes, complex along the rest); tests check them against `fftn` and as
each other's inverse. No body in the module is a todo any more.


Speed (`bench/src/speed`, `moon bench --release`, CPU 4, against NumPy's
pocketfft from `scripts/bench_fft_numpy.py` on the same core), as the ratio
of our time to pocketfft's, native:

| Length | Ratio |
|---|---|
| 1024, 65536, 2²⁰ (complex) | 1.3, 1.1, 1.1 |
| 97 (generic pass), 101 (Bluestein) | 0.66, 0.75 |
| 1009, 10007 (Bluestein) | 1.45, 1.5 |
| 3⁸, 5⁶, 7⁵, 15015 | 2.1, 1.9, 2.8, 2.3 |
| real 1024, 65536, 2²⁰ | 1.3, 1.9, 1.5 |
| real 3⁸ (odd length, through a complex FFT of n) | 3.2 |

wasm-gc and js run within about 1.2 times native. The generic pass and
Bluestein cost the same around the threshold (97 against 101), so it stays
at 100.

Next: per-pass contiguous twiddle tables and a real radix-3 path, the
remaining gaps; the `Auto` crossover of `conv`, unmeasured.

## Open decisions

- Spectrogram storage: frame-major suits streams, bin-major matches SciPy
  and librosa; hidden, so it can be decided by measurement.
- When to publish the `Float` API.
- The Bluestein threshold (now 100), dedicated radix-5 and radix-7 passes,
  and dedicated passes for odd real lengths: all from speed measurements.
- Bit identity on native AArch64 (see Accuracy and verification).
