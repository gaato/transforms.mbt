# gaato/fft

Fast Fourier transforms for MoonBit: complex and real FFTs of any length,
N-dimensional FFTs, DCT and DST of types I–IV, the MDCT, windows, the STFT
and FFT convolution, on Native, JS, Wasm and Wasm GC.

> **Status**: pre-release; not on mooncakes.io yet. Everything listed is
> implemented and tested against a high-precision oracle, except the
> Dolph–Chebyshev window.

## Install

Once the module is published:

```sh
moon add gaato/fft
```

## Example

Complex values are interleaved in a `FixedArray[Double]` (re, im, re, …).
`rfft` returns the n/2 + 1 nonnegative frequencies of real samples, with
NumPy's scaling:

```mbt check
///|
test "the spectrum of four samples" {
  let spectrum = @fft.rfft([1.0, 2.0, 3.0, 4.0][:])
  debug_inspect(spectrum, content="<FixedArray: [10, 0, -2, 2, -2, 0]>")
  let back = @fft.irfft(spectrum[:], n=4)
  debug_inspect(back, content="<FixedArray: [1, 2, 3, 4]>")
}
```

## What a caller should know

- **Conventions are arguments.** Scaling (`Norm`), output layout, window
  symmetry and STFT padding are named arguments, with NumPy's and SciPy's
  names and defaults; `stft.StftConfig::scipy` and `librosa` reproduce
  those libraries.
- **The same bits on every backend.** No backend's `sin`, `cos` or `exp`
  is called inside a transform, so results agree to the bit across Native,
  JS, Wasm and Wasm GC (checked on x86-64).
- **Plans are reusable.** `ComplexPlan`, `RealPlan`, `NdPlan`, `R2rPlan`
  and `MdctPlan` hold their scratch space: one plan serves one caller at a
  time.
- **Errors.** Every misuse raises `FftError` when the call starts: a
  constructor names the argument (`InvalidParameter`), axis or size at
  fault, and its `reason` text is for people.
- **Streams.** `stft.StftStream`, `stft.IstftStream`, `conv.OverlapAdd` and
  `conv.OverlapSave` take input in pieces with the `step` contract of
  [gaato/codecs](https://github.com/gaato/codecs.mbt/blob/main/CONTRACT.md)
  and give the same output however it is split.
- **Your complex type.** `ComplexCodec` and `view` read and write
  interleaved values as any complex type of yours.

The reasons behind these choices, and the accuracy and speed measured, are
in [DESIGN.md](https://github.com/gaato/transforms.mbt/blob/main/fft/DESIGN.md).

## License

[Apache-2.0](https://github.com/gaato/transforms.mbt/blob/main/fft/LICENSE)
