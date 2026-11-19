///|
/// How a transform is scaled, named as in NumPy and SciPy. `Backward`
/// leaves the forward transform unscaled and divides the inverse by n;
/// `Ortho` scales both by 1/√n; `Forward` divides the forward one by n.
#derive(Eq, Debug)
pub(all) enum Norm {
  Backward
  Ortho
  Forward
}

///|
/// Every error of this module. Checks run when a plan is built and when a
/// call starts, never inside the kernels.
#derive(Debug)
pub(all) suberror FftError {
  /// A transform length below 1.
  InvalidLength(Int32)
  /// A buffer shorter than the transform given to it needs.
  BufferTooShort(needed~ : Int32, got~ : Int32)
  /// A stride below 1.
  InvalidStride(Int32)
  /// Shape and axes that do not describe the buffer.
  InvalidShape(String)
  /// A parameter outside its domain, such as a hop longer than the window.
  InvalidParameter(String)
  /// The window and hop of an STFT fail the nonzero-overlap-add condition,
  /// so the inverse cannot recover the signal; `min` is the smallest
  /// overlap-added squared window.
  NolaViolated(min~ : Double)
}

///|
/// A reusable transform of n complex values, of any length n ≥ 1: mixed
/// radix (4, 2, 3, 5, 7, generic odd), with Bluestein's algorithm for
/// lengths with a large prime factor. A plan owns its scratch space, so one
/// plan serves one caller at a time.
struct ComplexPlan {
  n : Int32
  passes : Array[@kernel.Pass]
  twiddles : FixedArray[Double]
  bluestein : @kernel.Bluestein[Double]?
  work : FixedArray[Double]
}

///|
pub fn ComplexPlan::new(n : Int32) -> ComplexPlan raise FftError {
  ignore(n)
  ...
}

///|
pub fn ComplexPlan::length(self : ComplexPlan) -> Int32 {
  self.n
}

///|
/// The forward DFT X[k] = Σ x[j] exp(-2πijk/n), in place, on the n
/// interleaved complex values of `buf` starting at `offset`, `stride`
/// complex values apart.
pub fn ComplexPlan::forward(
  self : ComplexPlan,
  buf : FixedArray[Double],
  offset~ : Int32 = 0,
  stride~ : Int32 = 1,
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((self, buf, offset, stride, norm))
  ...
}

///|
/// The inverse DFT, with exp(+2πijk/n); see `forward`.
pub fn ComplexPlan::inverse(
  self : ComplexPlan,
  buf : FixedArray[Double],
  offset~ : Int32 = 0,
  stride~ : Int32 = 1,
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((self, buf, offset, stride, norm))
  ...
}

///|
/// A reusable transform of n real values to its n/2 + 1 nonnegative
/// frequencies, NumPy's `rfft` layout. Even n runs a complex transform of
/// n/2 with a post-twiddle; odd n runs a complex transform of n.
struct RealPlan {
  n : Int32
  half : ComplexPlan
  twiddles : FixedArray[Double]
  work : FixedArray[Double]
}

///|
pub fn RealPlan::new(n : Int32) -> RealPlan raise FftError {
  ignore(n)
  ...
}

///|
pub fn RealPlan::length(self : RealPlan) -> Int32 {
  self.n
}

///|
/// Writes the n/2 + 1 interleaved frequencies of the n reals in `input` to
/// the front of `output` (at least 2(n/2 + 1) values).
pub fn RealPlan::forward(
  self : RealPlan,
  input : ArrayView[Double],
  output : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((self, input, output, norm))
  ...
}

///|
/// Writes the n reals whose spectrum is the n/2 + 1 interleaved values of
/// `input`. As in NumPy, the imaginary parts at frequency 0 and, for even
/// n, at n/2 are ignored.
pub fn RealPlan::inverse(
  self : RealPlan,
  input : ArrayView[Double],
  output : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((self, input, output, norm))
  ...
}

///|
/// The DFT of the interleaved complex values `x`, in a new array. With `n`,
/// `x` is cut or zero-padded to n values first, as in NumPy.
pub fn fft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  ignore((x, n, norm))
  ...
}

///|
/// The inverse DFT of the interleaved complex values `x`; see `fft`.
pub fn ifft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  ignore((x, n, norm))
  ...
}

///|
/// The n/2 + 1 interleaved nonnegative frequencies of the reals `x`.
pub fn rfft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  ignore((x, n, norm))
  ...
}

///|
/// The n reals with the half spectrum `x`; n defaults to 2(m - 1) for m
/// complex values, as in NumPy.
pub fn irfft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  ignore((x, n, norm))
  ...
}
