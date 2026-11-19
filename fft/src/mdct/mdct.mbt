///|
/// How an MDCT is scaled. Codecs disagree, so the choice is explicit; a
/// codec's own constant factor folds into its window.
#derive(Eq, Debug)
pub(all) enum Scale {
  /// Forward and inverse both by √(2/n), so a window satisfying
  /// Princen–Bradley reconstructs exactly by overlap-add.
  Orthonormal
  /// No factor in either direction: X[k] = Σ x[j] cos(π/n (j + 1/2 + n/2)(k + 1/2)).
  Unscaled
}

///|
/// A reusable MDCT of blocks of 2n samples to n coefficients, through a
/// DCT-IV of n. Windowing is the caller's: multiply each block by the
/// window before `forward` and after `inverse`.
struct MdctPlan {
  n : Int32
  scale : Scale
  dct4 : @r2r.R2rPlan
  work : FixedArray[Double]
}

///|
pub fn MdctPlan::new(
  n : Int32,
  scale~ : Scale = Orthonormal,
) -> MdctPlan raise @fft.FftError {
  ignore((n, scale))
  ...
}

///|
/// The n coefficients of a block of 2n samples.
pub fn MdctPlan::forward(
  self : MdctPlan,
  block : ArrayView[Double],
  output : FixedArray[Double],
) -> Unit raise @fft.FftError {
  ignore((self, block, output))
  ...
}

///|
/// The 2n time-aliased samples of n coefficients; overlap-adding windowed
/// halves of consecutive blocks cancels the aliasing.
pub fn MdctPlan::inverse(
  self : MdctPlan,
  coefficients : ArrayView[Double],
  output : FixedArray[Double],
) -> Unit raise @fft.FftError {
  ignore((self, coefficients, output))
  ...
}

///|
/// The sine window sin(π(j + 1/2)/len).
pub fn sine_window(len : Int32) -> FixedArray[Double] raise @fft.FftError {
  ignore(len)
  ...
}

///|
/// The Kaiser–Bessel-derived window with parameter alpha (AC-3, AAC).
pub fn kbd_window(
  len : Int32,
  alpha~ : Double,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((len, alpha))
  ...
}

///|
/// The largest |w[j]² + w[j + len/2]² - 1|: zero (to rounding) when the
/// window satisfies the Princen–Bradley condition.
pub fn princen_bradley_error(window : ArrayView[Double]) -> Double {
  ignore(window)
  ...
}
