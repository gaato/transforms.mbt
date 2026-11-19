///|
/// Lifting implementations of the two JPEG 2000 wavelets, in place, with
/// whole-sample symmetric extension at the ends. After `forward` the first
/// ⌈n/2⌉ values are the low band and the rest the high band.

///|
/// LeGall 5/3 on integers: exactly reversible, with JPEG 2000's rounding
/// (ISO/IEC 15444-1 Annex F).
pub fn legall53_forward(x : FixedArray[Int32]) -> Unit {
  ignore(x)
  ...
}

///|
pub fn legall53_inverse(x : FixedArray[Int32]) -> Unit {
  ignore(x)
  ...
}

///|
/// CDF 9/7 in floating point, with JPEG 2000's lifting coefficients and
/// band scaling.
pub fn cdf97_forward(x : FixedArray[Double]) -> Unit {
  ignore(x)
  ...
}

///|
pub fn cdf97_inverse(x : FixedArray[Double]) -> Unit {
  ignore(x)
  ...
}
