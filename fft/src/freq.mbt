///|
/// The sample frequencies of an n-point DFT with sample spacing d, in
/// NumPy's order: 0, 1, …, then the negative ones.
pub fn fftfreq(n : Int32, d~ : Double = 1.0) -> FixedArray[Double] {
  ignore((n, d))
  ...
}

///|
/// The n/2 + 1 nonnegative frequencies of `rfft`.
pub fn rfftfreq(n : Int32, d~ : Double = 1.0) -> FixedArray[Double] {
  ignore((n, d))
  ...
}

///|
/// Moves frequency 0 to the centre. With `interleaved`, the values are
/// complex pairs and move together.
pub fn fftshift(
  x : ArrayView[Double],
  interleaved~ : Bool = false,
) -> FixedArray[Double] {
  ignore((x, interleaved))
  ...
}

///|
/// The inverse of `fftshift`.
pub fn ifftshift(
  x : ArrayView[Double],
  interleaved~ : Bool = false,
) -> FixedArray[Double] {
  ignore((x, interleaved))
  ...
}

///|
/// The smallest length ≥ n that transforms fastest, for padding before a
/// convolution (SciPy's `next_fast_len`).
pub fn next_fast_len(n : Int32, real~ : Bool = false) -> Int32 {
  ignore((n, real))
  ...
}
