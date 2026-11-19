///|
/// cos(πp/q) and sin(πp/q) for the exact rational p/q.
///
/// The argument is reduced exactly in integers to [0, 1/4] by symmetry and
/// then evaluated by minimax polynomials whose coefficients are generated
/// with mpmath (scripts/gen_twiddle.py). No backend's `sin` or `cos` is
/// called, so every backend gets the same bits; reducing p/q exactly also
/// keeps the phase of large Bluestein chirps (πk²/n) accurate.
pub fn cospi_sinpi(p : Int64, q : Int64) -> (Double, Double) {
  ignore((p, q))
  ...
}

///|
/// The n roots exp(-2πik/n), k = 0 ..< n, interleaved.
pub fn roots(n : Int32) -> FixedArray[Double] {
  ignore(n)
  ...
}

///|
/// The chirp exp(-iπk²/n), k = 0 ..< n, interleaved, with k² taken modulo
/// 2n in integers before any rounding.
pub fn chirp(n : Int32) -> FixedArray[Double] {
  ignore(n)
  ...
}
