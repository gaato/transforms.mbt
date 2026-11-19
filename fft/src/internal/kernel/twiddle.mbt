///|
fn horner(c : FixedArray[Double], t : Double) -> Double {
  let mut acc = c[0]
  for i in 1..<c.length() {
    acc = acc * t + c[i]
  }
  acc
}

///|
/// cos(πp/q) and sin(πp/q) for the exact rational p/q.
///
/// The argument is reduced exactly in integers to an octant, leaving u in
/// [0, 1/4] with one rounding (an IEEE division), and then evaluated by the
/// polynomials of `twiddle_coefficients.mbt`. No backend's `sin` or `cos` is
/// called, so every backend gets the same bits; reducing p/q exactly also
/// keeps the phase of large Bluestein chirps (πk²/n) accurate.
pub fn cospi_sinpi(p : Int64, q : Int64) -> (Double, Double) {
  guard q > 0L else { abort("cospi_sinpi: q must be positive") }
  let two_q = 2L * q
  let r = (p % two_q + two_q) % two_q
  let octant = 4L * r / q
  let rem = 4L * r - octant * q
  let num = if octant % 2L == 0L { rem } else { q - rem }
  let u = num.to_double() / (4L * q).to_double()
  let t = u * u
  let s = u * horner(sin_coefficients, t)
  let c = 1.0 + t * horner(cos_coefficients, t)
  match octant.to_int() {
    0 => (c, s)
    1 => (s, c)
    2 => (-s, c)
    3 => (-c, s)
    4 => (-c, -s)
    5 => (-s, -c)
    6 => (s, -c)
    _ => (c, -s)
  }
}

///|
/// The n roots exp(-2πik/n), k = 0 ..< n, interleaved.
pub fn roots(n : Int32) -> FixedArray[Double] {
  let out = FixedArray::make(2 * n, 0.0)
  for k in 0..<n {
    let (c, s) = cospi_sinpi(-2L * k.to_int64(), n.to_int64())
    out[2 * k] = c
    out[2 * k + 1] = s
  }
  out
}

///|
/// The chirp exp(-iπk²/n), k = 0 ..< n, interleaved, with k² taken modulo
/// 2n in integers before any rounding.
pub fn chirp(n : Int32) -> FixedArray[Double] {
  let out = FixedArray::make(2 * n, 0.0)
  let two_n = 2L * n.to_int64()
  for k in 0..<n {
    let k = k.to_int64()
    let (c, s) = cospi_sinpi(-(k * k % two_n), n.to_int64())
    out[2 * k.to_int()] = c
    out[2 * k.to_int() + 1] = s
  }
  out
}

///|
/// Converts interleaved `Double`s to the kernel's scalar.
pub fn[T : Real] convert(x : FixedArray[Double]) -> FixedArray[T] {
  FixedArray::makei(x.length(), i => T::from_double(x[i]))
}
