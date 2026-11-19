///|
/// The sample frequencies of an n-point DFT with sample spacing d, in
/// NumPy's order: 0, 1, …, then the negative ones.
pub fn fftfreq(n : Int32, d~ : Double = 1.0) -> FixedArray[Double] {
  let val = 1.0 / (n.to_double() * d)
  let pos = (n - 1) / 2 + 1
  FixedArray::makei(n, i => (if i < pos { i } else { i - n }).to_double() * val)
}

///|
/// The n/2 + 1 nonnegative frequencies of `rfft`.
pub fn rfftfreq(n : Int32, d~ : Double = 1.0) -> FixedArray[Double] {
  let val = 1.0 / (n.to_double() * d)
  FixedArray::makei(n / 2 + 1, i => i.to_double() * val)
}

///|
/// Moves frequency 0 to the centre. With `interleaved`, the values are
/// complex pairs and move together.
pub fn fftshift(
  x : ArrayView[Double],
  interleaved~ : Bool = false,
) -> FixedArray[Double] {
  roll(x, interleaved, true)
}

///|
/// The inverse of `fftshift`.
pub fn ifftshift(
  x : ArrayView[Double],
  interleaved~ : Bool = false,
) -> FixedArray[Double] {
  roll(x, interleaved, false)
}

///|
/// The smallest length ≥ n that transforms fastest, for padding before a
/// convolution (SciPy's `next_fast_len`): the next length whose prime
/// factors are at most 7, and even for a real transform.
pub fn next_fast_len(n : Int32, real~ : Bool = false) -> Int32 {
  let mut m = @kernel.next_smooth(n)
  while real && m % 2 == 1 && m > 1 {
    m = @kernel.next_smooth(m + 1)
  }
  m
}

///|
/// Rolls by half the length (rounded down) forward, or back for the inverse,
/// in units of one value or of one interleaved pair.
fn roll(
  x : ArrayView[Double],
  interleaved : Bool,
  forward : Bool,
) -> FixedArray[Double] {
  let w = if interleaved { 2 } else { 1 }
  let n = x.length() / w
  let shift = if forward { n / 2 } else { n - n / 2 }
  FixedArray::makei(x.length(), i => {
    let k = i / w
    let src = (k - shift + n) % n
    x[src * w + i % w]
  })
}
