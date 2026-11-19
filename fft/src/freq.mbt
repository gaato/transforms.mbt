///|
/// The sample frequencies of an n-point DFT with sample spacing d, in
/// NumPy's order: 0, 1, …, then the negative ones. n is at least 1 and d
/// is finite and nonzero.
pub fn fftfreq(
  n : Int32,
  d~ : Double = 1.0,
) -> FixedArray[Double] raise FftError {
  check_spacing(n, d)
  let val = 1.0 / (n.to_double() * d)
  let pos = (n - 1) / 2 + 1
  FixedArray::makei(n, i => (if i < pos { i } else { i - n }).to_double() * val)
}

///|
/// The n/2 + 1 nonnegative frequencies of `rfft`; see `fftfreq`.
pub fn rfftfreq(
  n : Int32,
  d~ : Double = 1.0,
) -> FixedArray[Double] raise FftError {
  check_spacing(n, d)
  let val = 1.0 / (n.to_double() * d)
  FixedArray::makei(n / 2 + 1, i => i.to_double() * val)
}

///|
/// Moves frequency 0 to the centre. With `interleaved`, the values are
/// complex pairs and move together, so there must be an even number.
pub fn fftshift(
  x : ArrayView[Double],
  interleaved~ : Bool = false,
) -> FixedArray[Double] raise FftError {
  roll(x, interleaved, true)
}

///|
/// The inverse of `fftshift`.
pub fn ifftshift(
  x : ArrayView[Double],
  interleaved~ : Bool = false,
) -> FixedArray[Double] raise FftError {
  roll(x, interleaved, false)
}

///|
fn check_spacing(n : Int32, d : Double) -> Unit raise FftError {
  guard n >= 1 else { raise InvalidLength(n) }
  guard d != 0.0 && d - d == 0.0 else {
    raise InvalidParameter(name="d", reason="not finite and nonzero: \{d}")
  }
}

///|
/// The smallest length ≥ n that this module transforms fastest, for padding
/// before a convolution: the next length whose prime factors are at most 7,
/// and even for a real transform. SciPy's `next_fast_len` answers for
/// pocketfft's radices, so the two can differ (11 here is 12, in SciPy 11).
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
) -> FixedArray[Double] raise FftError {
  if interleaved {
    check_interleaved("x", x)
  }
  let w = if interleaved { 2 } else { 1 }

  let n = x.length() / w
  let shift = if forward { n / 2 } else { n - n / 2 }
  FixedArray::makei(x.length(), i => {
    let k = i / w
    let src = (k - shift + n) % n
    x[src * w + i % w]
  })
}
