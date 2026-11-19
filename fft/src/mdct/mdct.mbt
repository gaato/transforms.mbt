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
/// A reusable MDCT of blocks of 2n samples to n coefficients (n even),
/// through a DCT-IV of n. Windowing is the caller's: multiply each block by
/// the window before `forward` and after `inverse`.
struct MdctPlan {
  n : Int32
  scale : Scale
  dct4 : @r2r.R2rPlan
  folded : FixedArray[Double]
  out : FixedArray[Double]
}

///|
/// A plan for n coefficients (blocks of 2n samples), n even.
pub fn MdctPlan::new(
  n : Int32,
  scale~ : Scale = Orthonormal,
) -> MdctPlan raise @fft.FftError {
  guard n >= 2 && n % 2 == 0 else {
    raise @fft.InvalidParameter(
      name="n",
      reason="an MDCT needs an even number of coefficients, got \{n}",
    )
  }
  {
    n,
    scale,
    dct4: @r2r.R2rPlan::new(Dct(IV), n),
    folded: FixedArray::make(n, 0.0),
    out: FixedArray::make(n, 0.0),
  }
}

///|
/// The number of coefficients per block.
pub fn MdctPlan::length(self : MdctPlan) -> Int32 {
  self.n
}

///|
/// The factor on the DCT-IV, whose raw form carries a 2.
fn MdctPlan::factor(self : MdctPlan) -> Double {
  match self.scale {
    Orthonormal => 0.5 * (2.0 / self.n.to_double()).sqrt()
    Unscaled => 0.5
  }
}

///|
/// The n coefficients of a block of 2n samples: the block folded to n
/// values (u_j = -x_(3h-1-j) - x_(3h+j) for j < h = n/2, and
/// x_(j-h) - x_(3h-1-j) after) and transformed by DCT-IV.
pub fn MdctPlan::forward(
  self : MdctPlan,
  block : ArrayView[Double],
  output : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let h = n / 2
  guard block.length() >= 2 * n else {
    raise @fft.BufferTooShort(needed=2 * n, got=block.length())
  }
  guard output.length() >= n else {
    raise @fft.BufferTooShort(needed=n, got=output.length())
  }
  let u = self.folded
  for j in 0..<h {
    u[j] = -block[3 * h - 1 - j] - block[3 * h + j]
  }
  for j in h..<n {
    u[j] = block[j - h] - block[3 * h - 1 - j]
  }
  self.dct4.execute(u[:], output)
  let f = self.factor()
  for k in 0..<n {
    output[k] = output[k] * f
  }
}

///|
/// The 2n time-aliased samples of n coefficients; overlap-adding windowed
/// halves of consecutive blocks cancels the aliasing.
pub fn MdctPlan::inverse(
  self : MdctPlan,
  coefficients : ArrayView[Double],
  output : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let h = n / 2
  guard coefficients.length() >= n else {
    raise @fft.BufferTooShort(needed=n, got=coefficients.length())
  }
  guard output.length() >= 2 * n else {
    raise @fft.BufferTooShort(needed=2 * n, got=output.length())
  }
  let v = self.out
  self.dct4.execute(coefficients, v)
  let f = self.factor()
  for j in 0..<h {
    output[j] = v[j + h] * f
  }
  for j in h..<(3 * h) {
    output[j] = -v[3 * h - 1 - j] * f
  }
  for j in (3 * h)..<(2 * n) {
    output[j] = -v[j - 3 * h] * f
  }
}

///|
/// The sine window sin(π(j + 1/2)/len).
pub fn sine_window(len : Int32) -> FixedArray[Double] raise @fft.FftError {
  guard len >= 1 else { raise @fft.InvalidLength(len) }
  FixedArray::makei(len, j => {
    let (_, s) = @kernel.cospi_sinpi(
      (2 * j + 1).to_int64(),
      (2 * len).to_int64(),
    )
    s
  })
}

///|
/// The Kaiser–Bessel-derived window of even length, as SciPy's
/// `kaiser_bessel_derived`: the square root of the running sums of a
/// symmetric Kaiser window of len/2 + 1 with this β, mirrored. AC-3 uses
/// β = 5π, AAC 4π (long blocks) and 6π (short).
pub fn kbd_window(
  len : Int32,
  beta~ : Double,
) -> FixedArray[Double] raise @fft.FftError {
  guard len >= 2 && len % 2 == 0 else {
    raise @fft.InvalidParameter(
      name="len",
      reason="KBD windows have an even length, got \{len}",
    )
  }
  let half = len / 2
  let kaiser = @window.make(Kaiser(beta~), half + 1, Symmetric)
  let sums = FixedArray::make(half + 1, 0.0)
  let mut acc = 0.0
  for i, v in kaiser {
    acc = acc + v
    sums[i] = acc
  }
  let total = sums[half]
  let w = FixedArray::make(len, 0.0)
  for j in 0..<half {
    let v = (sums[j] / total).sqrt()
    w[j] = v
    w[len - 1 - j] = v
  }
  w
}

///|
/// The largest |w[j]² + w[j + len/2]² - 1|: zero (to rounding) when the
/// window satisfies the Princen–Bradley condition.
pub fn princen_bradley_error(window : ArrayView[Double]) -> Double {
  let half = window.length() / 2
  let mut worst = 0.0
  for j in 0..<half {
    let a = window[j]
    let b = window[j + half]
    let e = (a * a + b * b - 1.0).abs()
    if e > worst {
      worst = e
    }
  }
  worst
}
