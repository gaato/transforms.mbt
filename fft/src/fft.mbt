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
/// call starts, never inside the kernels, whose passes skip bounds checks
/// and rely on them. The constructor and its numeric fields are the
/// contract to branch on; a `reason` is for people and may change.
#non_exhaustive
#derive(Debug)
pub(all) suberror FftError {
  /// A transform length below 1.
  InvalidLength(Int32)
  /// A buffer shorter than the transform given to it needs.
  BufferTooShort(needed~ : Int32, got~ : Int32)
  /// A stride below 1.
  InvalidStride(Int32)
  /// An argument outside its domain, such as a hop longer than the window;
  /// `name` is the argument's name in the function's signature.
  InvalidParameter(name~ : String, reason~ : String)
  /// An axis outside 0 ..< dims.
  InvalidAxis(axis~ : Int32, dims~ : Int32)
  /// A dimension of a shape below 1.
  InvalidDimension(axis~ : Int32, size~ : Int32)
  /// A number of values that is not what the shape or configuration needs.
  ShapeMismatch(expected~ : Int32, got~ : Int32)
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
  roots : FixedArray[Double]
  bluestein : @kernel.Bluestein[Double]?
  a : FixedArray[Double]
  b : FixedArray[Double]
}

///|
/// A plan for transforms of n ≥ 1 complex values.
pub fn ComplexPlan::new(n : Int32) -> ComplexPlan raise FftError {
  guard n >= 1 else { raise InvalidLength(n) }
  let a = FixedArray::make(2 * n, 0.0)
  match @kernel.factorize(n) {
    Some(passes) => {
      let b = FixedArray::make(2 * n, 0.0)
      { n, passes, roots: @kernel.roots(n), bluestein: None, a, b, }
    }
    None =>
      {
        n,
        passes: [],
        roots: [],
        bluestein: Some(@kernel.Bluestein::new(n)),
        a,
        b: [],
      }
  }
}

///|
/// The number of complex values the plan transforms.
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
  self.run(buf, offset, stride, norm, -1)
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
  self.run(buf, offset, stride, norm, 1)
}

///|
/// The factor a transform with this norm multiplies by, or 1.0.
fn Norm::factor(self : Norm, n : Int32, sign : Int32) -> Double {
  match (self, sign < 0) {
    (Backward, true) | (Forward, false) => 1.0
    (Backward, false) | (Forward, true) => 1.0 / n.to_double()
    (Ortho, _) => 1.0 / n.to_double().sqrt()
  }
}

///|
fn check_span(
  len : Int32,
  n : Int32,
  offset : Int32,
  stride : Int32,
) -> Unit raise FftError {
  guard stride >= 1 else { raise InvalidStride(stride) }
  guard offset >= 0 else {
    raise InvalidParameter(name="offset", reason="negative: \{offset}")
  }
  let needed = 2 * (offset + (n - 1) * stride + 1)
  guard needed <= len else { raise BufferTooShort(needed~, got=len) }
}

///|
fn ComplexPlan::run(
  self : ComplexPlan,
  buf : FixedArray[Double],
  offset : Int32,
  stride : Int32,
  norm : Norm,
  sign : Int32,
) -> Unit raise FftError {
  let n = self.n
  check_span(buf.length(), n, offset, stride)
  let a = self.a
  for k in 0..<n {
    let i = 2 * (offset + k * stride)
    a[2 * k] = buf[i]
    a[2 * k + 1] = buf[i + 1]
  }
  let out = match self.bluestein {
    Some(bluestein) => {
      bluestein.run(a, sign)
      a
    }
    None => @kernel.stockham(a, self.b, n, self.passes, self.roots, sign)
  }
  let f = norm.factor(n, sign)
  for k in 0..<n {
    let i = 2 * (offset + k * stride)
    if f == 1.0 {
      buf[i] = out[2 * k]
      buf[i + 1] = out[2 * k + 1]
    } else {
      buf[i] = out[2 * k] * f
      buf[i + 1] = out[2 * k + 1] * f
    }
  }
}

///|
/// A reusable transform of n real values to its n/2 + 1 nonnegative
/// frequencies, NumPy's `rfft` layout. Even n runs a complex transform of
/// n/2 with a post-twiddle; odd n runs a complex transform of n.
struct RealPlan {
  n : Int32
  /// A complex plan of n/2 for even n, of n for odd n.
  inner : ComplexPlan
  /// exp(-2πik/n), k = 0 ..= n/2, for even n.
  twiddles : FixedArray[Double]
  work : FixedArray[Double]
}

///|
/// A plan for real transforms of n ≥ 1 values.
pub fn RealPlan::new(n : Int32) -> RealPlan raise FftError {
  guard n >= 1 else { raise InvalidLength(n) }
  if n % 2 == 0 {
    let h = n / 2
    let twiddles = FixedArray::make(2 * (h + 1), 0.0)
    for k in 0..<=h {
      let (c, s) = @kernel.cospi_sinpi(-2L * k.to_int64(), n.to_int64())
      twiddles[2 * k] = c
      twiddles[2 * k + 1] = s
    }
    {
      n,
      inner: ComplexPlan::new(h),
      twiddles,
      work: FixedArray::make(2 * h, 0.0),
    }
  } else {
    {
      n,
      inner: ComplexPlan::new(n),
      twiddles: [],
      work: FixedArray::make(2 * n, 0.0),
    }
  }
}

///|
/// The number of real values the plan transforms.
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
  let n = self.n
  let h = n / 2
  guard input.length() >= n else {
    raise BufferTooShort(needed=n, got=input.length())
  }
  guard output.length() >= 2 * (h + 1) else {
    raise BufferTooShort(needed=2 * (h + 1), got=output.length())
  }
  let w = self.work
  if n % 2 == 1 {
    for j in 0..<n {
      w[2 * j] = input[j]
      w[2 * j + 1] = 0.0
    }
    self.inner.forward(w, norm~)
    for i in 0..<(2 * (h + 1)) {
      output[i] = w[i]
    }
    return
  }
  // z_j = x_2j + i·x_(2j+1); Z = DFT_h(z); X_k = E_k + W^k O_k with
  // E_k = (Z_k + conj Z_(h-k))/2 and O_k = (Z_k - conj Z_(h-k))/(2i).
  for j in 0..<h {
    w[2 * j] = input[2 * j]
    w[2 * j + 1] = input[2 * j + 1]
  }
  self.inner.forward(w)
  let f = norm.factor(n, -1)
  for k in 0..<=h {
    let a = if k == h { 0 } else { k }
    let b = if k == 0 { 0 } else { h - k }
    let zr = w[2 * a]
    let zi = w[2 * a + 1]
    let cr = w[2 * b]
    let ci = -w[2 * b + 1]
    let er = (zr + cr) * 0.5
    let ei = (zi + ci) * 0.5
    let or_ = (zi - ci) * 0.5
    let oi = (cr - zr) * 0.5
    let tr = self.twiddles[2 * k]
    let ti = self.twiddles[2 * k + 1]
    let xr = er + (or_ * tr - oi * ti)
    let xi = ei + (or_ * ti + oi * tr)
    output[2 * k] = xr * f
    output[2 * k + 1] = xi * f
  }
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
  let n = self.n
  let h = n / 2
  guard input.length() >= 2 * (h + 1) else {
    raise BufferTooShort(needed=2 * (h + 1), got=input.length())
  }
  guard output.length() >= n else {
    raise BufferTooShort(needed=n, got=output.length())
  }
  let w = self.work
  let f = norm.factor(n, 1)
  if n % 2 == 1 {
    w[0] = input[0]
    w[1] = 0.0
    for k in 1..<=h {
      w[2 * k] = input[2 * k]
      w[2 * k + 1] = input[2 * k + 1]
      w[2 * (n - k)] = input[2 * k]
      w[2 * (n - k) + 1] = -input[2 * k + 1]
    }
    self.inner.inverse(w, norm=Forward)
    for j in 0..<n {
      output[j] = w[2 * j] * f
    }
    return
  }
  // Z_k = (X_k + conj X_(h-k)) + i (X_k - conj X_(h-k)) W^-k, then
  // the unscaled inverse of size h gives n·x interleaved.
  for k in 0..<h {
    let xr = input[2 * k]
    let xi = if k == 0 { 0.0 } else { input[2 * k + 1] }
    let yr = input[2 * (h - k)]
    let yi = if k == 0 { 0.0 } else { -input[2 * (h - k) + 1] }
    let sr = xr + yr
    let si = xi + yi
    let dr = xr - yr
    let di = xi - yi
    let tr = self.twiddles[2 * k]
    let ti = -self.twiddles[2 * k + 1]
    let pr = dr * tr - di * ti
    let pi = dr * ti + di * tr
    w[2 * k] = sr - pi
    w[2 * k + 1] = si + pr
  }
  self.inner.inverse(w, norm=Forward)
  for j in 0..<h {
    output[2 * j] = w[2 * j] * f
    output[2 * j + 1] = w[2 * j + 1] * f
  }
}

///|
/// The DFT of the interleaved complex values `x`, in a new array. With `n`,
/// `x` is cut or zero-padded to n values first, as in NumPy.
pub fn fft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let buf = complex_input(x, n)
  ComplexPlan::new(buf.length() / 2).forward(buf, norm~)
  buf
}

///|
/// The inverse DFT of the interleaved complex values `x`; see `fft`.
pub fn ifft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let buf = complex_input(x, n)
  ComplexPlan::new(buf.length() / 2).inverse(buf, norm~)
  buf
}

///|
/// The n/2 + 1 interleaved nonnegative frequencies of the reals `x`.
pub fn rfft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let n = match n {
    Some(n) => n
    None => x.length()
  }
  let plan = RealPlan::new(n)
  let input = FixedArray::makei(n, j => if j < x.length() { x[j] } else { 0.0 })
  let out = FixedArray::make(2 * (n / 2 + 1), 0.0)
  plan.forward(input[:], out, norm~)
  out
}

///|
/// The n reals with the half spectrum `x`; n defaults to 2(m - 1) for m
/// complex values, as in NumPy.
pub fn irfft(
  x : ArrayView[Double],
  n? : Int32,
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  check_interleaved("x", x)
  let n = match n {
    Some(n) => n
    None => 2 * (x.length() / 2 - 1)
  }
  let plan = RealPlan::new(n)
  let m = 2 * (n / 2 + 1)
  let input = FixedArray::makei(m, i => if i < x.length() { x[i] } else { 0.0 })
  let out = FixedArray::make(n, 0.0)
  plan.inverse(input[:], out, norm~)
  out
}

///|
/// Interleaved complex values come in pairs.
fn check_interleaved(
  name : String,
  x : ArrayView[Double],
) -> Unit raise FftError {
  guard x.length() % 2 == 0 else {
    raise InvalidParameter(
      name~,
      reason="interleaved complex values of odd length \{x.length()}",
    )
  }
}

///|
/// `x` cut or zero-padded to n complex values, in a new array.
fn complex_input(
  x : ArrayView[Double],
  n : Int32?,
) -> FixedArray[Double] raise FftError {
  check_interleaved("x", x)
  let n = match n {
    Some(n) => n
    None => x.length() / 2
  }
  guard n >= 1 else { raise InvalidLength(n) }
  FixedArray::makei(2 * n, i => if i < x.length() { x[i] } else { 0.0 })
}
