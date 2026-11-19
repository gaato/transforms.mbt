///|
/// The four types of discrete cosine and sine transform, numbered as in
/// SciPy and FFTW (DCT-II is the usual "DCT", DCT-III its inverse).
#derive(Eq, Debug)
pub(all) enum Kind {
  I
  II
  III
  IV
}

///|
/// A real-to-real transform.
#derive(Eq, Debug)
pub(all) enum Transform {
  Dct(Kind)
  Dst(Kind)
}

///|
/// The transform that undoes this one up to scaling: II and III swap, I and
/// IV are their own inverses.
pub fn Transform::inverse(self : Transform) -> Transform {
  let swap = fn(k : Kind) -> Kind {
    match k {
      II => III
      III => II
      k => k
    }
  }
  match self {
    Dct(k) => Dct(swap(k))
    Dst(k) => Dst(swap(k))
  }
}

///|
/// A reusable real-to-real transform of length n, or with `inverse` the
/// transform undoing it, scaled as SciPy's `idct`/`idst`. II and III run a
/// real FFT of n with Makhoul's reordering and twiddles, IV a complex FFT of
/// n/2 (n even) or 2n (n odd), I a real FFT of 2(n − 1) (DCT) or 2(n + 1)
/// (DST); DST-II, III and IV are the matching DCT with alternated signs and
/// a reversal. Every twiddle is an exact rational angle, so results are the
/// same bits on every backend.
struct R2rPlan {
  /// What the plan computes: `transform`, or its inverse.
  transform : Transform
  inverse : Bool
  /// The algorithm run: `transform`, or `transform.inverse()`.
  algorithm : Transform
  n : Int32
  real : @fft.RealPlan?
  complex : @fft.ComplexPlan?
  twiddles : FixedArray[Double]
  post : FixedArray[Double]
  x : FixedArray[Double]
  a : FixedArray[Double]
  b : FixedArray[Double]
}

///|
/// A plan for `transform` of n values, or for its inverse with SciPy's
/// scaling when `inverse` is set.
pub fn R2rPlan::new(
  transform : Transform,
  n : Int32,
  inverse~ : Bool = false,
) -> R2rPlan raise @fft.FftError {
  guard n >= 1 else { raise @fft.InvalidLength(n) }
  let algorithm = if inverse { transform.inverse() } else { transform }
  let kind = match algorithm {
    Dct(k) | Dst(k) => k
  }
  let n64 = n.to_int64()
  let twiddles = []
  let post = []
  let mut real = None
  let mut complex = None
  let mut work = 2 * n
  match (algorithm, kind) {
    (Dct(_), I) => {
      guard n >= 2 else {
        raise @fft.InvalidParameter(
          name="n",
          reason="DCT-I needs at least 2 values, got \{n}",
        )
      }
      real = Some(@fft.RealPlan::new(2 * (n - 1)))
      work = 2 * n
    }
    (Dst(_), I) => {
      real = Some(@fft.RealPlan::new(2 * (n + 1)))
      work = 2 * (n + 2)
    }
    (_, II) => {
      real = Some(@fft.RealPlan::new(n))
      for k in 0..<n {
        let (c, s) = @kernel.cospi_sinpi(-k.to_int64(), 2L * n64)
        twiddles.push(c)
        twiddles.push(s)
      }
    }
    (_, III) => {
      real = Some(@fft.RealPlan::new(n))
      for k in 0..<=(n / 2) {
        let (c, s) = @kernel.cospi_sinpi(k.to_int64(), 2L * n64)
        twiddles.push(c)
        twiddles.push(s)
      }
    }
    (_, IV) =>
      if n % 2 == 0 {
        let m = n / 2
        complex = Some(@fft.ComplexPlan::new(m))
        for j in 0..<m {
          let (c, s) = @kernel.cospi_sinpi(-(4 * j + 1).to_int64(), 4L * n64)
          twiddles.push(c)
          twiddles.push(s)
          let (c, s) = @kernel.cospi_sinpi(-j.to_int64(), n64)
          post.push(c)
          post.push(s)
        }
      } else {
        complex = Some(@fft.ComplexPlan::new(2 * n))
        work = 4 * n
        for j in 0..<n {
          let (c, s) = @kernel.cospi_sinpi(-j.to_int64(), 2L * n64)
          twiddles.push(c)
          twiddles.push(s)
          let (c, s) = @kernel.cospi_sinpi(-(2 * j + 1).to_int64(), 4L * n64)
          post.push(c)
          post.push(s)
        }
      }
  }
  {
    transform,
    inverse,
    algorithm,
    n,
    real,
    complex,
    twiddles: FixedArray::from_array(twiddles),
    post: FixedArray::from_array(post),
    x: FixedArray::make(n, 0.0),
    a: FixedArray::make(work, 0.0),
    b: FixedArray::make(work + 4, 0.0),
  }
}

///|
/// The number of values the plan transforms.
pub fn R2rPlan::length(self : R2rPlan) -> Int32 {
  self.n
}

///|
let sqrt2 : Double = 1.4142135623730951

///|
let inv_sqrt2 : Double = 0.7071067811865476

///|
/// The length SciPy's normalisation divides by for an algorithm.
fn effective_length(algorithm : Transform, n : Int32) -> Double {
  match algorithm {
    Dct(I) => (2 * (n - 1)).to_double()
    Dst(I) => (2 * (n + 1)).to_double()
    _ => (2 * n).to_double()
  }
}

///|
/// Applies the transform with SciPy's scaling. `orthogonalize` defaults to
/// SciPy's: on exactly when `norm` is `Ortho`. It rescales the first (and
/// for type I the last) terms so the matrix is orthogonal.
pub fn R2rPlan::execute(
  self : R2rPlan,
  input : ArrayView[Double],
  output : FixedArray[Double],
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> Unit raise @fft.FftError {
  let n = self.n
  guard input.length() >= n else {
    raise @fft.BufferTooShort(needed=n, got=input.length())
  }
  guard output.length() >= n else {
    raise @fft.BufferTooShort(needed=n, got=output.length())
  }
  let orth = match orthogonalize {
    Some(o) => o
    None => norm == Ortho
  }
  let x = self.x
  for i in 0..<n {
    x[i] = input[i]
  }
  if orth {
    match self.algorithm {
      Dct(I) => {
        x[0] = x[0] * sqrt2
        x[n - 1] = x[n - 1] * sqrt2
      }
      Dct(III) => x[0] = x[0] * sqrt2
      Dst(III) => x[n - 1] = x[n - 1] * sqrt2
      _ => ()
    }
  }
  match self.algorithm {
    Dct(I) => self.dct1(output)
    Dst(I) => self.dst1(output)
    Dct(II) => self.dct2(x, output)
    Dct(III) => self.dct3(x, output)
    Dct(IV) => self.dct4(x, output)
    Dst(II) => {
      let alternated = self.b
      for i in 0..<n {
        alternated[i] = if i % 2 == 0 { x[i] } else { -x[i] }
      }
      for i in 0..<n {
        x[i] = alternated[i]
      }
      self.dct2(x, output)
      reverse(output, n)
    }
    Dst(III) => {
      reverse(x, n)
      self.dct3(x, output)
      alternate(output, n)
    }
    Dst(IV) => {
      reverse(x, n)
      self.dct4(x, output)
      alternate(output, n)
    }
  }
  if orth {
    match self.algorithm {
      Dct(I) => {
        output[0] = output[0] * inv_sqrt2
        output[n - 1] = output[n - 1] * inv_sqrt2
      }
      Dct(II) => output[0] = output[0] * inv_sqrt2
      Dst(II) => output[n - 1] = output[n - 1] * inv_sqrt2
      _ => ()
    }
  }
  let f = effective_length(self.algorithm, n)
  let factor = match (norm, self.inverse) {
    (Backward, false) | (Forward, true) => 1.0
    (Backward, true) | (Forward, false) => 1.0 / f
    (Ortho, _) => 1.0 / f.sqrt()
  }
  if factor != 1.0 {
    for i in 0..<n {
      output[i] = output[i] * factor
    }
  }
}

///|
fn reverse(a : FixedArray[Double], n : Int32) -> Unit {
  for i in 0..<(n / 2) {
    let t = a[i]
    a[i] = a[n - 1 - i]
    a[n - 1 - i] = t
  }
}

///|
fn alternate(a : FixedArray[Double], n : Int32) -> Unit {
  for i in 0..<n {
    if i % 2 == 1 {
      a[i] = -a[i]
    }
  }
}

///|
/// y_k = x_0 + (-1)^k x_(n-1) + 2 Σ x_j cos(πjk/(n-1)): the real FFT of
/// the even extension of length 2(n - 1).
fn R2rPlan::dct1(
  self : R2rPlan,
  y : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let x = self.x
  let e = self.a
  let m = 2 * (n - 1)
  for i in 0..<n {
    e[i] = x[i]
  }
  for i in n..<m {
    e[i] = x[m - i]
  }
  self.real.unwrap().forward(e[0:m], self.b)
  for k in 0..<n {
    y[k] = self.b[2 * k]
  }
}

///|
/// y_k = 2 Σ x_j sin(π(k+1)(j+1)/(n+1)): minus the imaginary part of the
/// real FFT of the odd extension of length 2(n + 1).
fn R2rPlan::dst1(
  self : R2rPlan,
  y : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let x = self.x
  let e = self.a
  let m = 2 * (n + 1)
  e[0] = 0.0
  for i in 0..<n {
    e[i + 1] = x[i]
    e[m - 1 - i] = -x[i]
  }
  e[n + 1] = 0.0
  self.real.unwrap().forward(e[0:m], self.b)
  for k in 0..<n {
    y[k] = -self.b[2 * (k + 1) + 1]
  }
}

///|
/// Makhoul: v = (x_0, x_2, …, x_3, x_1), V = FFT(v),
/// y_k = 2 Re(exp(-iπk/(2n)) V_k).
fn R2rPlan::dct2(
  self : R2rPlan,
  x : FixedArray[Double],
  y : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let v = self.a
  for j in 0..<((n + 1) / 2) {
    v[j] = x[2 * j]
  }
  for j in 0..<(n / 2) {
    v[n - 1 - j] = x[2 * j + 1]
  }
  let spectrum = self.b
  self.real.unwrap().forward(v[0:n], spectrum)
  let half = n / 2
  for k in 0..<n {
    let (vr, vi) = if k <= half {
      (spectrum[2 * k], spectrum[2 * k + 1])
    } else {
      (spectrum[2 * (n - k)], -spectrum[2 * (n - k) + 1])
    }
    let wr = self.twiddles[2 * k]
    let wi = self.twiddles[2 * k + 1]
    y[k] = 2.0 * (wr * vr - wi * vi)
  }
}

///|
/// The transpose of `dct2`: V_k = (x_k - i x_(n-k)) exp(iπk/(2n)) is
/// Hermitian, its unscaled inverse real FFT v gives y_2j = v_j and
/// y_(2j+1) = v_(n-1-j).
fn R2rPlan::dct3(
  self : R2rPlan,
  x : FixedArray[Double],
  y : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let half = n / 2
  let spectrum = self.a
  for k in 0..<=half {
    let xr = x[k]
    let xi = if k == 0 { 0.0 } else { -x[n - k] }
    let er = self.twiddles[2 * k]
    let ei = self.twiddles[2 * k + 1]
    spectrum[2 * k] = xr * er - xi * ei
    spectrum[2 * k + 1] = xr * ei + xi * er
  }
  let v = self.b
  self.real.unwrap().inverse(spectrum[0:2 * (half + 1)], v, norm=Forward)
  for j in 0..<((n + 1) / 2) {
    y[2 * j] = v[j]
  }
  for j in 0..<(n / 2) {
    y[2 * j + 1] = v[n - 1 - j]
  }
}

///|
/// Even n: t_j = (x_2j + i x_(n-1-2j)) exp(-iπ(4j+1)/(4n)), T = FFT_(n/2)(t),
/// u_j = T_j exp(-iπj/n), y_2j = 2 Re u_j, y_(n-1-2j) = -2 Im u_j.
/// Odd n: z_j = x_j exp(-iπj/(2n)) zero-padded to 2n, Z = FFT_2n(z),
/// y_k = 2 Re(exp(-iπ(2k+1)/(4n)) Z_k).
fn R2rPlan::dct4(
  self : R2rPlan,
  x : FixedArray[Double],
  y : FixedArray[Double],
) -> Unit raise @fft.FftError {
  let n = self.n
  let a = self.a
  let tw = self.twiddles
  let post = self.post
  if n % 2 == 0 {
    let m = n / 2
    for j in 0..<m {
      let tr = x[2 * j]
      let ti = x[n - 1 - 2 * j]
      let cr = tw[2 * j]
      let ci = tw[2 * j + 1]
      a[2 * j] = tr * cr - ti * ci
      a[2 * j + 1] = tr * ci + ti * cr
    }
    self.complex.unwrap().forward(a)
    for j in 0..<m {
      let tr = a[2 * j]
      let ti = a[2 * j + 1]
      let pr = post[2 * j]
      let pi = post[2 * j + 1]
      y[2 * j] = 2.0 * (tr * pr - ti * pi)
      y[n - 1 - 2 * j] = -2.0 * (tr * pi + ti * pr)
    }
  } else {
    for j in 0..<n {
      a[2 * j] = x[j] * tw[2 * j]
      a[2 * j + 1] = x[j] * tw[2 * j + 1]
    }
    for i in (2 * n)..<(4 * n) {
      a[i] = 0.0
    }
    self.complex.unwrap().forward(a)
    for k in 0..<n {
      y[k] = 2.0 * (a[2 * k] * post[2 * k] - a[2 * k + 1] * post[2 * k + 1])
    }
  }
}

///|
fn one_dimensional(
  transform : Transform,
  inverse : Bool,
  x : ArrayView[Double],
  n : Int32?,
  norm : @fft.Norm,
  orthogonalize : Bool?,
) -> FixedArray[Double] raise @fft.FftError {
  let n = match n {
    Some(n) => n
    None => x.length()
  }
  let plan = R2rPlan::new(transform, n, inverse~)
  let input = FixedArray::makei(n, i => if i < x.length() { x[i] } else { 0.0 })
  let out = FixedArray::make(n, 0.0)
  plan.execute(input[:], out, norm~, orthogonalize?)
  out
}

///|
/// The DCT of `x`, as `scipy.fft.dct`; with `n`, `x` is cut or
/// zero-padded to n values first.
pub fn dct(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  one_dimensional(Dct(kind), false, x, n, norm, orthogonalize)
}

///|
/// The inverse of `dct` with the same arguments, as `scipy.fft.idct`.
pub fn idct(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  one_dimensional(Dct(kind), true, x, n, norm, orthogonalize)
}

///|
/// The DST of `x`, as `scipy.fft.dst`.
pub fn dst(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  one_dimensional(Dst(kind), false, x, n, norm, orthogonalize)
}

///|
/// The inverse of `dst`, as `scipy.fft.idst`.
pub fn idst(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  one_dimensional(Dst(kind), true, x, n, norm, orthogonalize)
}

///|
/// A transform over some axes (all when omitted) of a row-major array with
/// `shape`, in a new array, as `scipy.fft.dctn` and `dstn`; with `inverse`,
/// as `idctn` and `idstn`.
pub fn transform_n(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  transform : Transform,
  axes? : ArrayView[Int32],
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
  inverse~ : Bool = false,
) -> FixedArray[Double] raise @fft.FftError {
  guard shape.length() >= 1 else {
    raise @fft.InvalidParameter(name="shape", reason="no dimensions")
  }
  let mut total = 1
  for i, d in shape {
    guard d >= 1 else { raise @fft.InvalidDimension(axis=i, size=d) }
    total = total * d
  }
  guard x.length() == total else {
    raise @fft.ShapeMismatch(expected=total, got=x.length())
  }
  let axes = match axes {
    Some(a) => a.to_array()
    None => Array::makei(shape.length(), i => i)
  }
  for a in axes {
    guard a >= 0 && a < shape.length() else {
      raise @fft.InvalidAxis(axis=a, dims=shape.length())
    }
  }
  let buf = FixedArray::makei(total, i => x[i])
  for a in axes {
    let len = shape[a]
    let mut inner = 1
    for d in (a + 1)..<shape.length() {
      inner = inner * shape[d]
    }
    let outer = total / (len * inner)
    let plan = R2rPlan::new(transform, len, inverse~)
    let line = FixedArray::make(len, 0.0)
    let out = FixedArray::make(len, 0.0)
    for o in 0..<outer {
      for q in 0..<inner {
        let base = o * len * inner + q
        for k in 0..<len {
          line[k] = buf[base + k * inner]
        }
        plan.execute(line[:], out, norm~, orthogonalize?)
        for k in 0..<len {
          buf[base + k * inner] = out[k]
        }
      }
    }
  }
  buf
}
