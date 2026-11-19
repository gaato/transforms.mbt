///|
/// One stage of a mixed-radix transform.
#derive(Eq, Debug)
pub(all) enum Pass {
  Radix2
  Radix3
  Radix4
  Radix5
  Radix7
  /// A generic odd radix, O(r²) per butterfly; used up to the Bluestein
  /// threshold.
  Odd(Int32)
}

///|
pub fn Pass::radix(self : Pass) -> Int32 {
  match self {
    Radix2 => 2
    Radix3 => 3
    Radix4 => 4
    Radix5 => 5
    Radix7 => 7
    Odd(r) => r
  }
}

///|
/// Above this largest prime factor a length goes through Bluestein instead
/// of a generic odd pass. Set from measurements.
pub let bluestein_threshold : Int32 = 100

///|
/// The passes for n, radix 4 first, or `None` when its largest prime factor
/// is above `bluestein_threshold`.
pub fn factorize(n : Int32) -> Array[Pass]? {
  let passes = []
  let mut m = n
  while m % 4 == 0 {
    passes.push(Radix4)
    m = m / 4
  }
  if m % 2 == 0 {
    passes.push(Radix2)
    m = m / 2
  }
  let mut f = 3
  while m > 1 {
    if f * f > m {
      f = m
    }
    if m % f == 0 {
      if f > bluestein_threshold {
        return None
      }
      passes.push(
        match f {
          3 => Radix3
          5 => Radix5
          7 => Radix7
          _ => Odd(f)
        },
      )
      m = m / f
    } else {
      f = f + 2
    }
  }
  Some(passes)
}

///|
fn is_smooth(n : Int32) -> Bool {
  let mut m = n
  for p in [2, 3, 5, 7] {
    while m % p == 0 {
      m = m / p
    }
  }
  m == 1
}

///|
/// The smallest m ≥ n whose prime factors are all at most 7.
pub fn next_smooth(n : Int32) -> Int32 {
  let mut m = if n < 1 { 1 } else { n }
  while !is_smooth(m) {
    m = m + 1
  }
  m
}

///|
/// The twiddle W^e = exp(sign·2πie/N) from the forward root table.
#inline
fn[T : Real] twiddle(roots : FixedArray[T], e : Int32, sign : Int32) -> (T, T) {
  let wr = roots[2 * e]
  let wi = roots[2 * e + 1]
  if sign < 0 {
    (wr, wi)
  } else {
    (wr, -wi)
  }
}

///|
/// A Stockham auto-sort transform of n complex values: each pass reads one
/// buffer and writes the other, so no bit-reversal permutation is needed and
/// memory is read in order. `roots` is the forward table of n roots and
/// `sign` is -1 forward and +1 inverse. Returns whichever of `src` and `dst`
/// holds the result. No scaling.
///
/// A pass of radix r over sub-length len = r·m and stride s (the product of
/// the radices before it) maps a[q + s(p + jm)], j < r, to the DFT of size r
/// times W^(pks), written at q + s(rp + k).
pub fn[T : Real] stockham(
  src : FixedArray[T],
  dst : FixedArray[T],
  n : Int32,
  passes : ArrayView[Pass],
  roots : FixedArray[T],
  sign : Int32,
) -> FixedArray[T] {
  let mut x = src
  let mut y = dst
  let mut len = n
  let mut s = 1
  for pass in passes {
    let r = pass.radix()
    let m = len / r
    match pass {
      Radix2 => pass2(x, y, m, s, roots, sign)
      Radix3 => pass3(x, y, m, s, roots, sign)
      Radix4 => pass4(x, y, m, s, roots, sign)
      _ => pass_odd(x, y, r, m, s, n, roots, sign)
    }
    len = m
    s = s * r
    let t = x
    x = y
    y = t
  }
  x
}

///|
fn[T : Real] pass2(
  x : FixedArray[T],
  y : FixedArray[T],
  m : Int32,
  s : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  for p in 0..<m {
    let (wr, wi) = twiddle(roots, p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = 2 * (q + s * (p + m))
      let o0 = 2 * (q + s * 2 * p)
      let o1 = o0 + 2 * s
      let ar = x[i0]
      let ai = x[i0 + 1]
      let br = x[i1]
      let bi = x[i1 + 1]
      y[o0] = ar + br
      y[o0 + 1] = ai + bi
      let tr = ar - br
      let ti = ai - bi
      y[o1] = tr * wr - ti * wi
      y[o1 + 1] = tr * wi + ti * wr
    }
  }
}

///|
fn[T : Real] pass3(
  x : FixedArray[T],
  y : FixedArray[T],
  m : Int32,
  s : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  let half = T::from_double(0.5)
  // sin(2π/3) = √3/2, correctly rounded.
  let h = T::from_double(0.8660254037844386)
  for p in 0..<m {
    let (w1r, w1i) = twiddle(roots, p * s, sign)
    let (w2r, w2i) = twiddle(roots, 2 * p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = 2 * (q + s * (p + m))
      let i2 = 2 * (q + s * (p + 2 * m))
      let o0 = 2 * (q + s * 3 * p)
      let o1 = o0 + 2 * s
      let o2 = o1 + 2 * s
      let tr = x[i1] + x[i2]
      let ti = x[i1 + 1] + x[i2 + 1]
      let dr = x[i1] - x[i2]
      let di = x[i1 + 1] - x[i2 + 1]
      y[o0] = x[i0] + tr
      y[o0 + 1] = x[i0 + 1] + ti
      let mr = x[i0] - half * tr
      let mi = x[i0 + 1] - half * ti
      // sign·i·(√3/2)·d
      let (er, ei) = if sign < 0 {
        (h * di, -(h * dr))
      } else {
        (-(h * di), h * dr)
      }
      let ar = mr + er
      let ai = mi + ei
      let br = mr - er
      let bi = mi - ei
      y[o1] = ar * w1r - ai * w1i
      y[o1 + 1] = ar * w1i + ai * w1r
      y[o2] = br * w2r - bi * w2i
      y[o2 + 1] = br * w2i + bi * w2r
    }
  }
}

///|
fn[T : Real] pass4(
  x : FixedArray[T],
  y : FixedArray[T],
  m : Int32,
  s : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  for p in 0..<m {
    let (w1r, w1i) = twiddle(roots, p * s, sign)
    let (w2r, w2i) = twiddle(roots, 2 * p * s, sign)
    let (w3r, w3i) = twiddle(roots, 3 * p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = 2 * (q + s * (p + m))
      let i2 = 2 * (q + s * (p + 2 * m))
      let i3 = 2 * (q + s * (p + 3 * m))
      let o0 = 2 * (q + s * 4 * p)
      let o1 = o0 + 2 * s
      let o2 = o1 + 2 * s
      let o3 = o2 + 2 * s
      let t0r = x[i0] + x[i2]
      let t0i = x[i0 + 1] + x[i2 + 1]
      let t1r = x[i0] - x[i2]
      let t1i = x[i0 + 1] - x[i2 + 1]
      let t2r = x[i1] + x[i3]
      let t2i = x[i1 + 1] + x[i3 + 1]
      let t3r = x[i1] - x[i3]
      let t3i = x[i1 + 1] - x[i3 + 1]
      // ω·t3 with ω = sign·i
      let (ur, ui) = if sign < 0 { (t3i, -t3r) } else { (-t3i, t3r) }
      y[o0] = t0r + t2r
      y[o0 + 1] = t0i + t2i
      let ar = t1r + ur
      let ai = t1i + ui
      let br = t0r - t2r
      let bi = t0i - t2i
      let cr = t1r - ur
      let ci = t1i - ui
      y[o1] = ar * w1r - ai * w1i
      y[o1 + 1] = ar * w1i + ai * w1r
      y[o2] = br * w2r - bi * w2i
      y[o2 + 1] = br * w2i + bi * w2r
      y[o3] = cr * w3r - ci * w3i
      y[o3 + 1] = cr * w3i + ci * w3r
    }
  }
}

///|
fn[T : Real] pass_odd(
  x : FixedArray[T],
  y : FixedArray[T],
  r : Int32,
  m : Int32,
  s : Int32,
  n : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  let a : FixedArray[T] = FixedArray::make(2 * r, T::from_double(0.0))
  let step = n / r
  for p in 0..<m {
    for q in 0..<s {
      for j in 0..<r {
        let i = 2 * (q + s * (p + j * m))
        a[2 * j] = x[i]
        a[2 * j + 1] = x[i + 1]
      }
      for k in 0..<r {
        let mut sr = a[0]
        let mut si = a[1]
        for j in 1..<r {
          let (cr, ci) = twiddle(roots, j * k % r * step, sign)
          let ar = a[2 * j]
          let ai = a[2 * j + 1]
          sr = sr + (ar * cr - ai * ci)
          si = si + (ar * ci + ai * cr)
        }
        let (wr, wi) = twiddle(roots, p * k * s, sign)
        let o = 2 * (q + s * (r * p + k))
        y[o] = sr * wr - si * wi
        y[o + 1] = sr * wi + si * wr
      }
    }
  }
}

///|
/// Bluestein's algorithm: a length-n DFT as a cyclic convolution of length
/// m = next_smooth(2n - 1), with the chirp c_k = exp(-iπk²/n):
/// X_k = c_k Σ_j (x_j c_j) conj(c_(k-j)). The FFT of the conjugate chirp,
/// already divided by m, is computed once. A Bluestein value owns its
/// scratch.
pub struct Bluestein[T] {
  n : Int32
  m : Int32
  chirp : FixedArray[T]
  kernel : FixedArray[T]
  passes : Array[Pass]
  roots : FixedArray[T]
  a : FixedArray[T]
  b : FixedArray[T]
}

///|
pub fn[T : Real] Bluestein::new(n : Int32) -> Bluestein[T] {
  let m = next_smooth(2 * n - 1)
  let passes = factorize(m).unwrap()
  let roots : FixedArray[T] = convert(roots(m))
  let c = chirp(n)
  let k = FixedArray::make(2 * m, 0.0)
  k[0] = c[0]
  k[1] = -c[1]
  for j in 1..<n {
    k[2 * j] = c[2 * j]
    k[2 * j + 1] = -c[2 * j + 1]
    k[2 * (m - j)] = c[2 * j]
    k[2 * (m - j) + 1] = -c[2 * j + 1]
  }
  let a : FixedArray[T] = convert(k)
  let b : FixedArray[T] = FixedArray::make(2 * m, T::from_double(0.0))
  let spectrum = stockham(a, b, m, passes, roots, -1)
  let scale = T::from_double(1.0 / m.to_double())
  let kernel = FixedArray::makei(2 * m, i => spectrum[i] * scale)
  { n, m, chirp: convert(c), kernel, passes, roots, a, b, }
}

///|
/// Transforms the n interleaved values of `buf` in place, without scaling.
/// The inverse runs as conj(DFT(conj x)), which is exact.
pub fn[T : Real] Bluestein::run(
  self : Bluestein[T],
  buf : FixedArray[T],
  sign : Int32,
) -> Unit {
  let n = self.n
  let m = self.m
  let zero = T::from_double(0.0)
  let a = self.a
  for j in 0..<n {
    let xr = buf[2 * j]
    let xi = if sign < 0 { buf[2 * j + 1] } else { -buf[2 * j + 1] }
    let cr = self.chirp[2 * j]
    let ci = self.chirp[2 * j + 1]
    a[2 * j] = xr * cr - xi * ci
    a[2 * j + 1] = xr * ci + xi * cr
  }
  a.fill(zero, start=2 * n)
  let spectrum = stockham(a, self.b, m, self.passes, self.roots, -1)
  for i in 0..<m {
    let ar = spectrum[2 * i]
    let ai = spectrum[2 * i + 1]
    let kr = self.kernel[2 * i]
    let ki = self.kernel[2 * i + 1]
    spectrum[2 * i] = ar * kr - ai * ki
    spectrum[2 * i + 1] = ar * ki + ai * kr
  }
  let other = if physical_equal(spectrum, a) { self.b } else { a }
  let conv = stockham(spectrum, other, m, self.passes, self.roots, 1)
  for k in 0..<n {
    let vr = conv[2 * k]
    let vi = conv[2 * k + 1]
    let cr = self.chirp[2 * k]
    let ci = self.chirp[2 * k + 1]
    buf[2 * k] = vr * cr - vi * ci
    let im = vr * ci + vi * cr
    buf[2 * k + 1] = if sign < 0 { im } else { -im }
  }
}
