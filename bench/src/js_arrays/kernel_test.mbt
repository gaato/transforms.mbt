// The FFT of gaato/fft (Stockham passes of radix 4, 2, 3 and a generic odd
// radix, Bluestein above prime factor 100), written once over a storage
// trait so the FixedArray[Double] and Float64Array versions run the same
// code. Twiddles come from @math.cos and @math.sin: both versions share
// them, and only the array type differs.

///|
#external
type F64

///|
extern "js" fn F64::make(n : Int32) -> F64 = "(n) => new Float64Array(n)"

///|
extern "js" fn F64::read(a : F64, i : Int32) -> Double = "(a, i) => a[i]"

///|
extern "js" fn F64::write(a : F64, i : Int32, v : Double) -> Unit = "(a, i, v) => { a[i] = v; }"

///|
trait Store {
  fn get(Self, Int32) -> Double
  fn put(Self, Int32, Double) -> Unit
  fn fresh(Self, Int32) -> Self
}

///|
impl Store for FixedArray[Double] with fn get(a, i) {
  a[i]
}

///|
impl Store for FixedArray[Double] with fn put(a, i, v) {
  a[i] = v
}

///|
impl Store for FixedArray[Double] with fn fresh(_, n) {
  FixedArray::make(n, 0.0)
}

///|
impl Store for F64 with fn get(a, i) {
  a.read(i)
}

///|
impl Store for F64 with fn put(a, i, v) {
  a.write(i, v)
}

///|
impl Store for F64 with fn fresh(_, n) {
  F64::make(n)
}

///|
fn[S : Store] roots(like : S, n : Int32) -> S {
  let r = like.fresh(2 * n)
  for k in 0..<n {
    let a = -2.0 * @math.PI * k.to_double() / n.to_double()
    r.put(2 * k, @math.cos(a))
    r.put(2 * k + 1, @math.sin(a))
  }
  r
}

///|
fn factorize(n : Int32) -> Array[Int32]? {
  let out = []
  let mut m = n
  while m % 4 == 0 {
    out.push(4)
    m = m / 4
  }
  if m % 2 == 0 {
    out.push(2)
    m = m / 2
  }
  let mut f = 3
  while m > 1 {
    if f * f > m {
      f = m
    }
    if m % f == 0 {
      if f > 100 {
        return None
      }
      out.push(f)
      m = m / f
    } else {
      f = f + 2
    }
  }
  Some(out)
}

///|
fn[S : Store] stockham(
  src : S,
  dst : S,
  n : Int32,
  radices : Array[Int32],
  w : S,
  sign : Int32,
) -> S {
  let mut x = src
  let mut y = dst
  let mut len = n
  let mut s = 1
  for r in radices {
    let m = len / r
    match r {
      2 => pass2(x, y, m, s, w, sign)
      3 => pass3(x, y, m, s, w, sign)
      4 => pass4(x, y, m, s, w, sign)
      _ => pass_odd(x, y, r, m, s, n, w, sign)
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
fn[S : Store] tw(w : S, e : Int32, sign : Int32) -> (Double, Double) {
  let wr = w.get(2 * e)
  let wi = w.get(2 * e + 1)
  if sign < 0 {
    (wr, wi)
  } else {
    (wr, -wi)
  }
}

///|
fn[S : Store] pass2(
  x : S,
  y : S,
  m : Int32,
  s : Int32,
  w : S,
  sign : Int32,
) -> Unit {
  for p in 0..<m {
    let (wr, wi) = tw(w, p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = 2 * (q + s * (p + m))
      let o0 = 2 * (q + s * 2 * p)
      let o1 = o0 + 2 * s
      let ar = x.get(i0)
      let ai = x.get(i0 + 1)
      let br = x.get(i1)
      let bi = x.get(i1 + 1)
      y.put(o0, ar + br)
      y.put(o0 + 1, ai + bi)
      let tr = ar - br
      let ti = ai - bi
      y.put(o1, tr * wr - ti * wi)
      y.put(o1 + 1, tr * wi + ti * wr)
    }
  }
}

///|
fn[S : Store] pass3(
  x : S,
  y : S,
  m : Int32,
  s : Int32,
  w : S,
  sign : Int32,
) -> Unit {
  let h = 0.8660254037844386
  for p in 0..<m {
    let (w1r, w1i) = tw(w, p * s, sign)
    let (w2r, w2i) = tw(w, 2 * p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = 2 * (q + s * (p + m))
      let i2 = 2 * (q + s * (p + 2 * m))
      let o0 = 2 * (q + s * 3 * p)
      let o1 = o0 + 2 * s
      let o2 = o1 + 2 * s
      let tr = x.get(i1) + x.get(i2)
      let ti = x.get(i1 + 1) + x.get(i2 + 1)
      let dr = x.get(i1) - x.get(i2)
      let di = x.get(i1 + 1) - x.get(i2 + 1)
      y.put(o0, x.get(i0) + tr)
      y.put(o0 + 1, x.get(i0 + 1) + ti)
      let mr = x.get(i0) - 0.5 * tr
      let mi = x.get(i0 + 1) - 0.5 * ti
      let (er, ei) = if sign < 0 {
        (h * di, -(h * dr))
      } else {
        (-(h * di), h * dr)
      }
      let ar = mr + er
      let ai = mi + ei
      let br = mr - er
      let bi = mi - ei
      y.put(o1, ar * w1r - ai * w1i)
      y.put(o1 + 1, ar * w1i + ai * w1r)
      y.put(o2, br * w2r - bi * w2i)
      y.put(o2 + 1, br * w2i + bi * w2r)
    }
  }
}

///|
fn[S : Store] pass4(
  x : S,
  y : S,
  m : Int32,
  s : Int32,
  w : S,
  sign : Int32,
) -> Unit {
  for p in 0..<m {
    let (w1r, w1i) = tw(w, p * s, sign)
    let (w2r, w2i) = tw(w, 2 * p * s, sign)
    let (w3r, w3i) = tw(w, 3 * p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = 2 * (q + s * (p + m))
      let i2 = 2 * (q + s * (p + 2 * m))
      let i3 = 2 * (q + s * (p + 3 * m))
      let o0 = 2 * (q + s * 4 * p)
      let o1 = o0 + 2 * s
      let o2 = o1 + 2 * s
      let o3 = o2 + 2 * s
      let t0r = x.get(i0) + x.get(i2)
      let t0i = x.get(i0 + 1) + x.get(i2 + 1)
      let t1r = x.get(i0) - x.get(i2)
      let t1i = x.get(i0 + 1) - x.get(i2 + 1)
      let t2r = x.get(i1) + x.get(i3)
      let t2i = x.get(i1 + 1) + x.get(i3 + 1)
      let t3r = x.get(i1) - x.get(i3)
      let t3i = x.get(i1 + 1) - x.get(i3 + 1)
      let (ur, ui) = if sign < 0 { (t3i, -t3r) } else { (-t3i, t3r) }
      y.put(o0, t0r + t2r)
      y.put(o0 + 1, t0i + t2i)
      let ar = t1r + ur
      let ai = t1i + ui
      let br = t0r - t2r
      let bi = t0i - t2i
      let cr = t1r - ur
      let ci = t1i - ui
      y.put(o1, ar * w1r - ai * w1i)
      y.put(o1 + 1, ar * w1i + ai * w1r)
      y.put(o2, br * w2r - bi * w2i)
      y.put(o2 + 1, br * w2i + bi * w2r)
      y.put(o3, cr * w3r - ci * w3i)
      y.put(o3 + 1, cr * w3i + ci * w3r)
    }
  }
}

///|
fn[S : Store] pass_odd(
  x : S,
  y : S,
  r : Int32,
  m : Int32,
  s : Int32,
  n : Int32,
  w : S,
  sign : Int32,
) -> Unit {
  let a = x.fresh(2 * r)
  let step = n / r
  for p in 0..<m {
    for q in 0..<s {
      for j in 0..<r {
        let i = 2 * (q + s * (p + j * m))
        a.put(2 * j, x.get(i))
        a.put(2 * j + 1, x.get(i + 1))
      }
      for k in 0..<r {
        let mut sr = a.get(0)
        let mut si = a.get(1)
        for j in 1..<r {
          let (cr, ci) = tw(w, j * k % r * step, sign)
          let ar = a.get(2 * j)
          let ai = a.get(2 * j + 1)
          sr = sr + (ar * cr - ai * ci)
          si = si + (ar * ci + ai * cr)
        }
        let (wr, wi) = tw(w, p * k * s, sign)
        let o = 2 * (q + s * (r * p + k))
        y.put(o, sr * wr - si * wi)
        y.put(o + 1, sr * wi + si * wr)
      }
    }
  }
}

///|
/// A forward transform of n values, in the same steps as gaato/fft's
/// ComplexPlan: gather into owned scratch, transform, scale, copy back.
struct Plan[S] {
  n : Int32
  radices : Array[Int32]
  roots : S
  a : S
  b : S
  // Bluestein, when n has a prime factor above 100.
  m : Int32
  m_radices : Array[Int32]
  m_roots : S
  chirp : S
  kernel : S
}

///|
fn[S : Store] Plan::new(like : S, n : Int32) -> Plan[S] {
  match factorize(n) {
    Some(radices) =>
      {
        n,
        radices,
        roots: roots(like, n),
        a: like.fresh(2 * n),
        b: like.fresh(2 * n),
        m: 0,
        m_radices: [],
        m_roots: like.fresh(0),
        chirp: like.fresh(0),
        kernel: like.fresh(0),
      }
    None => {
      let mut m = 2 * n - 1
      while factorize(m).map(f => f.iter().all(r => r <= 7)) != Some(true) {
        m = m + 1
      }
      let m_radices = factorize(m).unwrap()
      let m_roots = roots(like, m)
      let chirp = like.fresh(2 * n)
      for k in 0..<n {
        let e = (k.to_int64() * k.to_int64() % (2L * n.to_int64())).to_double()
        let a = -@math.PI * e / n.to_double()
        chirp.put(2 * k, @math.cos(a))
        chirp.put(2 * k + 1, @math.sin(a))
      }
      let k0 = like.fresh(2 * m)
      k0.put(0, chirp.get(0))
      k0.put(1, -chirp.get(1))
      for j in 1..<n {
        k0.put(2 * j, chirp.get(2 * j))
        k0.put(2 * j + 1, -chirp.get(2 * j + 1))
        k0.put(2 * (m - j), chirp.get(2 * j))
        k0.put(2 * (m - j) + 1, -chirp.get(2 * j + 1))
      }
      let spec = stockham(k0, like.fresh(2 * m), m, m_radices, m_roots, -1)
      let kernel = like.fresh(2 * m)
      for i in 0..<(2 * m) {
        kernel.put(i, spec.get(i) / m.to_double())
      }
      {
        n,
        radices: [],
        roots: like.fresh(0),
        a: like.fresh(2 * m),
        b: like.fresh(2 * m),
        m,
        m_radices,
        m_roots,
        chirp,
        kernel,
      }
    }
  }
}

///|
fn[S : Store] Plan::forward(self : Plan[S], buf : S) -> Unit {
  let n = self.n
  let a = self.a
  for i in 0..<(2 * n) {
    a.put(i, buf.get(i))
  }
  let out = if self.m == 0 {
    stockham(a, self.b, n, self.radices, self.roots, -1)
  } else {
    for j in 0..<n {
      let xr = a.get(2 * j)
      let xi = a.get(2 * j + 1)
      let cr = self.chirp.get(2 * j)
      let ci = self.chirp.get(2 * j + 1)
      a.put(2 * j, xr * cr - xi * ci)
      a.put(2 * j + 1, xr * ci + xi * cr)
    }
    for i in (2 * n)..<(2 * self.m) {
      a.put(i, 0.0)
    }
    let spec = stockham(a, self.b, self.m, self.m_radices, self.m_roots, -1)
    for i in 0..<self.m {
      let ar = spec.get(2 * i)
      let ai = spec.get(2 * i + 1)
      let kr = self.kernel.get(2 * i)
      let ki = self.kernel.get(2 * i + 1)
      spec.put(2 * i, ar * kr - ai * ki)
      spec.put(2 * i + 1, ar * ki + ai * kr)
    }
    let other = if physical_equal(spec, a) { self.b } else { a }
    let conv = stockham(spec, other, self.m, self.m_radices, self.m_roots, 1)
    for k in 0..<n {
      let vr = conv.get(2 * k)
      let vi = conv.get(2 * k + 1)
      let cr = self.chirp.get(2 * k)
      let ci = self.chirp.get(2 * k + 1)
      conv.put(2 * k, vr * cr - vi * ci)
      conv.put(2 * k + 1, vr * ci + vi * cr)
    }
    conv
  }
  // Orthonormal scaling, as gaato/fft's Norm::Ortho, so repeated
  // transforms keep their values bounded.
  let f = 1.0 / n.to_double().sqrt()
  for i in 0..<(2 * n) {
    buf.put(i, out.get(i) * f)
  }
}
