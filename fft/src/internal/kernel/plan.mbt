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
///
/// The passes below read and write without bounds checks: a plan fixes
/// every index from n and its factors, the oracle tests cover every pass,
/// and checked access costs a call per element on Wasm.
#inline
fn[T : Real] twiddle(roots : FixedArray[T], e : Int32, sign : Int32) -> (T, T) {
  let wr = roots.unsafe_get(2 * e)
  let wi = roots.unsafe_get(2 * e + 1)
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
      Radix5 => pass5(x, y, m, s, roots, sign)
      Radix7 => pass7(x, y, m, s, roots, sign)
      Odd(_) => pass_odd(x, y, r, m, s, n, roots, sign)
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
      let ar = x.unsafe_get(i0)
      let ai = x.unsafe_get(i0 + 1)
      let br = x.unsafe_get(i1)
      let bi = x.unsafe_get(i1 + 1)
      y.unsafe_set(o0, ar + br)
      y.unsafe_set(o0 + 1, ai + bi)
      let tr = ar - br
      let ti = ai - bi
      y.unsafe_set(o1, tr * wr - ti * wi)
      y.unsafe_set(o1 + 1, tr * wi + ti * wr)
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
  let h = T::from_double(s3_1)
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
      let tr = x.unsafe_get(i1) + x.unsafe_get(i2)
      let ti = x.unsafe_get(i1 + 1) + x.unsafe_get(i2 + 1)
      let dr = x.unsafe_get(i1) - x.unsafe_get(i2)
      let di = x.unsafe_get(i1 + 1) - x.unsafe_get(i2 + 1)
      y.unsafe_set(o0, x.unsafe_get(i0) + tr)
      y.unsafe_set(o0 + 1, x.unsafe_get(i0 + 1) + ti)
      let mr = x.unsafe_get(i0) - half * tr
      let mi = x.unsafe_get(i0 + 1) - half * ti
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
      y.unsafe_set(o1, ar * w1r - ai * w1i)
      y.unsafe_set(o1 + 1, ar * w1i + ai * w1r)
      y.unsafe_set(o2, br * w2r - bi * w2i)
      y.unsafe_set(o2 + 1, br * w2i + bi * w2r)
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
      let t0r = x.unsafe_get(i0) + x.unsafe_get(i2)
      let t0i = x.unsafe_get(i0 + 1) + x.unsafe_get(i2 + 1)
      let t1r = x.unsafe_get(i0) - x.unsafe_get(i2)
      let t1i = x.unsafe_get(i0 + 1) - x.unsafe_get(i2 + 1)
      let t2r = x.unsafe_get(i1) + x.unsafe_get(i3)
      let t2i = x.unsafe_get(i1 + 1) + x.unsafe_get(i3 + 1)
      let t3r = x.unsafe_get(i1) - x.unsafe_get(i3)
      let t3i = x.unsafe_get(i1 + 1) - x.unsafe_get(i3 + 1)
      // ω·t3 with ω = sign·i
      let (ur, ui) = if sign < 0 { (t3i, -t3r) } else { (-t3i, t3r) }
      y.unsafe_set(o0, t0r + t2r)
      y.unsafe_set(o0 + 1, t0i + t2i)
      let ar = t1r + ur
      let ai = t1i + ui
      let br = t0r - t2r
      let bi = t0i - t2i
      let cr = t1r - ur
      let ci = t1i - ui
      y.unsafe_set(o1, ar * w1r - ai * w1i)
      y.unsafe_set(o1 + 1, ar * w1i + ai * w1r)
      y.unsafe_set(o2, br * w2r - bi * w2i)
      y.unsafe_set(o2 + 1, br * w2i + bi * w2r)
      y.unsafe_set(o3, cr * w3r - ci * w3i)
      y.unsafe_set(o3 + 1, cr * w3i + ci * w3r)
    }
  }
}

///|
/// Writes y·w for the k-th output of a butterfly.
#inline
fn[T : Real] put(
  y : FixedArray[T],
  o : Int32,
  vr : T,
  vi : T,
  wr : T,
  wi : T,
) -> Unit {
  y.unsafe_set(o, vr * wr - vi * wi)
  y.unsafe_set(o + 1, vr * wi + vi * wr)
}

///|
/// Radix 5: with t_k = a_k + a_(5-k), d_k = a_k - a_(5-k),
/// y_k = a0 + Σ cos(2πjk/5) t_j ± i·sign Σ sin(2πjk/5) d_j.
fn[T : Real] pass5(
  x : FixedArray[T],
  y : FixedArray[T],
  m : Int32,
  s : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  let c1 = T::from_double(c5_1)
  let c2 = T::from_double(c5_2)
  let s1 = T::from_double(if sign < 0 { -s5_1 } else { s5_1 })
  let s2 = T::from_double(if sign < 0 { -s5_2 } else { s5_2 })
  for p in 0..<m {
    let (w1r, w1i) = twiddle(roots, p * s, sign)
    let (w2r, w2i) = twiddle(roots, 2 * p * s, sign)
    let (w3r, w3i) = twiddle(roots, 3 * p * s, sign)
    let (w4r, w4i) = twiddle(roots, 4 * p * s, sign)
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let i1 = i0 + 2 * s * m
      let i2 = i1 + 2 * s * m
      let i3 = i2 + 2 * s * m
      let i4 = i3 + 2 * s * m
      let a0r = x.unsafe_get(i0)
      let a0i = x.unsafe_get(i0 + 1)
      let t1r = x.unsafe_get(i1) + x.unsafe_get(i4)
      let t1i = x.unsafe_get(i1 + 1) + x.unsafe_get(i4 + 1)
      let t2r = x.unsafe_get(i2) + x.unsafe_get(i3)
      let t2i = x.unsafe_get(i2 + 1) + x.unsafe_get(i3 + 1)
      let d1r = x.unsafe_get(i1) - x.unsafe_get(i4)
      let d1i = x.unsafe_get(i1 + 1) - x.unsafe_get(i4 + 1)
      let d2r = x.unsafe_get(i2) - x.unsafe_get(i3)
      let d2i = x.unsafe_get(i2 + 1) - x.unsafe_get(i3 + 1)
      let o0 = 2 * (q + s * 5 * p)
      let o1 = o0 + 2 * s
      let o2 = o1 + 2 * s
      let o3 = o2 + 2 * s
      let o4 = o3 + 2 * s
      y.unsafe_set(o0, a0r + t1r + t2r)
      y.unsafe_set(o0 + 1, a0i + t1i + t2i)
      let m1r = a0r + c1 * t1r + c2 * t2r
      let m1i = a0i + c1 * t1i + c2 * t2i
      let m2r = a0r + c2 * t1r + c1 * t2r
      let m2i = a0i + c2 * t1i + c1 * t2i
      // i·(s1 d1 + s2 d2) and i·(s2 d1 - s1 d2)
      let n1r = -(s1 * d1i + s2 * d2i)
      let n1i = s1 * d1r + s2 * d2r
      let n2r = -(s2 * d1i - s1 * d2i)
      let n2i = s2 * d1r - s1 * d2r
      put(y, o1, m1r + n1r, m1i + n1i, w1r, w1i)
      put(y, o4, m1r - n1r, m1i - n1i, w4r, w4i)
      put(y, o2, m2r + n2r, m2i + n2i, w2r, w2i)
      put(y, o3, m2r - n2r, m2i - n2i, w3r, w3i)
    }
  }
}

///|
/// Radix 7, as radix 5 with three pairs.
fn[T : Real] pass7(
  x : FixedArray[T],
  y : FixedArray[T],
  m : Int32,
  s : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  let c1 = T::from_double(c7_1)
  let c2 = T::from_double(c7_2)
  let c3 = T::from_double(c7_3)
  let g = if sign < 0 { -1.0 } else { 1.0 }
  let s1 = T::from_double(g * s7_1)
  let s2 = T::from_double(g * s7_2)
  let s3 = T::from_double(g * s7_3)
  for p in 0..<m {
    let ws : FixedArray[(T, T)] = FixedArray::makei(7, k => {
      twiddle(roots, k * p * s, sign)
    })
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let st = 2 * s * m
      let a0r = x.unsafe_get(i0)
      let a0i = x.unsafe_get(i0 + 1)
      let t1r = x.unsafe_get(i0 + st) + x.unsafe_get(i0 + 6 * st)
      let t1i = x.unsafe_get(i0 + st + 1) + x.unsafe_get(i0 + 6 * st + 1)
      let t2r = x.unsafe_get(i0 + 2 * st) + x.unsafe_get(i0 + 5 * st)
      let t2i = x.unsafe_get(i0 + 2 * st + 1) + x.unsafe_get(i0 + 5 * st + 1)
      let t3r = x.unsafe_get(i0 + 3 * st) + x.unsafe_get(i0 + 4 * st)
      let t3i = x.unsafe_get(i0 + 3 * st + 1) + x.unsafe_get(i0 + 4 * st + 1)
      let d1r = x.unsafe_get(i0 + st) - x.unsafe_get(i0 + 6 * st)
      let d1i = x.unsafe_get(i0 + st + 1) - x.unsafe_get(i0 + 6 * st + 1)
      let d2r = x.unsafe_get(i0 + 2 * st) - x.unsafe_get(i0 + 5 * st)
      let d2i = x.unsafe_get(i0 + 2 * st + 1) - x.unsafe_get(i0 + 5 * st + 1)
      let d3r = x.unsafe_get(i0 + 3 * st) - x.unsafe_get(i0 + 4 * st)
      let d3i = x.unsafe_get(i0 + 3 * st + 1) - x.unsafe_get(i0 + 4 * st + 1)
      let o0 = 2 * (q + s * 7 * p)
      let os = 2 * s
      y.unsafe_set(o0, a0r + t1r + t2r + t3r)
      y.unsafe_set(o0 + 1, a0i + t1i + t2i + t3i)
      // j = 1: (c1, s1) (c2, s2) (c3, s3)
      let m1r = a0r + c1 * t1r + c2 * t2r + c3 * t3r
      let m1i = a0i + c1 * t1i + c2 * t2i + c3 * t3i
      let e1r = s1 * d1r + s2 * d2r + s3 * d3r
      let e1i = s1 * d1i + s2 * d2i + s3 * d3i
      // j = 2: (c2, s2) (c3, -s3) (c1, -s1)
      let m2r = a0r + c2 * t1r + c3 * t2r + c1 * t3r
      let m2i = a0i + c2 * t1i + c3 * t2i + c1 * t3i
      let e2r = s2 * d1r - s3 * d2r - s1 * d3r
      let e2i = s2 * d1i - s3 * d2i - s1 * d3i
      // j = 3: (c3, s3) (c1, -s1) (c2, s2)
      let m3r = a0r + c3 * t1r + c1 * t2r + c2 * t3r
      let m3i = a0i + c3 * t1i + c1 * t2i + c2 * t3i
      let e3r = s3 * d1r - s1 * d2r + s2 * d3r
      let e3i = s3 * d1i - s1 * d2i + s2 * d3i
      // i·e = (-e_im, e_re)
      let (w1r, w1i) = ws.unsafe_get(1)
      let (w2r, w2i) = ws.unsafe_get(2)
      let (w3r, w3i) = ws.unsafe_get(3)
      let (w4r, w4i) = ws.unsafe_get(4)
      let (w5r, w5i) = ws.unsafe_get(5)
      let (w6r, w6i) = ws.unsafe_get(6)
      put(y, o0 + os, m1r - e1i, m1i + e1r, w1r, w1i)
      put(y, o0 + 6 * os, m1r + e1i, m1i - e1r, w6r, w6i)
      put(y, o0 + 2 * os, m2r - e2i, m2i + e2r, w2r, w2i)
      put(y, o0 + 5 * os, m2r + e2i, m2i - e2r, w5r, w5i)
      put(y, o0 + 3 * os, m3r - e3i, m3i + e3r, w3r, w3i)
      put(y, o0 + 4 * os, m3r + e3i, m3i - e3r, w4r, w4i)
    }
  }
}

///|
/// A generic odd radix r: pairs j and r - j as radix 5 does, over a table
/// of the r roots ω^q (q < r), so no index arithmetic beyond an increment
/// and a wrap per term. O(r²/2) per butterfly.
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
  let zero = T::from_double(0.0)
  let h = (r - 1) / 2
  let step = n / r
  let cs : FixedArray[T] = FixedArray::make(r, zero)
  let sn : FixedArray[T] = FixedArray::make(r, zero)
  for q in 0..<r {
    let (c, si) = twiddle(roots, q * step, sign)
    cs.unsafe_set(q, c)
    sn.unsafe_set(q, si)
  }
  let t : FixedArray[T] = FixedArray::make(2 * (h + 1), zero)
  let d : FixedArray[T] = FixedArray::make(2 * (h + 1), zero)
  let ws : FixedArray[T] = FixedArray::make(2 * r, zero)
  for p in 0..<m {
    for k in 0..<r {
      let (wr, wi) = twiddle(roots, p * k * s, sign)
      ws.unsafe_set(2 * k, wr)
      ws.unsafe_set(2 * k + 1, wi)
    }
    for q in 0..<s {
      let i0 = 2 * (q + s * p)
      let st = 2 * s * m
      let a0r = x.unsafe_get(i0)
      let a0i = x.unsafe_get(i0 + 1)
      let mut sumr = a0r
      let mut sumi = a0i
      for j in 1..<=h {
        let ij = i0 + j * st
        let ik = i0 + (r - j) * st
        t.unsafe_set(2 * j, x.unsafe_get(ij) + x.unsafe_get(ik))
        t.unsafe_set(2 * j + 1, x.unsafe_get(ij + 1) + x.unsafe_get(ik + 1))
        d.unsafe_set(2 * j, x.unsafe_get(ij) - x.unsafe_get(ik))
        d.unsafe_set(2 * j + 1, x.unsafe_get(ij + 1) - x.unsafe_get(ik + 1))
        sumr = sumr + t.unsafe_get(2 * j)
        sumi = sumi + t.unsafe_get(2 * j + 1)
      }
      let o0 = 2 * (q + s * r * p)
      let os = 2 * s
      y.unsafe_set(o0, sumr)
      y.unsafe_set(o0 + 1, sumi)
      for k in 1..<=h {
        let mut mr = a0r
        let mut mi = a0i
        let mut er = zero
        let mut ei = zero
        let mut idx = 0
        for j in 1..<=h {
          idx = idx + k
          if idx >= r {
            idx = idx - r
          }
          let c = cs.unsafe_get(idx)
          let si = sn.unsafe_get(idx)
          mr = mr + c * t.unsafe_get(2 * j)
          mi = mi + c * t.unsafe_get(2 * j + 1)
          er = er + si * d.unsafe_get(2 * j)
          ei = ei + si * d.unsafe_get(2 * j + 1)
        }
        put(
          y,
          o0 + k * os,
          mr - ei,
          mi + er,
          ws.unsafe_get(2 * k),
          ws.unsafe_get(2 * k + 1),
        )
        put(
          y,
          o0 + (r - k) * os,
          mr + ei,
          mi - er,
          ws.unsafe_get(2 * (r - k)),
          ws.unsafe_get(2 * (r - k) + 1),
        )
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
