///|
/// One stage of a mixed-radix transform.
#derive(Eq, Debug)
pub(all) enum Pass {
  Radix2
  Radix3
  Radix4
  Radix5
  Radix7
  Radix8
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
    Radix8 => 8
    Odd(r) => r
  }
}

///|
/// Above this largest prime factor a length goes through Bluestein instead
/// of a generic odd pass. Set from measurements.
pub let bluestein_threshold : Int32 = 100

///|
/// The passes for n, powers of two first, or `None` when its largest prime
/// factor is above `bluestein_threshold`.
pub fn factorize(n : Int32) -> Array[Pass]? {
  let passes = []
  let mut m = n
  // Take three factors of two per pass. With exactly four left (16 times
  // an odd number), use 4 × 4 so that no radix-2 tail is needed.
  while m % 8 == 0 && m % 32 != 16 {
    passes.push(Radix8)
    m = m / 8
  }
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
/// Read the imaginary component of a twiddle at its interleaved offset.
/// Keeping it separate from the real part avoids allocating a pair for
/// every root read on native and Wasm.
///
/// The passes below read and write without bounds checks: a plan fixes
/// every index from n and its factors, the oracle tests cover every pass,
/// and checked access costs a call per element on Wasm.
#inline
fn[T : Real] twiddle_im(roots : FixedArray[T], i : Int32, sign : Int32) -> T {
  let wi = roots.unsafe_get(i + 1)
  if sign < 0 {
    wi
  } else {
    -wi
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
      Radix8 => pass8(x, y, m, s, roots, sign)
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
  let step = 2 * s * m
  for p in 0..<m {
    let j = 2 * p * s
    let wr = roots.unsafe_get(j)
    let wi = twiddle_im(roots, j, sign)
    for q in 0..<s {
      let i0 = j + 2 * q
      let i1 = i0 + step
      let o0 = 2 * j + 2 * q
      let o1 = o0 + 2 * s
      let ar = x.unsafe_get(i0)
      let ai = x.unsafe_get(i0 + 1)
      let br = x.unsafe_get(i1)
      let bi = x.unsafe_get(i1 + 1)
      y.unsafe_set(o0, ar + br)
      y.unsafe_set(o0 + 1, ai + bi)
      let tr = ar - br
      let ti = ai - bi
      if p == 0 {
        y.unsafe_set(o1, tr)
        y.unsafe_set(o1 + 1, ti)
      } else {
        put(y, o1, tr, ti, wr, wi)
      }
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
  let step = 2 * s * m
  for p in 0..<m {
    let j = 2 * p * s
    let w1r = roots.unsafe_get(j)
    let w1i = twiddle_im(roots, j, sign)
    let w2r = roots.unsafe_get(2 * j)
    let w2i = twiddle_im(roots, 2 * j, sign)
    for q in 0..<s {
      let i0 = j + 2 * q
      let i1 = i0 + step
      let i2 = i1 + step
      let o0 = 3 * j + 2 * q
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
  let step = 2 * s * m
  for p in 0..<m {
    let j = 2 * p * s
    let w1r = roots.unsafe_get(j)
    let w1i = twiddle_im(roots, j, sign)
    let w2r = roots.unsafe_get(2 * j)
    let w2i = twiddle_im(roots, 2 * j, sign)
    let w3r = roots.unsafe_get(3 * j)
    let w3i = twiddle_im(roots, 3 * j, sign)
    for q in 0..<s {
      let i0 = j + 2 * q
      let i1 = i0 + step
      let i2 = i1 + step
      let i3 = i2 + step
      let o0 = 4 * j + 2 * q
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
      // At p = 0 all roots are one. This covers the whole last pass.
      if p == 0 {
        y.unsafe_set(o1, ar)
        y.unsafe_set(o1 + 1, ai)
        y.unsafe_set(o2, br)
        y.unsafe_set(o2 + 1, bi)
        y.unsafe_set(o3, cr)
        y.unsafe_set(o3 + 1, ci)
      } else {
        put(y, o1, ar, ai, w1r, w1i)
        put(y, o2, br, bi, w2r, w2i)
        put(y, o3, cr, ci, w3r, w3i)
      }
    }
  }
}

///|
/// Combine the radix-4 transforms of even and odd inputs. The nontrivial
/// eighth roots are (±1 ± i)/√2, so each needs only two real multiplies.
fn[T : Real] pass8(
  x : FixedArray[T],
  y : FixedArray[T],
  m : Int32,
  s : Int32,
  roots : FixedArray[T],
  sign : Int32,
) -> Unit {
  let h = T::from_double(inv_sqrt2)
  let step = 2 * s * m
  for p in 0..<m {
    let j = 2 * p * s
    let w1r = roots.unsafe_get(j)
    let w1i = twiddle_im(roots, j, sign)
    let w2r = roots.unsafe_get(2 * j)
    let w2i = twiddle_im(roots, 2 * j, sign)
    let w3r = roots.unsafe_get(3 * j)
    let w3i = twiddle_im(roots, 3 * j, sign)
    let w4r = roots.unsafe_get(4 * j)
    let w4i = twiddle_im(roots, 4 * j, sign)
    let w5r = roots.unsafe_get(5 * j)
    let w5i = twiddle_im(roots, 5 * j, sign)
    let w6r = roots.unsafe_get(6 * j)
    let w6i = twiddle_im(roots, 6 * j, sign)
    let w7r = roots.unsafe_get(7 * j)
    let w7i = twiddle_im(roots, 7 * j, sign)
    for q in 0..<s {
      let i0 = j + 2 * q
      let i1 = i0 + step
      let i2 = i1 + step
      let i3 = i2 + step
      let i4 = i3 + step
      let i5 = i4 + step
      let i6 = i5 + step
      let i7 = i6 + step
      let o0 = 8 * j + 2 * q
      let o1 = o0 + 2 * s
      let o2 = o1 + 2 * s
      let o3 = o2 + 2 * s
      let o4 = o3 + 2 * s
      let o5 = o4 + 2 * s
      let o6 = o5 + 2 * s
      let o7 = o6 + 2 * s
      // Even indices.
      let a0r = x.unsafe_get(i0) + x.unsafe_get(i4)
      let a0i = x.unsafe_get(i0 + 1) + x.unsafe_get(i4 + 1)
      let a1r = x.unsafe_get(i0) - x.unsafe_get(i4)
      let a1i = x.unsafe_get(i0 + 1) - x.unsafe_get(i4 + 1)
      let a2r = x.unsafe_get(i2) + x.unsafe_get(i6)
      let a2i = x.unsafe_get(i2 + 1) + x.unsafe_get(i6 + 1)
      let a3r = x.unsafe_get(i2) - x.unsafe_get(i6)
      let a3i = x.unsafe_get(i2 + 1) - x.unsafe_get(i6 + 1)
      let ar = if sign < 0 { a3i } else { -a3i }
      let ai = if sign < 0 { -a3r } else { a3r }
      let e0r = a0r + a2r
      let e0i = a0i + a2i
      let e1r = a1r + ar
      let e1i = a1i + ai
      let e2r = a0r - a2r
      let e2i = a0i - a2i
      let e3r = a1r - ar
      let e3i = a1i - ai
      // Odd indices.
      let b0r = x.unsafe_get(i1) + x.unsafe_get(i5)
      let b0i = x.unsafe_get(i1 + 1) + x.unsafe_get(i5 + 1)
      let b1r = x.unsafe_get(i1) - x.unsafe_get(i5)
      let b1i = x.unsafe_get(i1 + 1) - x.unsafe_get(i5 + 1)
      let b2r = x.unsafe_get(i3) + x.unsafe_get(i7)
      let b2i = x.unsafe_get(i3 + 1) + x.unsafe_get(i7 + 1)
      let b3r = x.unsafe_get(i3) - x.unsafe_get(i7)
      let b3i = x.unsafe_get(i3 + 1) - x.unsafe_get(i7 + 1)
      let br = if sign < 0 { b3i } else { -b3i }
      let bi = if sign < 0 { -b3r } else { b3r }
      let t0r = b0r + b2r
      let t0i = b0i + b2i
      // Scale before combining real and imaginary parts: their sum can
      // overflow even when both components of the rotated value fit.
      let c1r = h * (b1r + br)
      let c1i = h * (b1i + bi)
      let c2r = b0r - b2r
      let c2i = b0i - b2i
      let c3r = h * (b1r - br)
      let c3i = h * (b1i - bi)
      // Finish the rotations by W8, W8² and W8³, respectively.
      let t1r = if sign < 0 { c1r + c1i } else { c1r - c1i }
      let t1i = if sign < 0 { c1i - c1r } else { c1i + c1r }
      let t2r = if sign < 0 { c2i } else { -c2i }
      let t2i = if sign < 0 { -c2r } else { c2r }
      let t3r = if sign < 0 { c3i - c3r } else { -c3r - c3i }
      let t3i = if sign < 0 { -c3r - c3i } else { c3r - c3i }
      y.unsafe_set(o0, e0r + t0r)
      y.unsafe_set(o0 + 1, e0i + t0i)
      if p == 0 {
        y.unsafe_set(o1, e1r + t1r)
        y.unsafe_set(o1 + 1, e1i + t1i)
        y.unsafe_set(o2, e2r + t2r)
        y.unsafe_set(o2 + 1, e2i + t2i)
        y.unsafe_set(o3, e3r + t3r)
        y.unsafe_set(o3 + 1, e3i + t3i)
        y.unsafe_set(o4, e0r - t0r)
        y.unsafe_set(o4 + 1, e0i - t0i)
        y.unsafe_set(o5, e1r - t1r)
        y.unsafe_set(o5 + 1, e1i - t1i)
        y.unsafe_set(o6, e2r - t2r)
        y.unsafe_set(o6 + 1, e2i - t2i)
        y.unsafe_set(o7, e3r - t3r)
        y.unsafe_set(o7 + 1, e3i - t3i)
      } else {
        put(y, o1, e1r + t1r, e1i + t1i, w1r, w1i)
        put(y, o2, e2r + t2r, e2i + t2i, w2r, w2i)
        put(y, o3, e3r + t3r, e3i + t3i, w3r, w3i)
        put(y, o4, e0r - t0r, e0i - t0i, w4r, w4i)
        put(y, o5, e1r - t1r, e1i - t1i, w5r, w5i)
        put(y, o6, e2r - t2r, e2i - t2i, w6r, w6i)
        put(y, o7, e3r - t3r, e3i - t3i, w7r, w7i)
      }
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
  let step = 2 * s * m
  for p in 0..<m {
    let j = 2 * p * s
    let w1r = roots.unsafe_get(j)
    let w1i = twiddle_im(roots, j, sign)
    let w2r = roots.unsafe_get(2 * j)
    let w2i = twiddle_im(roots, 2 * j, sign)
    let w3r = roots.unsafe_get(3 * j)
    let w3i = twiddle_im(roots, 3 * j, sign)
    let w4r = roots.unsafe_get(4 * j)
    let w4i = twiddle_im(roots, 4 * j, sign)
    for q in 0..<s {
      let i0 = j + 2 * q
      let i1 = i0 + step
      let i2 = i1 + step
      let i3 = i2 + step
      let i4 = i3 + step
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
      let o0 = 5 * j + 2 * q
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
  let step = 2 * s * m
  for p in 0..<m {
    let j = 2 * p * s
    let w1r = roots.unsafe_get(j)
    let w1i = twiddle_im(roots, j, sign)
    let w2r = roots.unsafe_get(2 * j)
    let w2i = twiddle_im(roots, 2 * j, sign)
    let w3r = roots.unsafe_get(3 * j)
    let w3i = twiddle_im(roots, 3 * j, sign)
    let w4r = roots.unsafe_get(4 * j)
    let w4i = twiddle_im(roots, 4 * j, sign)
    let w5r = roots.unsafe_get(5 * j)
    let w5i = twiddle_im(roots, 5 * j, sign)
    let w6r = roots.unsafe_get(6 * j)
    let w6i = twiddle_im(roots, 6 * j, sign)
    for q in 0..<s {
      let i0 = j + 2 * q
      let a0r = x.unsafe_get(i0)
      let a0i = x.unsafe_get(i0 + 1)
      let t1r = x.unsafe_get(i0 + step) + x.unsafe_get(i0 + 6 * step)
      let t1i = x.unsafe_get(i0 + step + 1) + x.unsafe_get(i0 + 6 * step + 1)
      let t2r = x.unsafe_get(i0 + 2 * step) + x.unsafe_get(i0 + 5 * step)
      let t2i = x.unsafe_get(i0 + 2 * step + 1) +
        x.unsafe_get(i0 + 5 * step + 1)
      let t3r = x.unsafe_get(i0 + 3 * step) + x.unsafe_get(i0 + 4 * step)
      let t3i = x.unsafe_get(i0 + 3 * step + 1) +
        x.unsafe_get(i0 + 4 * step + 1)
      let d1r = x.unsafe_get(i0 + step) - x.unsafe_get(i0 + 6 * step)
      let d1i = x.unsafe_get(i0 + step + 1) - x.unsafe_get(i0 + 6 * step + 1)
      let d2r = x.unsafe_get(i0 + 2 * step) - x.unsafe_get(i0 + 5 * step)
      let d2i = x.unsafe_get(i0 + 2 * step + 1) -
        x.unsafe_get(i0 + 5 * step + 1)
      let d3r = x.unsafe_get(i0 + 3 * step) - x.unsafe_get(i0 + 4 * step)
      let d3i = x.unsafe_get(i0 + 3 * step + 1) -
        x.unsafe_get(i0 + 4 * step + 1)
      let o0 = 7 * j + 2 * q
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
  let stop = (r + 1) / 2
  // Gather the r roots once so the inner products read a small table
  // even when n / r is large.
  let step = n / r
  let cs : FixedArray[T] = FixedArray::make(r, zero)
  let sn : FixedArray[T] = FixedArray::make(r, zero)
  for q in 0..<r {
    let j = 2 * q * step
    cs.unsafe_set(q, roots.unsafe_get(j))
    sn.unsafe_set(q, twiddle_im(roots, j, sign))
  }
  let t : FixedArray[T] = FixedArray::make(2 * stop, zero)
  let d : FixedArray[T] = FixedArray::make(2 * stop, zero)
  let st = 2 * s * m
  let os = 2 * s
  for p in 0..<m {
    let stride = 2 * p * s
    for q in 0..<s {
      let i0 = stride + 2 * q
      let a0r = x.unsafe_get(i0)
      let a0i = x.unsafe_get(i0 + 1)
      let mut sumr = a0r
      let mut sumi = a0i
      for j in 1..<stop {
        let ij = i0 + j * st
        let ik = i0 + (r - j) * st
        t.unsafe_set(2 * j, x.unsafe_get(ij) + x.unsafe_get(ik))
        t.unsafe_set(2 * j + 1, x.unsafe_get(ij + 1) + x.unsafe_get(ik + 1))
        d.unsafe_set(2 * j, x.unsafe_get(ij) - x.unsafe_get(ik))
        d.unsafe_set(2 * j + 1, x.unsafe_get(ij + 1) - x.unsafe_get(ik + 1))
        sumr = sumr + t.unsafe_get(2 * j)
        sumi = sumi + t.unsafe_get(2 * j + 1)
      }
      let o0 = r * stride + 2 * q
      y.unsafe_set(o0, sumr)
      y.unsafe_set(o0 + 1, sumi)
      for k in 1..<stop {
        let mut mr = a0r
        let mut mi = a0i
        let mut er = zero
        let mut ei = zero
        let mut idx = 0
        for j in 1..<stop {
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
        // Read the two final rotations directly. Both offsets are even
        // and below 2*n since k and r-k are below r and p < m.
        let a = k * stride
        let b = (r - k) * stride
        put(
          y,
          o0 + k * os,
          mr - ei,
          mi + er,
          roots.unsafe_get(a),
          twiddle_im(roots, a, sign),
        )
        put(
          y,
          o0 + (r - k) * os,
          mr + ei,
          mi - er,
          roots.unsafe_get(b),
          twiddle_im(roots, b, sign),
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
