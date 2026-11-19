///|
fn value(i : Int32) -> Double {
  ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
}

///|
fn log2_ceil(n : Int32) -> Double {
  let mut l = 0
  while 1 << l < n {
    l = l + 1
  }
  if l < 1 {
    1.0
  } else {
    l.to_double()
  }
}

///|
/// RMS error over `ks` relative to the expected values' RMS, in units of
/// ε·log2 n.
fn check_r2r(
  transform : @r2r.Transform,
  n : Int32,
  inverse : Bool,
  norm : @fft.Norm,
  orthogonalize : Bool?,
  ks : Array[Int32],
  expected : Array[Double],
) -> Unit raise {
  let plan = @r2r.R2rPlan::new(transform, n, inverse~)
  let x = FixedArray::makei(n, value)
  let y = FixedArray::make(n, 0.0)
  plan.execute(x[:], y, norm~, orthogonalize?)
  let mut err = 0.0
  let mut ref_ = 0.0
  for i, k in ks {
    let d = y[k] - expected[i]
    err = err + d * d
    ref_ = ref_ + expected[i] * expected[i]
  }
  let r = (err / ref_).sqrt() / 2.220446049250313e-16 / log2_ceil(n)
  if !(r <= tolerance) {
    fail("error \{r} ε·log2 n above \{tolerance}")
  }
}

///|
test "the convenience functions and transform_n follow the plans" {
  let x = FixedArray::makei(12, value)
  let y = @r2r.dct(x[:], norm=Ortho)
  let back = @r2r.idct(y[:], norm=Ortho)
  for i in 0..<12 {
    assert_true((back[i] - x[i]).abs() < 1.0e-15)
  }
  let z = @r2r.dst(x[:], kind=IV)
  let zb = @r2r.idst(z[:], kind=IV)
  for i in 0..<12 {
    assert_true((zb[i] - x[i]).abs() < 1.0e-15)
  }
  // dctn over a 3 × 4 grid equals DCT-II along rows then columns.
  let grid = @r2r.transform_n(x[:], [3, 4][:], Dct(II))
  let rows = FixedArray::make(12, 0.0)
  for r in 0..<3 {
    let line = @r2r.dct(x[r * 4:(r + 1) * 4])
    for c in 0..<4 {
      rows[r * 4 + c] = line[c]
    }
  }
  for c in 0..<4 {
    let col = FixedArray::makei(3, r => rows[r * 4 + c])
    let line = @r2r.dct(col[:])
    for r in 0..<3 {
      assert_true((grid[r * 4 + c] - line[r]).abs() < 1.0e-13)
    }
  }
  let back = @r2r.transform_n(grid[:], [3, 4][:], Dct(II), inverse=true)
  for i in 0..<12 {
    assert_true((back[i] - x[i]).abs() < 1.0e-14)
  }
}

///|
test "every backend computes the same bits" {
  let mut h = 14695981039346656037UL
  for
    t in [
      @r2r.Dct(I),
      Dct(II),
      Dct(III),
      Dct(IV),
      Dst(I),
      Dst(II),
      Dst(III),
      Dst(IV),
    ] {
    for n in [2, 3, 8, 9, 101, 210] {
      let x = FixedArray::makei(n, value)
      let y = FixedArray::make(n, 0.0)
      @r2r.R2rPlan::new(t, n).execute(x[:], y, norm=Ortho)
      for v in y {
        h = (h ^ v.reinterpret_as_uint64()) * 1099511628211UL
      }
    }
  }
  inspect(h, content="1787451305291365468")
}
