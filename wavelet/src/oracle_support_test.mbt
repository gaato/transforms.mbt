///|
/// The modes in the order of the generator's MODES.
let modes : Array[@wavelet.Mode] = [
  Zero,
  Edge,
  Symmetric,
  Reflect,
  Periodic,
  Smooth,
  Antisymmetric,
  Antireflect,
  Periodization,
]

///|
let eps : Double = 2.220446049250313e-16

///|
fn value(i : Int32) -> Double {
  ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
}

///|
fn signal(n : Int32, offset : Int32) -> FixedArray[Double] {
  FixedArray::makei(n, i => value(i + offset))
}

///|
/// The largest error in units of eps · scale; fails on a length mismatch.
fn error(
  got : ArrayView[Double],
  want : ArrayView[Double],
  scale : Double,
) -> Double {
  if got.length() != want.length() {
    return 1.0 / 0.0
  }
  let mut worst = 0.0
  for i in 0..<got.length() {
    let e = (got[i] - want[i]).abs()
    if e > worst {
      worst = e
    }
  }
  if scale == 0.0 {
    worst
  } else {
    worst / (eps * scale)
  }
}

///|
test "dwt matches the mpmath oracle in every mode" {
  let mut worst = 0.0
  for case in dwt_oracle {
    let (name, m, n, scale, want_a, want_d) = case
    let w = @wavelet.Wavelet::named(name)
    let (a, d) = @wavelet.dwt(signal(n, n)[:], w, mode=modes[m])
    let e = @cmp.maximum(
      error(a[:], want_a[:], scale),
      error(d[:], want_d[:], scale),
    )
    if e > worst {
      worst = e
    }
    assert_true(
      e <= tol_dwt,
      msg="\{name} \{@debug.to_string(modes[m])} n=\{n}: \{e}",
    )
  }
  println("dwt worst: \{worst}")
}

///|
test "idwt matches the mpmath oracle" {
  let mut worst = 0.0
  for case in idwt_oracle {
    let (name, m, n, scale, want) = case
    let w = @wavelet.Wavelet::named(name)
    let a = signal(n, 3 * n)
    let d = signal(n, 5 * n + 1)
    let got = @wavelet.idwt(Some(a[:]), Some(d[:]), w, mode=modes[m])
    let e = error(got[:], want[:], scale)
    if e > worst {
      worst = e
    }
    assert_true(
      e <= tol_idwt,
      msg="\{name} \{@debug.to_string(modes[m])} n=\{n}: \{e}",
    )
  }
  println("idwt worst: \{worst}")
}

///|
test "swt matches the mpmath oracle" {
  let mut worst = 0.0
  for case in swt_oracle {
    let (name, norm, start, scale, want) = case
    let w = @wavelet.Wavelet::named(name)
    let levels = @wavelet.swt(
      signal(16, 7)[:],
      w,
      level=2,
      start_level=start,
      norm~,
    )
    let got = []
    for l in levels {
      for v in l.approx {
        got.push(v)
      }
      for v in l.detail {
        got.push(v)
      }
    }
    let e = error(got[:], want[:], scale)
    if e > worst {
      worst = e
    }
    assert_true(e <= tol_swt, msg="\{name} norm=\{norm} start=\{start}: \{e}")
  }
  println("swt worst: \{worst}")
}

///|
test "upcoef matches the mpmath oracle" {
  let mut worst = 0.0
  for case in upcoef_oracle {
    let (name, approx, level, scale, want) = case
    let w = @wavelet.Wavelet::named(name)
    let part : @wavelet.Part = if approx { Approx } else { Detail }
    let got = @wavelet.upcoef(part, signal(5, 11)[:], w, level~)
    let e = error(got[:], want[:], scale)
    if e > worst {
      worst = e
    }
    assert_true(
      e <= tol_upcoef,
      msg="\{name} \{@debug.to_string(part)} level=\{level}: \{e}",
    )
  }
  println("upcoef worst: \{worst}")
}

///|
test "dwtn matches the mpmath oracle" {
  let mut worst = 0.0
  for case in dwtn_oracle {
    let (name, m, scale, want) = case
    let w = @wavelet.Wavelet::named(name)
    let grid = @wavelet.Grid::new([5, 6][:], signal(30, 13)[:])
    let bands = @wavelet.dwtn(grid, w, mode=modes[m])
    let got = []
    for b in bands {
      for v in b.coefficients.data {
        got.push(v)
      }
    }
    let e = error(got[:], want[:], scale)
    if e > worst {
      worst = e
    }
    assert_true(e <= tol_nd, msg="\{name} \{@debug.to_string(modes[m])}: \{e}")
  }
  println("dwtn worst: \{worst}")
}

///|
test "wavefun matches PyWavelets" {
  for case in wavefun_reference {
    let (name, level, reconstruction, phi, psi, x) = case
    let w = @wavelet.Wavelet::named(name)
    let (p, s, g) = w.wavefun(level~, reconstruction~)
    let mut size = 0.0
    for v in phi {
      size = @cmp.maximum(size, v.abs())
    }
    for v in psi {
      size = @cmp.maximum(size, v.abs())
    }
    // PyWavelets' own filters differ from the module's in the last bits.
    assert_true(error(p[:], phi[:], 0.0) <= 1.0e-12 * size, msg=name)
    assert_true(error(s[:], psi[:], 0.0) <= 1.0e-12 * size, msg=name)
    assert_true(error(g[:], x[:], 0.0) == 0.0, msg=name)
  }
}
