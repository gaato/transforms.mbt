///|
/// The error a call raised, or `None`.
fn raised(f : () -> Unit raise @wavelet.WaveletError) -> @wavelet.WaveletError? {
  try f() catch {
    e => Some(e)
  } noraise {
    _ => None
  }
}

///|
/// Every wavelet PyWavelets names.
fn all_wavelets() -> Array[@wavelet.Wavelet] raise {
  let out = [@wavelet.Wavelet::named("haar"), @wavelet.Wavelet::named("dmey")]
  for n in 1..<=38 {
    out.push(@wavelet.Wavelet::new(Daubechies(n)))
  }
  for n in 2..<=20 {
    out.push(@wavelet.Wavelet::new(Symlet(n)))
  }
  for n in 1..<=17 {
    out.push(@wavelet.Wavelet::new(Coiflet(n)))
  }
  for
    p in [
      (1, 1),
      (1, 3),
      (1, 5),
      (2, 2),
      (2, 4),
      (2, 6),
      (2, 8),
      (3, 1),
      (3, 3),
      (3, 5),
      (3, 7),
      (3, 9),
      (4, 4),
      (5, 5),
      (6, 8),
    ] {
    out.push(@wavelet.Wavelet::new(Biorthogonal(p.0, p.1)))
    out.push(@wavelet.Wavelet::new(ReverseBiorthogonal(p.0, p.1)))
  }
  out
}

///|
fn max_abs_diff(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  if a.length() != b.length() {
    return 1.0 / 0.0
  }
  let mut worst = 0.0
  for i in 0..<a.length() {
    worst = @cmp.maximum(worst, (a[i] - b[i]).abs())
  }
  worst
}

///|
test "orthogonal filters are orthonormal to their even shifts and sum to √2" {
  for w in all_wavelets() {
    if !w.orthogonal || w.family == DiscreteMeyer {
      continue
    }
    let h = w.rec_lo
    let f = h.length()
    for m in 0..<(f / 2) {
      let mut s = 0.0
      for k in 0..<(f - 2 * m) {
        s = s + h[k] * h[k + 2 * m]
      }
      let want = if m == 0 { 1.0 } else { 0.0 }
      assert_true((s - want).abs() <= 4.0e-15, msg="\{w.name} shift \{m}: \{s}")
    }
    let mut total = 0.0
    for v in h {
      total = total + v
    }
    assert_true((total - 1.4142135623730951).abs() <= 8.0e-15, msg=w.name)
  }
}

///|
test "dmey is PyWavelets' FIR approximation, orthonormal only to 2e-3" {
  let h = @wavelet.Wavelet::named("dmey").rec_lo
  let mut s = 0.0
  for v in h {
    s = s + v * v
  }
  assert_true((s - 1.0022448292411645).abs() <= 1.0e-15, msg="\{s}")
  let x = FixedArray::makei(1024, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
  let w = @wavelet.Wavelet::named("dmey")
  let y = @wavelet.waverec(@wavelet.wavedec(x[:], w, level=2), w)
  // PyWavelets 1.8.0 misses by 4.742e-3 here as well.
  assert_true(max_abs_diff(y[:], x[:]) <= 5.0e-3)
}

///|
test "names and families agree, in any case" {
  for w in all_wavelets() {
    let again = @wavelet.Wavelet::named(w.name.to_upper())
    assert_eq(again.family, w.family)
    assert_eq(again.rec_lo, w.rec_lo)
  }
  inspect(@wavelet.Wavelet::named("db4").name, content="db4")
  inspect(@wavelet.Wavelet::named("Bior2.2").name, content="bior2.2")
  for
    bad in [
      "db0", "db39", "db04", "sym1", "coif18", "bior2.3", "rbio7.7", "db", "haar1",
      "meyer", "",
    ] {
    let e = raised(() => ignore(@wavelet.Wavelet::named(bad)))
    assert_true(e is Some(UnknownWavelet(_)), msg=bad)
  }
}

///|
test "wavedec then waverec gives the signal back in every mode" {
  let wavelets = all_wavelets()
  // 300 takes every filter (102 taps at most) down a level or more.
  for n in [1, 2, 5, 16, 37, 300] {
    let x = FixedArray::makei(n, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })
    for w in wavelets {
      if w.family == DiscreteMeyer {
        continue
      }
      for mode in modes {
        if n == 1 && (mode == Reflect || mode == Antireflect) {
          continue
        }
        let d = @wavelet.wavedec(x[:], w, mode~)
        let y = @wavelet.waverec(d, w, mode~)
        let e = max_abs_diff(y[:], x[:])
        assert_true(
          e <= 1.0e-12,
          msg="\{w.name} \{@debug.to_string(mode)} n=\{n}: \{e}",
        )
      }
    }
  }
}

///|
test "periodized orthogonal transforms keep the energy" {
  let x = FixedArray::makei(1024, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
  let energy = (v : FixedArray[Double]) => {
    let mut s = 0.0
    for e in v {
      s = s + e * e
    }
    s
  }
  for w in all_wavelets() {
    if !w.orthogonal || w.family == DiscreteMeyer {
      continue
    }
    let d = @wavelet.wavedec(x[:], w, mode=Periodization, level=3)
    let mut total = energy(d.approx)
    for band in d.details {
      total = total + energy(band)
    }
    assert_true((total - energy(x)).abs() <= 1.0e-12 * energy(x), msg=w.name)
  }
}

///|
test "lengths follow PyWavelets" {
  inspect(@wavelet.dwt_coeff_len(10, 4, Symmetric), content="6")
  inspect(@wavelet.dwt_coeff_len(10, 4, Periodization), content="5")
  inspect(@wavelet.dwt_coeff_len(11, 4, Periodization), content="6")
  inspect(@wavelet.dwt_coeff_len(0, 4, Symmetric), content="0")
  inspect(@wavelet.dwt_max_level(1000, 8), content="7")
  inspect(@wavelet.dwt_max_level(5, 8), content="0")
  inspect(@wavelet.dwt_max_level(5, 1), content="0")
  let w = @wavelet.Wavelet::named("db2")
  let d = @wavelet.wavedec(FixedArray::make(37, 1.0)[:], w)
  debug_inspect(
    (d.approx.length(), d.details.map(b => b.length())),
    content="(7, [7, 11, 20])",
  )
}

///|
test "swt then iswt gives the signal back, with and without norm" {
  let x = FixedArray::makei(32, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
  for name in ["haar", "db4", "sym5", "coif2", "bior2.2", "rbio3.3"] {
    let w = @wavelet.Wavelet::named(name)
    for norm in [false, true] {
      let levels = @wavelet.swt(x[:], w, level=3, norm~)
      let y = @wavelet.iswt(levels[:], w, norm~)
      assert_true(max_abs_diff(y[:], x[:]) <= 1.0e-12, msg="\{name} \{norm}")
    }
  }
}

///|
test "the components of an mra add up to the signal" {
  let x = FixedArray::makei(48, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
  let w = @wavelet.Wavelet::named("sym4")
  let swt_parts = @wavelet.mra(x[:], w)
  inspect(swt_parts.length(), content="5")
  assert_true(max_abs_diff(@wavelet.imra(swt_parts[:])[:], x[:]) <= 1.0e-12)
  for mode in modes {
    let parts = @wavelet.mra(x[:], w, transform=Dwt, mode~)
    for p in parts {
      assert_eq(p.length(), 48)
    }
    assert_true(
      max_abs_diff(@wavelet.imra(parts[:])[:], x[:]) <= 1.0e-12,
      msg=@debug.to_string(mode),
    )
  }
}

///|
test "dwtn then idwtn and wavedecn then waverecn give the grid back" {
  // Long enough on every axis for one level of bior2.4's 10 taps.
  let shape = [18, 19, 20]
  let x = FixedArray::makei(18 * 19 * 20, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
  let grid = @wavelet.Grid::new(shape[:], x[:])
  for name in ["haar", "db3", "bior2.4"] {
    let w = @wavelet.Wavelet::named(name)
    for mode in [@wavelet.Mode::Symmetric, Periodization, Smooth] {
      let bands = @wavelet.dwtn(grid, w, mode~)
      inspect(bands.length(), content="8")
      let back = @wavelet.idwtn(bands[:], w, mode~)
      let trimmed = @wavelet.waverecn(
        { approx: back, details: [], signal_shape: grid.shape, },
        w,
        mode~,
      )
      assert_true(max_abs_diff(trimmed.data[:], x[:]) <= 1.0e-12, msg=name)
      let some = @wavelet.dwtn(grid, w, mode~, axes=[2, 0][:])
      inspect(some.length(), content="4")
      let back2 = @wavelet.idwtn(some[:], w, mode~, axes=[2, 0][:])
      let cut = @wavelet.waverecn(
        { approx: back2, details: [], signal_shape: grid.shape, },
        w,
        mode~,
      )
      assert_true(max_abs_diff(cut.data[:], x[:]) <= 1.0e-12, msg=name)
      let d = @wavelet.wavedecn(grid, w, mode~, level=1)
      let y = @wavelet.waverecn(d, w, mode~)
      assert_eq(y.shape, grid.shape)
      assert_true(max_abs_diff(y.data[:], x[:]) <= 1.0e-12, msg=name)
    }
  }
}

///|
test "a missing subband stands for zeros" {
  let grid = @wavelet.Grid::new(
    [6, 6][:],
    FixedArray::makei(36, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })[:],
  )
  let w = @wavelet.Wavelet::named("db2")
  let bands = @wavelet.dwtn(grid, w)
  let zeroed = bands.map(b => {
    if b.key[0] == Approx && b.key[1] == Approx {
      b
    } else {
      {
        key: b.key,
        coefficients: @wavelet.Grid::new(
          b.coefficients.shape[:],
          FixedArray::make(b.coefficients.data.length(), 0.0)[:],
        ),
      }
    }
  })
  let full = @wavelet.idwtn(zeroed[:], w)
  let only = @wavelet.idwtn([bands[0]][:], w)
  assert_eq(full, only)
}

///|
/// Bitwise equality, so -0 and 0 differ (`Debug` prints both as 0).
fn same_bits(got : FixedArray[Double], want : Array[Double]) -> Bool {
  got.length() == want.length() &&
  want
  .iter()
  .zip(got.iter())
  .all(p => p.0.reinterpret_as_int64() == p.1.reinterpret_as_int64())
}

///|
test "thresholds follow PyWavelets, signed zeros included" {
  let x = [-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0]
  let third = 2.6666666666666665
  assert_true(
    same_bits(@wavelet.threshold(x[:], 1.0, Soft), [
      -2.0, -0.0, -0.0, 0.0, 0.0, 0.0, 2.0,
    ]),
  )
  assert_true(
    same_bits(@wavelet.threshold(x[:], 1.0, Hard), [
      -3.0, -1.0, 0.0, 0.0, 0.0, 1.0, 3.0,
    ]),
  )
  assert_true(
    same_bits(@wavelet.threshold(x[:], 1.0, Garrote, substitute=9.0), [
      -third,
      -0.0,
      9.0,
      9.0,
      9.0,
      0.0,
      third,
    ]),
  )
  assert_true(
    same_bits(@wavelet.threshold(x[:], 0.0, Greater), [
      0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 3.0,
    ]),
  )
  assert_true(
    same_bits(@wavelet.threshold(x[:], 0.0, Less), [
      -3.0, -1.0, -0.5, 0.0, 0.0, 0.0, 0.0,
    ]),
  )
}

///|
test "filters given by the caller" {
  let db3 = @wavelet.Wavelet::named("db3")
  let custom = @wavelet.Wavelet::from_filters(
    dec_lo=db3.dec_lo[:],
    dec_hi=db3.dec_hi[:],
    rec_lo=db3.rec_lo[:],
    rec_hi=db3.rec_hi[:],
  )
  assert_true(custom.orthogonal)
  assert_eq(custom.family, Custom)
  let bior = @wavelet.Wavelet::named("bior2.2")
  let b = @wavelet.Wavelet::from_filters(
    dec_lo=bior.dec_lo[:],
    dec_hi=bior.dec_hi[:],
    rec_lo=bior.rec_lo[:],
    rec_hi=bior.rec_hi[:],
  )
  assert_false(b.orthogonal)
  assert_eq(b.symmetry, Symmetric)
  let broken = raised(() => {
    ignore(
      @wavelet.Wavelet::from_filters(
        dec_lo=db3.dec_lo[:],
        dec_hi=db3.dec_hi[:],
        rec_lo=db3.dec_lo[:],
        rec_hi=db3.rec_hi[:],
      ),
    )
  })
  assert_true(broken is Some(InvalidParameter(name="rec_lo", ..)))
  let o = @wavelet.Wavelet::orthogonal(db3.rec_lo.map(v => v * 3.0)[:])
  assert_true(max_abs_diff(o.rec_lo[:], db3.rec_lo[:]) <= 1.0e-15)
  assert_true(max_abs_diff(o.dec_hi[:], db3.dec_hi[:]) <= 1.0e-15)
  let not_orthogonal = raised(() => {
    ignore(@wavelet.Wavelet::orthogonal([1.0, 2.0][:]))
  })
  assert_true(not_orthogonal is Some(InvalidParameter(name="rec_lo", ..)))
}

///|
test "misuse raises the constructor that says what was wrong" {
  let w = @wavelet.Wavelet::named("db2")
  let x = [1.0, 2.0, 3.0]
  assert_true(
    raised(() => ignore(@wavelet.dwt([][:], w))) is Some(InvalidLength(0)),
  )
  assert_true(
    raised(() => ignore(@wavelet.dwt([1.0][:], w, mode=Reflect)))
    is Some(InvalidLength(1)),
  )
  assert_true(
    raised(() => {
      ignore(@wavelet.idwt([1.0][:] |> Some, [1.0, 2.0][:] |> Some, w))
    })
    is Some(ShapeMismatch(expected=1, got=2)),
  )
  assert_true(
    raised(() => ignore(@wavelet.idwt([1.0][:] |> Some, None, w)))
    is Some(InvalidLength(1)),
  )
  assert_true(
    raised(() => ignore(@wavelet.idwt(None, None, w)))
    is Some(InvalidParameter(name="approx", ..)),
  )
  assert_true(
    raised(() => ignore(@wavelet.wavedec(x[:], w, level=1)))
    is Some(InvalidLevel(level=1, max=0)),
  )
  assert_true(
    raised(() => ignore(@wavelet.swt(x[:], w))) is Some(InvalidLength(3)),
  )
  assert_true(
    raised(() => ignore(@wavelet.swt([1.0, 2, 3, 4][:], w, level=3)))
    is Some(InvalidLevel(level=3, max=2)),
  )
  assert_true(
    raised(() => ignore(@wavelet.swt([1.0, 2, 3, 4][:], w, start_level=2)))
    is Some(InvalidParameter(name="start_level", ..)),
  )
  assert_true(
    raised(() => ignore(@wavelet.mra([1.0, 2, 3, 4][:], w, mode=Symmetric)))
    is Some(InvalidParameter(name="mode", ..)),
  )
  assert_true(
    raised(() => ignore(@wavelet.upcoef(Approx, x[:], w, level=0)))
    is Some(InvalidParameter(name="level", ..)),
  )
  assert_true(
    raised(() => ignore(@wavelet.upcoef(Approx, x[:], w, take=0)))
    is Some(InvalidParameter(name="take", ..)),
  )
  let grid = @wavelet.Grid::new([2, 2][:], [1.0, 2, 3, 4][:])
  assert_true(
    raised(() => ignore(@wavelet.dwtn(grid, w, axes=[2][:])))
    is Some(InvalidAxis(axis=2, dims=2)),
  )
  assert_true(
    raised(() => ignore(@wavelet.dwtn(grid, w, axes=[1, 1][:])))
    is Some(InvalidParameter(name="axes", ..)),
  )
  assert_true(
    raised(() => ignore(@wavelet.Wavelet::new(Custom)))
    is Some(InvalidParameter(name="family", ..)),
  )
  assert_true(
    raised(() => ignore(w.wavefun(level=0)))
    is Some(InvalidParameter(name="level", ..)),
  )
  assert_true(
    raised(() => {
      ignore(
        @wavelet.imra(([[1.0], [1.0, 2.0]] : Array[FixedArray[Double]])[:]),
      )
    })
    is Some(ShapeMismatch(expected=1, got=2)),
  )
}

///|
/// FNV-1a over the bit patterns of the outputs. The same content on every
/// backend means the same bits on every backend.
fn bits_hash(acc : UInt64, x : FixedArray[Double]) -> UInt64 {
  let mut h = acc
  for v in x {
    h = (h ^ v.reinterpret_as_uint64()) * 1099511628211UL
  }
  h
}

///|
test "every backend computes the same bits" {
  let mut h = 14695981039346656037UL
  let x = FixedArray::makei(67, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
  for name in ["db7", "sym9", "coif4", "bior3.7", "dmey"] {
    let w = @wavelet.Wavelet::named(name)
    for mode in modes {
      let (a, d) = @wavelet.dwt(x[:], w, mode~)
      h = bits_hash(h, a)
      h = bits_hash(h, d)
      h = bits_hash(h, @wavelet.idwt(Some(a[:]), Some(d[:]), w, mode~))
    }
    for l in @wavelet.swt(x[0:64], w, level=3, norm=true) {
      h = bits_hash(h, l.approx)
      h = bits_hash(h, l.detail)
    }
    let (phi, psi, _) = w.wavefun(level=4)
    h = bits_hash(h, phi)
    h = bits_hash(h, psi)
  }
  inspect(h, content="2589753033859929961")
}
