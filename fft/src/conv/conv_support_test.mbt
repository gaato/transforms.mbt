///|
fn value(i : Int32) -> Double {
  ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
}

///|
fn norm(x : FixedArray[Double]) -> Double {
  let mut s = 0.0
  for v in x {
    s = s + v * v
  }
  s.sqrt()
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
/// Largest error in units of ε·log2(L)·‖a‖‖b‖, the bound an FFT
/// convolution meets.
fn fft_error(
  got : FixedArray[Double],
  expected : ArrayView[Double],
  a : FixedArray[Double],
  b : FixedArray[Double],
  full : Int32,
) -> Double {
  let mut worst = 0.0
  for i, e in expected {
    worst = @cmp.maximum(worst, (got[i] - e).abs())
  }
  worst / (norm(a) * norm(b) * 2.220446049250313e-16 * log2_ceil(full))
}

///|
fn check_modes(
  run : (@conv.Mode, @conv.Method) -> FixedArray[Double] raise,
  width : Int32,
  a : FixedArray[Double],
  b : FixedArray[Double],
  modes : Array[(Int32, Int32)],
  full : Array[Double],
) -> Unit raise {
  let full_len = full.length() / width
  for i, mode in [@conv.Full, Same, Valid] {
    let (start, len) = modes[i]
    let expected = full[width * start:width * (start + len)]
    // Direct: exact, bit for bit, since every sum here is exact.
    let direct = run(mode, Direct)
    assert_eq(direct.length(), expected.length())
    for j, e in expected {
      assert_true(direct[j] == e, msg="direct, mode \{i}, at \{j}")
    }
    let fft = run(mode, Fft)
    assert_eq(fft.length(), expected.length())
    let r = fft_error(fft, expected, a, b, full_len)
    if !(r <= tolerance) {
      fail("fft mode \{i}: error \{r} above \{tolerance}")
    }
  }
}

///|
fn check_real(
  correlate : Bool,
  n1 : Int32,
  n2 : Int32,
  modes : Array[(Int32, Int32)],
  full : Array[Double],
) -> Unit raise {
  let a = FixedArray::makei(n1, value)
  let b = FixedArray::makei(n2, i => value(i + 500))
  check_modes(
    (mode, method) => {
      if correlate {
        @conv.correlate(a[:], b[:], mode~, method~)
      } else {
        @conv.convolve(a[:], b[:], mode~, method~)
      }
    },
    1,
    a,
    b,
    modes,
    full,
  )
}

///|
fn check_complex(
  correlate : Bool,
  n1 : Int32,
  n2 : Int32,
  modes : Array[(Int32, Int32)],
  full : Array[Double],
) -> Unit raise {
  let a = FixedArray::makei(2 * n1, value)
  let b = FixedArray::makei(2 * n2, i => value(i + 500))
  check_modes(
    (mode, method) => {
      if correlate {
        @conv.correlate_complex(a[:], b[:], mode~, method~)
      } else {
        @conv.convolve_complex(a[:], b[:], mode~, method~)
      }
    },
    2,
    a,
    b,
    modes,
    full,
  )
}

///|
fn check_n(
  s1 : Array[Int32],
  s2 : Array[Int32],
  mode : @conv.Mode,
  shape : Array[Int32],
  expected : Array[Double],
) -> Unit raise {
  let a = FixedArray::makei(s1[0] * s1[1], value)
  let b = FixedArray::makei(s2[0] * s2[1], i => value(i + 500))
  let grid = @conv.convolve_n(a[:], s1[:], b[:], s2[:], mode~)
  let got = grid.data
  assert_eq(Array::makei(grid.shape.length(), i => grid.shape[i]), shape)

  let r = fft_error(got, expected[:], a, b, (s1[0] + s2[0]) * (s1[1] + s2[1]))
  if !(r <= tolerance) {
    fail("convolve_n: error \{r} above \{tolerance}")
  }
}
