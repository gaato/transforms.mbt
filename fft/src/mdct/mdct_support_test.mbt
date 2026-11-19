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
/// The forward transform of 2n inputs, or with `inverse` the inverse of n.
fn check_mdct(
  n : Int32,
  scale : @mdct.Scale,
  inverse : Bool,
  expected : Array[Double],
) -> Unit raise {
  let plan = @mdct.MdctPlan::new(n, scale~)
  let got = if inverse {
    let c = FixedArray::makei(n, value)
    let y = FixedArray::make(2 * n, 0.0)
    plan.inverse(c[:], y)
    y
  } else {
    let x = FixedArray::makei(2 * n, value)
    let y = FixedArray::make(n, 0.0)
    plan.forward(x[:], y)
    y
  }
  let mut err = 0.0
  let mut ref_ = 0.0
  for i, e in expected {
    err = err + (got[i] - e) * (got[i] - e)
    ref_ = ref_ + e * e
  }
  let r = (err / ref_).sqrt() / 2.220446049250313e-16 / log2_ceil(n)
  if !(r <= tolerance) {
    fail("error \{r} ε·log2 n above \{tolerance}")
  }
}

///|
fn check_window(
  got : FixedArray[Double],
  expected : Array[Double],
) -> Unit raise {
  let mut worst = 0.0
  for i, e in expected {
    worst = @cmp.maximum(worst, (got[i] - e).abs() / 2.220446049250313e-16)
  }
  if !(worst <= window_tolerance) {
    fail("error \{worst} ulp above \{window_tolerance}")
  }
}

///|
test "windowed overlap-add reconstructs the signal (TDAC)" {
  let n = 64
  let windows = [
    @mdct.sine_window(2 * n),
    @mdct.kbd_window(2 * n, beta=4.0 * 3.141592653589793),
  ]
  for w in windows {
    assert_true(@mdct.princen_bradley_error(w[:]) < 1.0e-15)
    let plan = @mdct.MdctPlan::new(n)
    let signal = FixedArray::makei(6 * n, value)
    let out = FixedArray::make(6 * n, 0.0)
    let block = FixedArray::make(2 * n, 0.0)
    let coeffs = FixedArray::make(n, 0.0)
    let back = FixedArray::make(2 * n, 0.0)
    for b in 0..<5 {
      for j in 0..<(2 * n) {
        block[j] = signal[b * n + j] * w[j]
      }
      plan.forward(block[:], coeffs)
      plan.inverse(coeffs[:], back)
      for j in 0..<(2 * n) {
        out[b * n + j] = out[b * n + j] + back[j] * w[j]
      }
    }
    // Every sample covered by two blocks comes back.
    for i in n..<(5 * n) {
      assert_true((out[i] - signal[i]).abs() < 1.0e-14, msg="sample \{i}")
    }
  }
  // A Hann window is not Princen–Bradley.
  let hann = @window.make(Hann, 2 * n, Periodic)
  assert_true(@mdct.princen_bradley_error(hann[:]) > 0.1)
}
