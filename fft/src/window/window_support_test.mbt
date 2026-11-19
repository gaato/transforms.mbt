///|
/// Largest absolute error, in ulp of 1.
fn check_window(
  window : @window.Window,
  len : Int32,
  symmetry : @window.Symmetry,
  tolerance : Double,
  expected : Array[Double],
) -> Unit raise {
  let got = @window.make(window, len, symmetry)
  let mut worst = 0.0
  for i, e in expected {
    let d = (got[i] - e).abs() / 2.220446049250313e-16
    if d > worst {
      worst = d
    }
  }
  if !(worst <= tolerance) {
    fail("length \{len}: error \{worst} ulp above \{tolerance}")
  }
}

///|
test "overlap sums and COLA follow SciPy" {
  let hann = @window.make(Hann, 8, Periodic)
  assert_true(@window.cola_error(hann[:], 4) < 1.0e-15)
  // Sums 1.354, 1.293, 1.354 around a mean of 4/3: 3% off.
  let e = @window.cola_error(hann[:], 3)
  assert_true(e > 0.03 && e < 0.031)
  let sq = @window.overlap_sum(hann[:], 4, squared=true)
  // Squared Hann at 50% overlap is not constant: 0² + 1², …, 0.5² + 0.5².
  inspect(sq.length(), content="4")
  assert_true(sq[0] == 1.0 && sq[2] == 0.5)
  assert_true((sq[1] - 0.75).abs() < 1.0e-15 && (sq[3] - 0.75).abs() < 1.0e-15)
}

///|
test "bad parameters raise at every length" {
  let raised = (w : @window.Window, len : Int32) => {
    try {
      ignore(@window.make(w, len, Symmetric))
      None
    } catch {
      e => Some(e)
    }
  }
  debug_inspect(
    raised(Tukey(alpha=0.0 / 0.0), 8),
    content="Some(InvalidParameter(name=\"window\", reason=\"Tukey alpha is NaN\"))",
  )
  debug_inspect(
    raised(Kaiser(beta=1.0e9), 1),
    content=(
      #|Some(
      #|  InvalidParameter(
      #|    name="window",
      #|    reason="Kaiser beta 1000000000 not within ±700",
      #|  ),
      #|)
    ),
  )
  debug_inspect(
    raised(Gaussian(std=-1.0), 1),
    content="Some(InvalidParameter(name=\"window\", reason=\"Gaussian std -1 not positive\"))",
  )
}
