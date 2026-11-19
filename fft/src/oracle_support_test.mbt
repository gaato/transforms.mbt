///|
/// The exact dyadic inputs of scripts/gen_fft_tests.py.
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
/// RMS error over `ks`, relative to ‖x‖, in units of ε·log2 n.
fn error_ratio(
  got : FixedArray[Double],
  ks : Array[Int32],
  expected : Array[Double],
  norm2 : Double,
  n : Int32,
) -> Double {
  let mut err2 = 0.0
  for i, k in ks {
    let dr = got[2 * k] - expected[2 * i]
    let di = got[2 * k + 1] - expected[2 * i + 1]
    err2 = err2 + dr * dr + di * di
  }
  (err2 / ks.length().to_double()).sqrt() /
  norm2.sqrt() /
  2.220446049250313e-16 /
  log2_ceil(n)
}

///|
fn check(
  kind : String,
  n : Int32,
  got : FixedArray[Double],
  ks : Array[Int32],
  expected : Array[Double],
  norm2 : Double,
) -> Unit raise {
  let r = error_ratio(got, ks, expected, norm2, n)
  if !(r <= tolerance) {
    fail("\{kind} n=\{n}: error \{r} ε·log2 n above \{tolerance}")
  }
}

///|
fn complex_input(n : Int32) -> FixedArray[Double] {
  FixedArray::makei(2 * n, value)
}

///|
fn norm2(x : FixedArray[Double]) -> Double {
  let mut s = 0.0
  for v in x {
    s = s + v * v
  }
  s
}

///|
fn check_fft(
  n : Int32,
  ks : Array[Int32],
  expected : Array[Double],
) -> Unit raise {
  let x = complex_input(n)
  check("fft", n, @fft.fft(x[:]), ks, expected, norm2(x))
}

///|
fn check_ifft(
  n : Int32,
  ks : Array[Int32],
  expected : Array[Double],
) -> Unit raise {
  let x = complex_input(n)
  check("ifft", n, @fft.ifft(x[:], norm=Forward), ks, expected, norm2(x))
}

///|
fn check_rfft(
  n : Int32,
  ks : Array[Int32],
  expected : Array[Double],
) -> Unit raise {
  let x = FixedArray::makei(n, value)
  check("rfft", n, @fft.rfft(x[:]), ks, expected, norm2(x))
}
