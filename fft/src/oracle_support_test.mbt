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
/// RMS error over `ks`, relative to ‖x‖, in units of ε·max(1, ⌈log₂ n⌉).
fn error_ratio(
  got : FixedArray[Double],
  ks : Array[Int32],
  expected : Array[Double],
  norm2 : Double,
  n : Int32,
  width : Int32,
) -> Double {
  let mut err2 = 0.0
  for i, k in ks {
    for j in 0..<width {
      let d = got[width * k + j] - expected[width * i + j]
      err2 = err2 + d * d
    }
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
  let width = if kind == "irfft" { 1 } else { 2 }
  let r = error_ratio(got, ks, expected, norm2, n, width)
  if !(r <= tolerance) {
    fail(
      "\{kind} n=\{n}: error \{r} ε·max(1, ⌈log₂ n⌉) above \{tolerance}",
    )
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

///|
/// Use an independent half spectrum. DC and an even length's Nyquist bin
/// contribute only their real parts; the other bins have conjugate partners.
fn check_irfft(
  n : Int32,
  ks : Array[Int32],
  expected : Array[Double],
) -> Unit raise {
  let x = complex_input(n / 2 + 1)
  let mut energy = x[0] * x[0]
  for k in 1..<(n / 2 + 1) {
    let re = x[2 * k]
    let im = x[2 * k + 1]
    energy += if 2 * k == n { re * re } else { 2.0 * (re * re + im * im) }
  }
  check("irfft", n, @fft.irfft(x[:], n~, norm=Forward), ks, expected, energy)
}
