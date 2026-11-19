///|
/// exp(x) without the backend's `exp`, so every backend gets the same
/// bits; within 1 ulp (measured by scripts/gen_fft_exp.py).
pub fn exp(x : Double) -> Double {
  if x != x {
    return x
  }
  if x > 709.782712893384 {
    return 1.0 / 0.0
  }
  if x < -745.1332191019412 {
    return 0.0
  }
  let k = (x * inv_ln2).round()
  let r = x - k * ln2_hi - k * ln2_lo
  let er = 1.0 + (r + r * r * horner(exp_coefficients, r))
  scale_by_power_of_two(er, k.to_int())
}

///|
/// x·2^k by exact multiplications, in two steps when 2^k alone would
/// leave the normal range.
fn scale_by_power_of_two(x : Double, k : Int32) -> Double {
  if k >= -1022 && k <= 1023 {
    x * power_of_two(k)
  } else if k > 1023 {
    x * power_of_two(1023) * power_of_two(k - 1023)
  } else {
    x * power_of_two(-1022) * power_of_two(k + 1022)
  }
}

///|
fn power_of_two(k : Int32) -> Double {
  ((k + 1023).to_int64() << 52).reinterpret_as_double()
}

///|
/// cos(πx) and sin(πx) for any finite double x. x is reduced exactly
/// modulo 2 and to an octant, then evaluated by the twiddle polynomials.
pub fn cospi_sinpi_real(x : Double) -> (Double, Double) {
  let r = x - 2.0 * (x * 0.5).floor()
  let y = 4.0 * r
  let octant = y.floor()
  let u = y - octant
  let w = if octant.to_int() % 2 == 0 { u * 0.25 } else { (1.0 - u) * 0.25 }
  let t = w * w
  let s = w * horner(sin_coefficients, t)
  let c = 1.0 + t * horner(cos_coefficients, t)
  match octant.to_int() {
    0 => (c, s)
    1 => (s, c)
    2 => (-s, c)
    3 => (-c, s)
    4 => (-c, -s)
    5 => (-s, -c)
    6 => (s, -c)
    _ => (c, -s)
  }
}
