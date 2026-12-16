///|
test "twiddles are exact on the axes and symmetric" {
  // Zeros may carry either sign; == treats them as equal.
  assert_true(@kernel.cospi_sinpi(0, 1) == (1.0, 0.0))
  assert_true(@kernel.cospi_sinpi(1, 2) == (0.0, 1.0))
  assert_true(@kernel.cospi_sinpi(1, 1) == (-1.0, 0.0))
  assert_true(@kernel.cospi_sinpi(3, 2) == (0.0, -1.0))
  assert_true(@kernel.cospi_sinpi(1_000_000_001, 1) == (-1.0, 0.0))
  // Arguments equal as rationals give the same bits.
  assert_true(@kernel.cospi_sinpi(2, 6) == @kernel.cospi_sinpi(1, 3))
  assert_true(@kernel.cospi_sinpi(-1, 3) == @kernel.cospi_sinpi(5, 3))
  // cos(π/3) = 1/2 to within an ulp.
  let (c, s) = @kernel.cospi_sinpi(1, 3)
  assert_true((c - 0.5).abs() <= 1.2e-16)
  assert_true((s - 0.8660254037844386).abs() <= 2.3e-16)
}

///|
test "factorization picks fast radices and defers large primes" {
  debug_inspect(@kernel.factorize(8), content="Some([Radix8])")
  debug_inspect(@kernel.factorize(32), content="Some([Radix8, Radix4])")
  debug_inspect(@kernel.factorize(64), content="Some([Radix8, Radix8])")
  debug_inspect(
    @kernel.factorize(128),
    content="Some([Radix8, Radix4, Radix4])",
  )
  debug_inspect(@kernel.factorize(48), content="Some([Radix4, Radix4, Radix3])")
  debug_inspect(@kernel.factorize(2 * 97), content="Some([Radix2, Odd(97)])")
  debug_inspect(@kernel.factorize(101), content="None")
  inspect(@kernel.next_smooth(201), content="210")
}

///|
test "exp is accurate and exact where it must be" {
  assert_true(@kernel.exp(0.0) == 1.0)
  // Within 1 ulp of the correctly rounded values.
  assert_true((@kernel.exp(1.0) / 2.718281828459045 - 1.0).abs() <= 2.3e-16)
  assert_true((@kernel.exp(-1.0) / 0.36787944117144233 - 1.0).abs() <= 2.3e-16)
  assert_true(@kernel.exp(-745.0) > 0.0)
  assert_true(@kernel.exp(-746.0) == 0.0)
  assert_true(@kernel.exp(710.0) == 1.0 / 0.0)
  let e = @kernel.exp(-700.0)
  assert_true((e / 9.85967654375977e-305 - 1.0).abs() < 4.0e-16)
}

///|
test "cospi_sinpi_real agrees with the rational form" {
  for p in -20..<=20 {
    let (c1, s1) = @kernel.cospi_sinpi_real(p.to_double() / 8.0)
    let (c2, s2) = @kernel.cospi_sinpi(p.to_int64(), 8)
    assert_true(c1 == c2 && s1 == s2, msg="p=\{p}")
  }
}
