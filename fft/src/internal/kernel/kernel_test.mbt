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
  debug_inspect(@kernel.factorize(48), content="Some([Radix4, Radix4, Radix3])")
  debug_inspect(@kernel.factorize(2 * 97), content="Some([Radix2, Odd(97)])")
  debug_inspect(@kernel.factorize(101), content="None")
  inspect(@kernel.next_smooth(201), content="210")
}
