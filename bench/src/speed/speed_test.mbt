///|
/// Lengths: powers of 2, 3, 5, 7, a mixed length, primes on both sides of
/// the Bluestein threshold (100) and a large prime.
let lengths : Array[Int32] = [
  1024, 65536, 1048576, 6561, 15625, 16807, 15015, 97, 101, 1009, 10007,
]

///|
test "complex forward" (b : @bench.T) {
  for n in lengths {
    let plan = @fft.ComplexPlan::new(n) catch { _ => abort("plan") }
    let buf = FixedArray::makei(2 * n, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })
    b.bench(name="complex n=\{n}", () => {
      plan.forward(buf, norm=Ortho) catch {
        _ => abort("forward")
      }
      b.keep(buf[0])
    })
  }
}

///|
test "real forward" (b : @bench.T) {
  for n in [1024, 65536, 1048576, 6561, 1009] {
    let plan = @fft.RealPlan::new(n) catch { _ => abort("plan") }
    let x = FixedArray::makei(n, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })
    let out = FixedArray::make(2 * (n / 2 + 1), 0.0)
    b.bench(name="real n=\{n}", () => {
      plan.forward(x[:], out) catch {
        _ => abort("forward")
      }
      b.keep(out[0])
    })
  }
}
