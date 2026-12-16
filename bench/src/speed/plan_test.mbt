///|
/// Measure setup separately. The transform and stream benchmarks reuse
/// their plans across calls.
test "real plan construction" (b : @bench.T) {
  for n in [1024, 4096, 65536, 48000] {
    b.bench(name="plan n=\{n}", () => {
      let plan = @fft.RealPlan::new(n) catch { _ => abort("plan") }
      b.keep(plan)
    })
  }
}
