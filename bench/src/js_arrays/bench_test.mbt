///|
fn input_value(i : Int32) -> Double {
  ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
}

///|
fn[S : Store] filled(like : S, len : Int32) -> S {
  let a = like.fresh(len)
  for i in 0..<len {
    a.put(i, input_value(i))
  }
  a
}

///|
test "the copied kernel matches gaato/fft on both array types" {
  for n in [4096, 1009, 210] {
    let x = FixedArray::makei(2 * n, input_value)
    let reference = @fft.fft(x[:], norm=Ortho)
    let fixed : FixedArray[Double] = filled(FixedArray::make(0, 0.0), 2 * n)
    Plan::new(fixed, n).forward(fixed)
    let typed = filled(F64::make(0), 2 * n)
    Plan::new(typed, n).forward(typed)
    let mut worst = 0.0
    for i in 0..<(2 * n) {
      let d1 = (fixed[i] - reference[i]).abs()
      let d2 = (typed.read(i) - fixed[i]).abs()
      // Double::max ignores a single NaN, which must fail this comparison.
      assert_false(d1.is_nan() || d2.is_nan(), msg="n=\{n}, i=\{i}")
      worst = worst.max(d1.max(d2 * 1.0e6))
    }
    // Same algorithm, different twiddle source: agreement to rounding; the
    // two array types give identical bits.
    assert_true(worst < 1.0e-9, msg="n=\{n}: \{worst}")
  }
}

///|
test "FFT kernel: FixedArray[Double] against Float64Array" (b : @bench.T) {
  for n in [4096, 65536, 1009] {
    let x = FixedArray::makei(2 * n, input_value)
    let library = @fft.ComplexPlan::new(n) catch { _ => abort("plan") }
    let lib_buf = x.copy()
    b.bench(name="n=\{n} gaato/fft ComplexPlan::forward (FixedArray[Double])", () => {
      library.forward(lib_buf, norm=Ortho) catch {
        _ => abort("forward")
      }
      b.keep(lib_buf[0])
    })
    let fixed : FixedArray[Double] = filled(FixedArray::make(0, 0.0), 2 * n)
    let fixed_plan = Plan::new(fixed, n)
    b.bench(name="n=\{n} copied kernel on FixedArray[Double]", () => {
      fixed_plan.forward(fixed)
      b.keep(fixed[0])
    })
    let typed = filled(F64::make(0), 2 * n)
    let typed_plan = Plan::new(typed, n)
    b.bench(name="n=\{n} copied kernel on Float64Array", () => {
      typed_plan.forward(typed)
      b.keep(typed.read(0))
    })
  }
}

///|
test "a[i] = a[i] * s + b[i] over 1M values" (bt : @bench.T) {
  let n = 1 << 20
  let s = 0.999
  let fa = FixedArray::makei(n, input_value)
  let fb = FixedArray::makei(n, i => input_value(i + 1))
  bt.bench(name="axpy 1M FixedArray[Double]", () => {
    for i in 0..<n {
      fa[i] = fa[i] * s + fb[i]
    }
    bt.keep(fa[0])
  })
  let ta = F64::make(n)
  let tb = F64::make(n)
  for i in 0..<n {
    ta.write(i, input_value(i))
    tb.write(i, input_value(i + 1))
  }
  bt.bench(name="axpy 1M Float64Array", () => {
    for i in 0..<n {
      ta.write(i, ta.read(i) * s + tb.read(i))
    }
    bt.keep(ta.read(0))
  })
}
