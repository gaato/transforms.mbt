///|
fn max_abs_diff(a : FixedArray[Double], b : FixedArray[Double]) -> Double {
  let mut m = 0.0
  for i in 0..<a.length() {
    let d = (a[i] - b[i]).abs()
    if d > m {
      m = d
    }
  }
  m
}

///|
let lengths : Array[Int32] = [
  1, 2, 3, 5, 7, 8, 12, 30, 97, 101, 128, 210, 243, 1000, 1009, 4096,
]

///|
test "ifft undoes fft and irfft undoes rfft" {
  for n in lengths {
    let x = FixedArray::makei(2 * n, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })
    let back = @fft.ifft(@fft.fft(x[:])[:])
    assert_true(
      max_abs_diff(x, back) < 1.0e-13,
      msg="complex round trip n=\{n}",
    )
    let r = FixedArray::makei(n, i => x[i])
    let back = @fft.irfft(@fft.rfft(r[:])[:], n~)
    assert_true(max_abs_diff(r, back) < 1.0e-13, msg="real round trip n=\{n}")
  }
}

///|
test "ortho preserves the norm (Parseval)" {
  for n in lengths {
    let x = FixedArray::makei(2 * n, i => {
      ((i * 31 + 7) % 257).to_double() / 128.0 - 1.0
    })
    let y = @fft.fft(x[:], norm=Ortho)
    let mut ex = 0.0
    let mut ey = 0.0
    for i in 0..<(2 * n) {
      ex = ex + x[i] * x[i]
      ey = ey + y[i] * y[i]
    }
    assert_true((ex - ey).abs() <= 1.0e-13 * ex, msg="Parseval n=\{n}")
  }
}

///|
test "the plans agree with the entry points and with each other's layouts" {
  // rfft equals the first n/2 + 1 values of the complex transform.
  for n in lengths {
    let r = FixedArray::makei(n, i => {
      ((i * 13 + 5) % 101).to_double() / 64.0 - 0.75
    })
    let c = FixedArray::makei(2 * n, i => {
      if i % 2 == 0 {
        r[i / 2]
      } else {
        0.0
      }
    })
    let full = @fft.fft(c[:])
    let half = @fft.rfft(r[:])
    let mut d = 0.0
    for i in 0..<half.length() {
      let e = (full[i] - half[i]).abs()
      if e > d {
        d = e
      }
    }
    assert_true(d < 1.0e-12, msg="rfft matches fft n=\{n}")
  }
}

///|
test "radix 8 rotates a large complex impulse without overflowing the sum" {
  // The diagonal rotation has magnitude √2·x, which fits although 2·x does not.
  let x = 1.0e308
  let impulse = FixedArray::make(16, 0.0)
  impulse[2] = x
  impulse[3] = x
  let fwd = @fft.fft(impulse[:])
  let inv = @fft.ifft(impulse[:], norm=Forward)
  let root = 2.0.sqrt()
  assert_true((fwd[2] / x - root).abs() < 1.0e-15)
  assert_true((fwd[7] / x + root).abs() < 1.0e-15)
  assert_true((inv[3] / x - root).abs() < 1.0e-15)
  assert_true((inv[6] / x + root).abs() < 1.0e-15)
}

///|
test "real plans reuse scratch with overlapping input and output, all norms" {
  // Cover both final Stockham buffers, odd half lengths, the middle bin
  // and Bluestein for both the full and the half transform.
  let norms : Array[@fft.Norm] = [Backward, Ortho, Forward]
  for n in [1, 2, 3, 4, 6, 8, 10, 16, 30, 64, 101, 202, 3840, 4096] {
    let plan = @fft.RealPlan::new(n)
    let width = 2 * (n / 2 + 1)
    let buf = FixedArray::make(width + 1, 0.0)
    for pass, norm in norms {
      for j in 0..<n {
        buf[j + 1] = value(j + pass)
      }
      buf[width] = 123.0
      let complex = FixedArray::makei(2 * n, i => {
        if i % 2 == 0 {
          buf[1 + i / 2]
        } else {
          0.0
        }
      })
      let full = @fft.fft(complex[:], norm~)
      plan.forward(buf[1:n + 1], buf, norm~)
      for i in 0..<width {
        assert_true(
          (buf[i] - full[i]).abs() < 1.0e-11,
          msg="forward n=\{n} i=\{i}",
        )
      }
      assert_eq(buf[width], 123.0)
      // Neither of these imaginary parts carries information.
      buf[1] = 123.0
      if n % 2 == 0 {
        buf[n + 1] = -456.0
      }
      let tail = buf[n]
      plan.inverse(buf[:width], buf, norm~)
      for i in 0..<n {
        assert_true(
          (buf[i] - value(i + pass)).abs() < 1.0e-13,
          msg="inverse n=\{n} i=\{i}",
        )
      }
      assert_eq(buf[n], tail)
    }
  }
}

///|
test "strided and N-D transforms equal transforms of the gathered lines" {
  let shape = [3, 4, 5]
  let total = 60
  let x = FixedArray::makei(2 * total, i => {
    ((i * 7 + 1) % 23).to_double() / 8.0 - 1.0
  })
  let y = @fft.fftn(x[:], shape[:])
  // The DFT along each axis in turn, by explicit gathering.
  let z = x.copy()
  let strides = [20, 5, 1]
  for a in 0..<3 {
    let len = shape[a]
    let plan = @fft.ComplexPlan::new(len)
    for base in 0..<total {
      // a base is the start of a line when its index along a is 0
      if base / strides[a] % len == 0 {
        let line = FixedArray::make(2 * len, 0.0)
        for k in 0..<len {
          line[2 * k] = z[2 * (base + k * strides[a])]
          line[2 * k + 1] = z[2 * (base + k * strides[a]) + 1]
        }
        plan.forward(line)
        for k in 0..<len {
          z[2 * (base + k * strides[a])] = line[2 * k]
          z[2 * (base + k * strides[a]) + 1] = line[2 * k + 1]
        }
      }
    }
  }
  assert_true(max_abs_diff(y, z) == 0.0)
  let back = @fft.ifftn(y[:], shape[:])
  assert_true(max_abs_diff(x, back) < 1.0e-14)
}

///|
test "frequencies and shifts follow NumPy" {
  inspect(@fft.fftfreq(5, d=0.5), content="[0, 0.4, 0.8, -0.8, -0.4]")
  inspect(@fft.fftfreq(4), content="[0, 0.25, -0.5, -0.25]")
  inspect(@fft.rfftfreq(5), content="[0, 0.2, 0.4]")
  inspect(@fft.fftshift([0.0, 1, 2, 3, 4][:]), content="[3, 4, 0, 1, 2]")
  inspect(@fft.ifftshift([3.0, 4, 0, 1, 2][:]), content="[0, 1, 2, 3, 4]")
  inspect(
    @fft.fftshift([0.0, 0, 1, 1, 2, 2, 3, 3][:], interleaved=true),
    content="[2, 2, 3, 3, 0, 0, 1, 1]",
  )
  inspect(@fft.next_fast_len(97), content="98")
  inspect(@fft.next_fast_len(121, real=true), content="126")
}

///|
/// FNV-1a over the bit patterns of the outputs. The same content on every
/// backend means the same bits on every backend.
fn bits_hash(acc : UInt64, x : FixedArray[Double]) -> UInt64 {
  let mut h = acc
  for v in x {
    h = (h ^ v.reinterpret_as_uint64()) * 1099511628211UL
  }
  h
}

///|
test "every backend computes the same bits" {
  let mut h = 14695981039346656037UL
  for n in [1, 2, 3, 6, 7, 16, 60, 97, 101, 1000, 2003] {
    let x = FixedArray::makei(2 * n, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })
    h = bits_hash(h, @fft.fft(x[:]))
    h = bits_hash(h, @fft.ifft(x[:], norm=Ortho))
    h = bits_hash(h, @fft.rfft(x[0:n]))
  }
  inspect(h, content="11319976739169019453")
}

///|
test "real plans compute the same bits on every backend in both directions" {
  let mut h = 14695981039346656037UL
  for
    n in [1, 2, 4, 6, 16, 202, 1000, 1009, 1024, 2048, 3840, 4096, 48000, 65536] {
    let plan = @fft.RealPlan::new(n)
    let time = FixedArray::makei(n, value)
    let freq = FixedArray::makei(2 * (n / 2 + 1), value)
    let spectrum = FixedArray::make(freq.length(), 0.0)
    plan.forward(time[:], spectrum)
    h = bits_hash(h, spectrum)
    plan.inverse(freq[:], time, norm=Ortho)
    h = bits_hash(h, time)
  }
  inspect(h, content="11228866550320548710")
}

///|
test "rfftn is the half of fftn along its last axis, and irfftn undoes it" {
  let cases : Array[(Array[Int32], Array[Int32]?)] = [
    ([4, 6], None),
    ([3, 5, 7], None),
    ([3, 5, 7], Some([0, 1])),
    ([3, 5, 8], Some([2, 0])),
    ([9], None),
  ]
  for case in cases {
    let (shape, axes) = case
    let total = shape.fold(init=1, (a, b) => a * b)
    let x = FixedArray::makei(total, i => {
      ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
    })
    let half = @fft.rfftn(x[:], shape[:], axes?=axes.map(a => a[:]))
    let complex = FixedArray::makei(2 * total, i => {
      if i % 2 == 0 {
        x[i / 2]
      } else {
        0.0
      }
    })
    let full = @fft.fftn(complex[:], shape[:], axes?=axes.map(a => a[:]))
    let last = match axes {
      Some(a) => a[a.length() - 1]
      None => shape.length() - 1
    }
    // Compare element by element through row-major coordinates.
    let half_shape = shape.mapi((i, d) => if i == last { d / 2 + 1 } else { d })
    let count = half_shape.fold(init=1, (a, b) => a * b)
    let mut gap = 0.0
    for i in 0..<count {
      let mut rest = i
      let mut target = 0
      let mut stride = 1
      for axis = shape.length() - 1; axis >= 0; axis = axis - 1 {
        let coord = rest % half_shape[axis]
        rest = rest / half_shape[axis]
        target = target + coord * stride
        stride = stride * shape[axis]
      }
      gap = @cmp.maximum(gap, (half[2 * i] - full[2 * target]).abs())
      gap = @cmp.maximum(gap, (half[2 * i + 1] - full[2 * target + 1]).abs())
    }
    assert_true(gap < 1.0e-12, msg="shape \{shape}: \{gap}")
    let back = @fft.irfftn(half[:], shape[:], axes?=axes.map(a => a[:]))
    for i in 0..<total {
      assert_true(
        (back[i] - x[i]).abs() < 1.0e-14,
        msg="shape \{shape} at \{i}",
      )
    }
  }
}
