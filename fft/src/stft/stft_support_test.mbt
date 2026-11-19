///|
let signal_len : Int32 = 200

///|
/// The dyadic signal of scripts/gen_fft_stft_tests.py.
fn signal() -> FixedArray[Double] {
  FixedArray::makei(signal_len, i => {
    ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
}

///|
/// The complex signal of scripts/gen_fft_stft_tests.py, interleaved: the
/// real signal plus an imaginary part by a second dyadic formula.
fn complex_signal() -> FixedArray[Double] {
  let re = signal()
  FixedArray::makei(2 * signal_len, i => {
    let t = i / 2
    if i % 2 == 0 {
      re[t]
    } else {
      ((t * 3571 + 7) % 1021).to_double() / 512.0 - 1.0
    }
  })
}

///|
/// Largest difference relative to the largest magnitude: conventions are

///|
/// right when it is at rounding level.
fn relative_gap(got : FixedArray[Double], expected : Array[Double]) -> Double {
  let mut scale = 0.0
  let mut gap = 0.0
  for i, e in expected {
    scale = @cmp.maximum(scale, e.abs())
    gap = @cmp.maximum(gap, (got[i] - e).abs())
  }
  if scale == 0.0 {
    gap
  } else {
    gap / scale
  }
}

///|
let convention_tolerance : Double = 2.0e-15

///|
fn check_stft(
  config : @stft.StftConfig,
  frames : Int32,
  bins : Int32,
  expected : Array[Double],
) -> Unit raise {
  let s = @stft.stft(signal()[:], config)
  assert_eq(s.frames(), frames)
  assert_eq(s.bins(), bins)
  let gap = relative_gap(s.to_bin_major(), expected)
  if !(gap <= convention_tolerance) {
    fail("relative gap \{gap}")
  }
}

///|
fn check_istft(
  config : @stft.StftConfig,
  length : Int32?,
  expected : Array[Double],
) -> Unit raise {
  let s = @stft.stft(signal()[:], config)
  let y = @stft.istft(s, config, length?)
  assert_eq(y.length(), expected.length())
  let gap = relative_gap(y, expected)
  if !(gap <= convention_tolerance) {
    fail("relative gap \{gap}")
  }
}

///|
test "a negative istft length raises" {
  let config = @stft.StftConfig::scipy(segment=16)
  let s = @stft.stft(signal()[:], config)
  let refused = try {
    ignore(@stft.istft(s, config, length=-1))
    None
  } catch {
    e => Some(e)
  }
  debug_inspect(
    refused,
    content="Some(InvalidParameter(name=\"length\", reason=\"negative: -1\"))",
  )
}

///|
fn check_stft_complex(
  config : @stft.StftConfig,
  frames : Int32,
  bins : Int32,
  expected : Array[Double],
) -> Unit raise {
  let s = @stft.stft_complex(complex_signal()[:], config)
  assert_eq(s.frames(), frames)
  assert_eq(s.bins(), bins)
  assert_false(s.onesided())
  let gap = relative_gap(s.to_bin_major(), expected)
  if !(gap <= convention_tolerance) {
    fail("relative gap \{gap}")
  }
}

///|
fn check_istft_complex(
  config : @stft.StftConfig,
  expected : Array[Double],
) -> Unit raise {
  let s = @stft.stft_complex(complex_signal()[:], config)
  let y = @stft.istft_complex(s, config)
  assert_eq(y.length(), expected.length())
  let gap = relative_gap(y, expected)
  if !(gap <= convention_tolerance) {
    fail("relative gap \{gap}")
  }
}

///|
/// The error a call raised, or `None`.
fn raised(f : () -> Unit raise @fft.FftError) -> @fft.FftError? {
  try f() catch {
    e => Some(e)
  } noraise {
    _ => None
  }
}

///|
test "a complex STFT inverts to its samples, and only through istft_complex" {
  // x_t = exp(-iπt/2): a single negative frequency, which the real inverse
  // used to return as almost zero.
  let n = 64
  let x = FixedArray::makei(2 * n, i => {
    let t = i / 2 % 4
    if i % 2 == 0 {
      [1.0, 0.0, -1.0, 0.0][t]
    } else {
      [0.0, -1.0, 0.0, 1.0][t]
    }
  })
  let config = @stft.StftConfig::new(
    window=@window.make(Hann, 16, Periodic),
    hop=4,
    boundary=8,
  )
  let s = @stft.stft_complex(x[:], config)
  let y = @stft.istft_complex(s, config, length=n)
  let mut gap = 0.0
  for i in 0..<(2 * n) {
    gap = @cmp.maximum(gap, (x[i] - y[i]).abs())
  }
  assert_true(gap < 1.0e-14, msg="gap \{gap}")
  let refused = raised(() => ignore(@stft.istft(s, config)))
  assert_true(refused is Some(InvalidParameter(name="spectrogram", ..)))
  let real = @stft.stft(signal()[:], config)
  let refused = raised(() => ignore(@stft.istft_complex(real, config)))
  assert_true(refused is Some(InvalidParameter(name="spectrogram", ..)))
}

///|
test "a spectrogram can be edited and inverted" {
  let config = @stft.StftConfig::scipy(segment=32)
  let x = signal()
  let s = @stft.stft(x[:], config)
  // Removing every bin but 0 leaves the windowed local means.
  for t in 0..<s.frames() {
    for k in 1..<s.bins() {
      s.set(t, k, (0.0, 0.0))
    }
  }
  let y = @stft.istft(s, config, length=x.length())
  let mut mean = 0.0
  for v in x {
    mean = mean + v
  }
  mean = mean / x.length().to_double()
  let mut spread = 0.0
  for v in y {
    spread = @cmp.maximum(spread, (v - mean).abs())
  }
  // The local means stay near the global one; the signal itself does not.
  assert_true(spread < 0.5, msg="spread \{spread}")
  assert_eq(s.at(0, 1), (0.0, 0.0))
}

///|
test "spectrograms are built from either layout" {
  let config = @stft.StftConfig::librosa(fft_len=32)
  let s = @stft.stft(signal()[:], config)
  let a = @stft.Spectrogram::from_frames(s.to_frames(), fft_len=32)
  let b = @stft.Spectrogram::from_bin_major(
    s.to_bin_major(),
    frames=s.frames(),
    fft_len=32,
  )
  assert_eq(a.to_frames(), s.to_frames())
  assert_eq(b.to_frames(), s.to_frames())
  let z = @stft.Spectrogram::new(frames=3, fft_len=2, onesided=false)
  debug_inspect(
    (z.bins(), z.onesided(), z.at(2, 1)),
    content="(2, false, (0, 0))",
  )
  debug_inspect(
    raised(() => {
      ignore(@stft.Spectrogram::from_frames([1.0, 2.0, 3.0][:], fft_len=4))
    }),
    content=(
      #|Some(
      #|  InvalidParameter(
      #|    name="values",
      #|    reason="3 values are not whole frames of 6",
      #|  ),
      #|)
    ),
  )
  debug_inspect(
    raised(() => {
      ignore(@stft.Spectrogram::from_bin_major([1.0][:], frames=1, fft_len=4))
    }),
    content="Some(ShapeMismatch(expected=6, got=1))",
  )
}

///|
test "the configuration's window is read-only" {
  let config = @stft.StftConfig::scipy(segment=16)
  let w = config.window()
  assert_eq(w.length(), 16)
  assert_eq(w[0], 0.0)
}
