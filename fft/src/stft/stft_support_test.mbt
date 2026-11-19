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
/// Largest difference relative to the largest magnitude: conventions are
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
