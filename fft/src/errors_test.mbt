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
test "shape errors say which axis and which size" {
  let x = FixedArray::make(8, 0.0)
  debug_inspect(
    raised(() => ignore(@fft.fftn(x[:], [2, 2][:], axes=[2][:]))),
    content="Some(InvalidAxis(axis=2, dims=2))",
  )
  debug_inspect(
    raised(() => ignore(@fft.fftn(x[:], [2, 0][:]))),
    content="Some(InvalidDimension(axis=1, size=0))",
  )
  debug_inspect(
    raised(() => ignore(@fft.rfftn(x[:], [3, 2][:]))),
    content="Some(ShapeMismatch(expected=6, got=8))",
  )
}

///|
test "a bad argument is matched by constructor and name" {
  let e = raised(() => ignore(@fft.fft([1.0, 2.0, 3.0][:])))
  guard e is Some(InvalidParameter(name="x", ..)) else {
    fail("expected InvalidParameter on x, got \{@debug.to_string(e)}")
  }
}
