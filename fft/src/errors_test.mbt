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
test "real plans check both buffer sizes before writing" {
  let plan = @fft.RealPlan::new(8)
  let short = FixedArray::make(7, 1.0)
  let half = FixedArray::make(9, 1.0)
  let valid = FixedArray::make(10, 1.0)
  debug_inspect(
    raised(() => plan.forward(short[:], valid)),
    content="Some(BufferTooShort(needed=8, got=7))",
  )
  debug_inspect(
    raised(() => plan.forward(valid[:], half)),
    content="Some(BufferTooShort(needed=10, got=9))",
  )
  debug_inspect(
    raised(() => plan.inverse(half[:], valid)),
    content="Some(BufferTooShort(needed=10, got=9))",
  )
  debug_inspect(
    raised(() => plan.inverse(valid[:], short)),
    content="Some(BufferTooShort(needed=8, got=7))",
  )
  for buf in [short, half, valid] {
    for x in buf {
      assert_eq(x, 1.0)
    }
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

///|
test "misuse found in review raises at the call" {
  let x = FixedArray::make(20, 1.0)
  debug_inspect(
    raised(() => ignore(@fft.fftn(x[:], [2, 2][:]))),
    content="Some(ShapeMismatch(expected=8, got=20))",
  )
  debug_inspect(
    raised(() => ignore(@fft.ifftn(x[:], [2, 2][:]))),
    content="Some(ShapeMismatch(expected=8, got=20))",
  )
  debug_inspect(
    raised(() => ignore(@fft.fftfreq(-3))),
    content="Some(InvalidLength(-3))",
  )
  debug_inspect(
    raised(() => ignore(@fft.rfftfreq(4, d=0.0))),
    content="Some(InvalidParameter(name=\"d\", reason=\"not finite and nonzero: 0\"))",
  )
  debug_inspect(
    raised(() => ignore(@fft.view(x, @fft.tuple_codec, offset=-1))),
    content="Some(InvalidParameter(name=\"offset\", reason=\"negative: -1\"))",
  )
  debug_inspect(
    raised(() => ignore(@fft.view(x, @fft.tuple_codec, len=-1))),
    content="Some(InvalidParameter(name=\"len\", reason=\"negative: -1\"))",
  )
  debug_inspect(
    raised(() => ignore(@fft.irfft([1.0, 0.0, 2.0][:]))),
    content=(
      #|Some(
      #|  InvalidParameter(
      #|    name="x",
      #|    reason="interleaved complex values of odd length 3",
      #|  ),
      #|)
    ),
  )
  debug_inspect(
    raised(() => ignore(@fft.fftshift([1.0, 2.0, 3.0][:], interleaved=true))),
    content=(
      #|Some(
      #|  InvalidParameter(
      #|    name="x",
      #|    reason="interleaved complex values of odd length 3",
      #|  ),
      #|)
    ),
  )
}

///|
test "a grid holds one value per cell of its shape" {
  let g = @fft.Grid::new([2, 3][:], [1.0, 2, 3, 4, 5, 6][:])
  debug_inspect(
    g.shape,
    content=(
      #|<FixedArray: [2, 3]>
    ),
  )
  debug_inspect(
    raised(() => ignore(@fft.Grid::new([2, 3][:], [1.0][:]))),
    content="Some(ShapeMismatch(expected=6, got=1))",
  )
  debug_inspect(
    raised(() => ignore(@fft.Grid::new([2, 0][:], [][:]))),
    content="Some(InvalidDimension(axis=1, size=0))",
  )
}
