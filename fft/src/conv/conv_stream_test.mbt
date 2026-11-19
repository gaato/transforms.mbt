///|
/// Feeds `x` `piece` samples at a time into `room` values of output.
fn run_stream(
  step : (ArrayView[Double], MutArrayView[Double], Bool) -> @fft.Status raise,
  consumed : () -> Int32,
  produced : () -> Int32,
  x : FixedArray[Double],
  piece : Int32,
  room : Int32,
) -> Array[Double] raise {
  let out = FixedArray::make(room, 0.0)
  let got = []
  let mut pos = 0
  for ;; {
    let stop = @cmp.minimum(pos + piece, x.length())
    let last = stop == x.length()
    let mut rest = x[pos:stop]
    for ;; {
      let status = step(rest, out.mut_view(), last)
      rest = rest[consumed():]
      for i in 0..<produced() {
        got.push(out[i])
      }
      match status {
        Done => return got
        NeedMoreOutput => continue
        NeedMoreInput => break
      }
    }
    pos = stop
  }
}

///|
fn overlap_add(
  kernel : FixedArray[Double],
  block : Int32?,
  x : FixedArray[Double],
  piece : Int32,
  room : Int32,
) -> Array[Double] raise {
  let s = @conv.OverlapAdd::new(kernel[:], block?)
  run_stream(
    (i, o, e) => s.step(i, o, end=e),
    () => s.last_consumed(),
    () => s.last_produced(),
    x,
    piece,
    room,
  )
}

///|
fn overlap_save(
  kernel : FixedArray[Double],
  block : Int32?,
  x : FixedArray[Double],
  piece : Int32,
  room : Int32,
) -> Array[Double] raise {
  let s = @conv.OverlapSave::new(kernel[:], block?)
  run_stream(
    (i, o, e) => s.step(i, o, end=e),
    () => s.last_consumed(),
    () => s.last_produced(),
    x,
    piece,
    room,
  )
}

///|
test "streamed convolution: exact up to rounding, the same bits for every split" {
  let x = FixedArray::makei(700, value)
  for m in [1, 3, 31, 200] {
    let kernel = FixedArray::makei(m, i => value(i + 500))
    let exact = @conv.convolve(x[:], kernel[:], method=Direct)
    for block in [None, Some(1), Some(17), Some(256)] {
      let reference_add = overlap_add(kernel, block, x, x.length(), 1 << 16)
      let reference_save = overlap_save(kernel, block, x, x.length(), 1 << 16)
      for name, got in [reference_add, reference_save] {
        assert_eq(got.length(), exact.length())
        let r = fft_error(
          FixedArray::from_array(got),
          exact[:],
          x,
          kernel,
          got.length(),
        )
        assert_true(
          r <= tolerance,
          msg="kernel \{m} block \{block} stream \{name}: \{r}",
        )
      }
      for piece in [1, 7, 64] {
        for room in [1, 13, 1 << 16] {
          assert_true(
            overlap_add(kernel, block, x, piece, room) == reference_add,
            msg="add: kernel \{m} block \{block} piece \{piece} room \{room}",
          )
          assert_true(
            overlap_save(kernel, block, x, piece, room) == reference_save,
            msg="save: kernel \{m} block \{block} piece \{piece} room \{room}",
          )
        }
      }
    }
  }
}

///|
test "a stream with no input gives the kernel's tail of zeros" {
  let kernel = FixedArray::makei(4, value)
  let got = overlap_add(kernel, None, FixedArray::make(0, 0.0), 1, 16)
  inspect(got, content="[0, 0, 0]")
}
