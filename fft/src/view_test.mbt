///|
test "a view reads and writes interleaved values as the caller's type" {
  let buf : FixedArray[Double] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  let v = @fft.view(buf, @fft.tuple_codec, offset=1)
  inspect(v.length(), content="2")
  inspect(v[0], content="(3, 4)")
  v[1] = (7.0, 8.0)
  inspect(buf, content="[1, 2, 3, 4, 7, 8]")
  inspect(
    @fft.to_array(buf, @fft.tuple_codec),
    content="[(1, 2), (3, 4), (7, 8)]",
  )
  inspect(@fft.from_array([(1.0, -1.0)], @fft.tuple_codec), content="[1, -1]")
}

///|
test "a view past the end is refused" {
  let buf = FixedArray::make(4, 0.0)
  let refused = try {
    ignore(@fft.view(buf, @fft.tuple_codec, offset=1, len=2))
    None
  } catch {
    e => Some(e)
  }
  debug_inspect(refused, content="Some(BufferTooShort(needed=6, got=4))")
}
