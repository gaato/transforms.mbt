///|
test "a scalogram can be built, edited and copied out" {
  let s = @wavelet_cwt.Scalogram::from_scale_major(
    [1.0, 2, 3, 4, 5, 6, 7, 8][:],
    scales=[1.0, 2.0][:],
    frequencies=[0.5, 0.25][:],
  )
  debug_inspect((s.length(), s.at(1, 0)), content="(2, (5, 6))")
  s.set(0, 1, (0.0, -1.0))
  debug_inspect(
    s.to_scale_major(),
    content="<FixedArray: [1, 2, 0, -1, 5, 6, 7, 8]>",
  )
  let refused = try {
    ignore(
      @wavelet_cwt.Scalogram::from_scale_major(
        [1.0, 2][:],
        scales=[0.0][:],
        frequencies=[1.0][:],
      ),
    )
    None
  } catch {
    e => Some(e)
  }
  debug_inspect(refused, content="Some(InvalidScale(0))")
}
