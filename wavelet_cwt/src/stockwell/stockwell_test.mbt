///|
test "a Stockwell spectrum can be built, edited and copied out" {
  let s = @stockwell.StockwellSpectrum::from_frequency_major(
    [1.0, 2, 3, 4, 5, 6, 7, 8][:],
    frequencies=[0, 3][:],
  )
  debug_inspect((s.length(), s.at(1, 1)), content="(2, (7, 8))")
  s.set(1, 1, (0.0, 0.0))
  debug_inspect(
    s.to_frequency_major(),
    content="<FixedArray: [1, 2, 3, 4, 5, 6, 0, 0]>",
  )
  let refused = try {
    ignore(
      @stockwell.StockwellSpectrum::from_frequency_major(
        [1.0, 2, 3, 4][:],
        frequencies=[2, 1][:],
      ),
    )
    None
  } catch {
    e => Some(e)
  }
  assert_true(refused is Some(InvalidParameter(name="frequencies", ..)))
}
