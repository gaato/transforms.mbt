///|
/// A row-major N-dimensional array of reals with its shape: what a call
/// returns when the shape of its result is not the shape it was given
/// (`conv.convolve_n`). Inputs stay a values array and a shape, as in
/// `fftn`; complex N-D values do too, since interleaving makes them twice
/// as many as the shape's cells.
#derive(Eq, Debug)
pub struct Grid {
  shape : FixedArray[Int32]
  data : FixedArray[Double]
}

///|
/// Copies `data` into a grid of `shape`: at least one dimension, each at
/// least 1, and exactly one value per cell.
pub fn Grid::new(
  shape : ArrayView[Int32],
  data : ArrayView[Double],
) -> Grid raise FftError {
  guard shape.length() >= 1 else {
    raise InvalidParameter(name="shape", reason="no dimensions")
  }
  let mut cells = 1
  for i, d in shape {
    guard d >= 1 else { raise InvalidDimension(axis=i, size=d) }
    cells = cells * d
  }
  guard data.length() == cells else {
    raise ShapeMismatch(expected=cells, got=data.length())
  }
  {
    shape: FixedArray::from_iter(shape.iter()),
    data: FixedArray::from_iter(data.iter()),
  }
}
