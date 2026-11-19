///|
/// A reusable transform over some axes of a row-major array of complex
/// values. Each axis is gathered into contiguous scratch, transformed and
/// scattered back, so the kernels never see a stride.
struct NdPlan {
  shape : FixedArray[Int32]
  axes : FixedArray[Int32]
  plans : Array[ComplexPlan]
}

///|
/// Plans for `shape` over `axes` (all axes when omitted).
pub fn NdPlan::new(
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
) -> NdPlan raise FftError {
  ignore((shape, axes))
  ...
}

///|
pub fn NdPlan::forward(
  self : NdPlan,
  buf : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((self, buf, norm))
  ...
}

///|
pub fn NdPlan::inverse(
  self : NdPlan,
  buf : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((self, buf, norm))
  ...
}

///|
/// The N-dimensional DFT of a row-major array of interleaved complex values
/// with `shape`, in place.
pub fn fftn(
  buf : FixedArray[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((buf, shape, axes, norm))
  ...
}

///|
pub fn ifftn(
  buf : FixedArray[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  ignore((buf, shape, axes, norm))
  ...
}

///|
/// The real N-dimensional DFT of a row-major real array with `shape`; the
/// last transformed axis is halved to n/2 + 1, as in NumPy.
pub fn rfftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  ignore((x, shape, axes, norm))
  ...
}

///|
/// The inverse of `rfftn`; `shape` is the shape of the real result.
pub fn irfftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  ignore((x, shape, axes, norm))
  ...
}
