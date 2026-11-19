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
  guard shape.length() >= 1 else { raise InvalidShape("empty shape") }
  for d in shape {
    guard d >= 1 else { raise InvalidShape("dimension \{d} below 1") }
  }
  let axes = match axes {
    Some(axes) => FixedArray::makei(axes.length(), i => axes[i])
    None => FixedArray::makei(shape.length(), i => i)
  }
  for a in axes {
    guard a >= 0 && a < shape.length() else {
      raise InvalidShape("axis \{a} outside \{shape.length()} dimensions")
    }
  }
  let plans = []
  for a in axes {
    plans.push(ComplexPlan::new(shape[a]))
  }
  { shape: FixedArray::makei(shape.length(), i => shape[i]), axes, plans, }
}

///|
pub fn NdPlan::forward(
  self : NdPlan,
  buf : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  self.run(buf, norm, -1)
}

///|
pub fn NdPlan::inverse(
  self : NdPlan,
  buf : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  self.run(buf, norm, 1)
}

///|
/// The N-dimensional DFT of a row-major array of interleaved complex values
/// with `shape`, in a new array, as NumPy's `fftn`. `NdPlan` transforms in
/// place.
pub fn fftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let plan = NdPlan::new(shape, axes?)
  let buf = FixedArray::makei(x.length(), i => x[i])
  plan.forward(buf, norm~)
  buf
}

///|
pub fn ifftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let plan = NdPlan::new(shape, axes?)
  let buf = FixedArray::makei(x.length(), i => x[i])
  plan.inverse(buf, norm~)
  buf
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

///|
fn NdPlan::run(
  self : NdPlan,
  buf : FixedArray[Double],
  norm : Norm,
  sign : Int32,
) -> Unit raise FftError {
  let mut total = 1
  for d in self.shape {
    total = total * d
  }
  guard buf.length() >= 2 * total else {
    raise BufferTooShort(needed=2 * total, got=buf.length())
  }
  for i, a in self.axes {
    let len = self.shape[a]
    let mut inner = 1
    for d in (a + 1)..<self.shape.length() {
      inner = inner * self.shape[d]
    }
    let outer = total / (len * inner)
    let plan = self.plans[i]
    for o in 0..<outer {
      for q in 0..<inner {
        let offset = o * len * inner + q
        if sign < 0 {
          plan.forward(buf, offset~, stride=inner, norm~)
        } else {
          plan.inverse(buf, offset~, stride=inner, norm~)
        }
      }
    }
  }
}
