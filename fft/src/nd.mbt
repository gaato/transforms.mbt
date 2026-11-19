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
  let axes = checked_axes(shape, axes)
  let plans = []
  for a in axes {
    plans.push(ComplexPlan::new(shape[a]))
  }
  { shape: FixedArray::makei(shape.length(), i => shape[i]), axes, plans, }
}

///|
/// The forward DFT over the plan's axes, in place on the front of `buf`
/// (interleaved complex values in the plan's shape).
pub fn NdPlan::forward(
  self : NdPlan,
  buf : FixedArray[Double],
  norm~ : Norm = Backward,
) -> Unit raise FftError {
  self.run(buf, norm, -1)
}

///|
/// The inverse DFT over the plan's axes; see `forward`.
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
  let buf = exact_copy(x, shape)
  plan.forward(buf, norm~)
  buf
}

///|
/// The inverse of `fftn`, as NumPy's `ifftn`.
pub fn ifftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let plan = NdPlan::new(shape, axes?)
  let buf = exact_copy(x, shape)
  plan.inverse(buf, norm~)
  buf
}

///|
/// The real N-dimensional DFT of a row-major real array with `shape`, as
/// NumPy's `rfftn`: a real transform along the last of `axes`, whose length
/// becomes n/2 + 1, then complex transforms along the others. The result
/// is row-major interleaved complex values of that halved shape.
pub fn rfftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let (axes, last) = real_axes(shape, axes)
  let out_shape = halved(shape, last)
  let total = product(shape)
  guard x.length() == total else {
    raise ShapeMismatch(expected=total, got=x.length())
  }
  let out = FixedArray::make(2 * product(out_shape[:]), 0.0)
  let n = shape[last]
  let h = n / 2 + 1
  let plan = RealPlan::new(n)
  let line = FixedArray::make(n, 0.0)
  let spectrum = FixedArray::make(2 * h, 0.0)
  let inner = product(shape[last + 1:])
  let outer = total / (n * inner)
  for o in 0..<outer {
    for q in 0..<inner {
      for k in 0..<n {
        line[k] = x[o * n * inner + k * inner + q]
      }
      plan.forward(line[:], spectrum, norm~)
      for k in 0..<h {
        let i = 2 * (o * h * inner + k * inner + q)
        out[i] = spectrum[2 * k]
        out[i + 1] = spectrum[2 * k + 1]
      }
    }
  }
  let others = axes.filter(a => a != last)
  if others.length() > 0 {
    NdPlan::new(out_shape[:], axes=others[:]).forward(out, norm~)
  }
  out
}

///|
/// The inverse of `rfftn`; `shape` is the shape of the real result.
pub fn irfftn(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  axes? : ArrayView[Int32],
  norm~ : Norm = Backward,
) -> FixedArray[Double] raise FftError {
  let (axes, last) = real_axes(shape, axes)
  let in_shape = halved(shape, last)
  let count = product(in_shape[:])
  guard x.length() == 2 * count else {
    raise ShapeMismatch(expected=2 * count, got=x.length())
  }
  let buf = FixedArray::makei(x.length(), i => x[i])
  let others = axes.filter(a => a != last)
  if others.length() > 0 {
    NdPlan::new(in_shape[:], axes=others[:]).inverse(buf, norm~)
  }
  let n = shape[last]
  let h = n / 2 + 1
  let plan = RealPlan::new(n)
  let spectrum = FixedArray::make(2 * h, 0.0)
  let line = FixedArray::make(n, 0.0)
  let total = product(shape)
  let out = FixedArray::make(total, 0.0)
  let inner = product(shape[last + 1:])
  let outer = total / (n * inner)
  for o in 0..<outer {
    for q in 0..<inner {
      for k in 0..<h {
        let i = 2 * (o * h * inner + k * inner + q)
        spectrum[2 * k] = buf[i]
        spectrum[2 * k + 1] = buf[i + 1]
      }
      plan.inverse(spectrum[:], line, norm~)
      for k in 0..<n {
        out[o * n * inner + k * inner + q] = line[k]
      }
    }
  }
  out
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

///|
/// A copy of interleaved complex values that must fill `shape` exactly: a
/// longer buffer is a mistake for a one-shot call (`NdPlan` transforms the
/// front of a longer one in place).
fn exact_copy(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
) -> FixedArray[Double] raise FftError {
  let needed = 2 * product(shape)
  guard x.length() == needed else {
    raise ShapeMismatch(expected=needed, got=x.length())
  }
  FixedArray::makei(needed, i => x[i])
}

///|
fn product(shape : ArrayView[Int32]) -> Int32 {
  let mut t = 1
  for d in shape {
    t = t * d
  }
  t
}

///|
/// The axes (all when omitted), checked, and the last of them.
fn real_axes(
  shape : ArrayView[Int32],
  axes : ArrayView[Int32]?,
) -> (Array[Int32], Int32) raise FftError {
  let axes = checked_axes(shape, axes)
  guard axes.length() >= 1 else {
    raise InvalidParameter(name="axes", reason="empty")
  }
  (Array::from_iter(axes.iter()), axes[axes.length() - 1])
}

///|
fn halved(shape : ArrayView[Int32], axis : Int32) -> FixedArray[Int32] {
  FixedArray::makei(shape.length(), i => {
    if i == axis {
      shape[i] / 2 + 1
    } else {
      shape[i]
    }
  })
}

///|
/// Checks a shape (at least one dimension, each at least 1) and the axes
/// over it, all of them when omitted.
fn checked_axes(
  shape : ArrayView[Int32],
  axes : ArrayView[Int32]?,
) -> FixedArray[Int32] raise FftError {
  guard shape.length() >= 1 else {
    raise InvalidParameter(name="shape", reason="no dimensions")
  }
  for i, d in shape {
    guard d >= 1 else { raise InvalidDimension(axis=i, size=d) }
  }
  let axes = match axes {
    Some(axes) => FixedArray::makei(axes.length(), i => axes[i])
    None => FixedArray::makei(shape.length(), i => i)
  }
  for a in axes {
    guard a >= 0 && a < shape.length() else {
      raise InvalidAxis(axis=a, dims=shape.length())
    }
  }
  axes
}
