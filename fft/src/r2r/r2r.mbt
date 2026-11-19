///|
/// The four types of discrete cosine and sine transform, numbered as in
/// SciPy and FFTW (DCT-II is the usual "DCT", DCT-III its inverse).
#derive(Eq, Debug)
pub(all) enum Kind {
  I
  II
  III
  IV
}

///|
/// A real-to-real transform.
#derive(Eq, Debug)
pub(all) enum Transform {
  Dct(Kind)
  Dst(Kind)
}

///|
/// The transform that undoes this one up to scaling: II and III swap, I and
/// IV are their own inverses.
pub fn Transform::inverse(self : Transform) -> Transform {
  ignore(self)
  ...
}

///|
/// A reusable real-to-real transform of length n. II and III run a real FFT
/// of n with pre- and post-twiddles (Makhoul), IV a complex FFT of n/2, I a
/// real FFT of 2(n - 1); a DST is the matching DCT with the input's signs
/// alternated and its output reversed.
struct R2rPlan {
  transform : Transform
  n : Int32
  real : @fft.RealPlan?
  complex : @fft.ComplexPlan?
  twiddles : FixedArray[Double]
  work : FixedArray[Double]
}

///|
pub fn R2rPlan::new(
  transform : Transform,
  n : Int32,
) -> R2rPlan raise @fft.FftError {
  ignore((transform, n))
  ...
}

///|
/// Applies the transform with SciPy's scaling. `orthogonalize` defaults to
/// SciPy's: on exactly when `norm` is `Ortho`. It rescales the first (and
/// for type I the last) terms so the matrix is orthogonal.
pub fn R2rPlan::execute(
  self : R2rPlan,
  input : ArrayView[Double],
  output : FixedArray[Double],
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> Unit raise @fft.FftError {
  ignore((self, input, output, norm, orthogonalize))
  ...
}

///|
/// The DCT of `x`, as `scipy.fft.dct`; with `n`, `x` is cut or
/// zero-padded to n values first.
pub fn dct(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((x, n, kind, norm, orthogonalize))
  ...
}

///|
/// The inverse of `dct` with the same arguments, as `scipy.fft.idct`.
pub fn idct(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((x, n, kind, norm, orthogonalize))
  ...
}

///|
/// The DST of `x`, as `scipy.fft.dst`.
pub fn dst(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((x, n, kind, norm, orthogonalize))
  ...
}

///|
/// The inverse of `dst`, as `scipy.fft.idst`.
pub fn idst(
  x : ArrayView[Double],
  n? : Int32,
  kind~ : Kind = II,
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((x, n, kind, norm, orthogonalize))
  ...
}

///|
/// A transform over some axes of a row-major array, in a new array, as
/// `scipy.fft.dctn` and `dstn` (with `transform.inverse()` for the inverses).
pub fn transform_n(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  transform : Transform,
  axes? : ArrayView[Int32],
  norm~ : @fft.Norm = Backward,
  orthogonalize? : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((x, shape, transform, axes, norm, orthogonalize))
  ...
}
