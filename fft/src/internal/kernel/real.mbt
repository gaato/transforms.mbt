///|
/// The kernels run on any real scalar with these operations. Complex values
/// are pairs of scalars in one array (real, imaginary, real, …), never a
/// struct, because an array of structs is slower on native without
/// `#valtype` and on js always. Twiddle factors are computed in `Double` and
/// converted once, when a plan is built.
pub(open) trait Real: Add + Sub + Mul + Neg {
  fn from_double(Double) -> Self
}

///|
pub impl Real for Double with fn from_double(x) {
  x
}

///|
pub impl Real for Float with fn from_double(x) {
  Float::from_double(x)
}
