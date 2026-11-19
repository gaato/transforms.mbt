///|
/// The four filters of a discrete wavelet, PyWavelets' layout: decomposition
/// low and high pass, reconstruction low and high pass.
pub struct Filters {
  dec_lo : FixedArray[Double]
  dec_hi : FixedArray[Double]
  rec_lo : FixedArray[Double]
  rec_hi : FixedArray[Double]
}

///|
/// Daubechies N (db1 = Haar … db38) by spectral factorisation, choosing the
/// minimum-phase roots. Generated with mpmath into a table.
pub fn daubechies(n : Int32) -> Filters? {
  ignore(n)
  ...
}

///|
/// Symlets N (sym2 … sym20): the same factorisation with the root choice
/// closest to linear phase, as PyWavelets tabulates it.
pub fn symlet(n : Int32) -> Filters? {
  ignore(n)
  ...
}

///|
/// Coiflets N (coif1 … coif17).
pub fn coiflet(n : Int32) -> Filters? {
  ignore(n)
  ...
}

///|
/// Cohen–Daubechies–Feauveau biorthogonal Nr.Nd (bior1.1 … bior6.8).
pub fn biorthogonal(nr : Int32, nd : Int32) -> Filters? {
  ignore((nr, nd))
  ...
}

///|
/// The discrete Meyer FIR approximation (dmey).
pub fn discrete_meyer() -> Filters {
  ...
}
