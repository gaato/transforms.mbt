///|
/// A symmetric window is for filter design; a periodic one (the symmetric
/// window of len + 1 without its last value) is for spectral analysis and
/// the STFT. Libraries default differently, so there is no default here.
#derive(Eq, Debug)
pub(all) enum Symmetry {
  Symmetric
  Periodic
}

///|
/// The general-purpose windows, with SciPy's definitions. Windows tied to
/// one format (Vorbis's power-sine) belong to that format's codec.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Window {
  Rectangular
  Hann
  Hamming
  Blackman
  BlackmanHarris
  Bartlett
  Cosine
  FlatTop
  Kaiser(beta~ : Double)
  Tukey(alpha~ : Double)
  Gaussian(std~ : Double)
  /// Dolph–Chebyshev with the given sidelobe attenuation in dB; computed
  /// through an inverse DFT.
  Chebyshev(attenuation~ : Double)
}

///|
pub fn make(
  window : Window,
  len : Int32,
  symmetry : Symmetry,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((window, len, symmetry))
  ...
}

///|
/// One period of Σ_k w(j - k·hop), or of Σ_k w(j - k·hop)² with
/// `squared`: what overlap-adding the window at this hop produces.
pub fn overlap_sum(
  window : ArrayView[Double],
  hop : Int32,
  squared~ : Bool = false,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((window, hop, squared))
  ...
}

///|
/// The largest relative deviation of `overlap_sum` from its mean: zero (to
/// rounding) when the window is COLA at this hop.
pub fn cola_error(
  window : ArrayView[Double],
  hop : Int32,
) -> Double raise @fft.FftError {
  ignore((window, hop))
  ...
}
