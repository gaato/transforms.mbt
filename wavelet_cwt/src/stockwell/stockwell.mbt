///|
/// The Stockwell (S) transform: a short-time Fourier transform whose
/// Gaussian window narrows as 1/f, so it keeps absolute phase like the STFT
/// and resolves like a wavelet transform. Computed per frequency in the
/// Fourier domain through gaato/fft, O(n² log n) for all frequencies.

///|
/// Frequencies × time of interleaved complex values, frequency-major.
pub struct StockwellSpectrum {
  /// Frequency indices k (k / (n·sampling_period) in cycles per unit time).
  frequencies : FixedArray[Int32]
  len : Int32
  data : FixedArray[Double]
}

///|
/// The S-transform at frequency indices `min_freq ..= max_freq` (all
/// nonnegative ones when omitted). `gamma` widens the window: the standard
/// transform has gamma = 1.
pub fn stockwell(
  x : ArrayView[Double],
  min_freq~ : Int32 = 0,
  max_freq? : Int32,
  gamma~ : Double = 1.0,
) -> StockwellSpectrum raise @fft.FftError {
  ignore((x, min_freq, max_freq, gamma))
  ...
}

///|
/// The inverse from a spectrum over all nonnegative frequencies: summing
/// over time recovers the Fourier transform exactly.
pub fn istockwell(
  spectrum : StockwellSpectrum,
) -> FixedArray[Double] raise @fft.FftError {
  ignore(spectrum)
  ...
}
