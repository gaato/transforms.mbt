///|
/// Every error of this module, including the `stockwell` package's, raised
/// when a call starts. The constructor and its numeric fields are the
/// contract to branch on; a `reason` is for people and may change.
#non_exhaustive
#derive(Debug)
pub(all) suberror CwtError {
  InvalidLength(Int32)
  /// A scale or frequency that is not positive and finite.
  InvalidScale(Double)
  /// An argument outside its domain; `name` is the argument's name in the
  /// function's signature.
  InvalidParameter(name~ : String, reason~ : String)
  /// A number of values that is not what the shape needs.
  ShapeMismatch(expected~ : Int32, got~ : Int32)
  /// The wavelet has no inverse formula here (not admissible, or no known
  /// reconstruction constant).
  NotInvertible(reason~ : String)
}

///|
/// The continuous wavelets of PyWavelets, and the analytic wavelets of
/// MATLAB's `cwt`. Parameters are explicit; PyWavelets' string names
/// ("cmor1.5-1.0") map with `ContinuousWavelet::named`.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum ContinuousWavelet {
  /// Derivatives of a Gaussian, order 1 … 8 (gaus1 … gaus8).
  Gaussian(order~ : Int32)
  /// The second Gaussian derivative, normalised (mexh).
  MexicanHat
  /// Real Morlet, exp(-t²/2) cos(5t) (morl).
  Morlet
  /// Complex Gaussian derivatives, order 1 … 8 (cgau1 … cgau8).
  ComplexGaussian(order~ : Int32)
  /// Complex Morlet (cmorB-C).
  ComplexMorlet(bandwidth~ : Double, center~ : Double)
  /// Shannon (shanB-C).
  Shannon(bandwidth~ : Double, center~ : Double)
  /// Frequency B-spline (fbspM-B-C).
  FrequencyBSpline(order~ : Int32, bandwidth~ : Double, center~ : Double)
  /// Analytic Morlet, defined in frequency (MATLAB "amor").
  AnalyticMorlet(center~ : Double)
  /// Generalized Morse (MATLAB "morse"; default gamma 3, beta 20).
  Morse(gamma~ : Double, beta~ : Double)
  /// Bump (MATLAB "bump"; default mu 5, sigma 0.6).
  Bump(mu~ : Double, sigma~ : Double)
}

///|
pub fn ContinuousWavelet::named(
  name : String,
) -> ContinuousWavelet raise CwtError {
  ignore(name)
  ...
}

///|
/// Whether the wavelet is complex-valued; a real wavelet gives real
/// coefficients.
pub fn ContinuousWavelet::is_complex(self : ContinuousWavelet) -> Bool {
  ignore(self)
  ...
}

///|
/// ψ(t), as (re, im).
pub fn ContinuousWavelet::psi(
  self : ContinuousWavelet,
  t : Double,
) -> (Double, Double) {
  ignore((self, t))
  ...
}

///|
/// The Fourier transform ψ̂(ω), as (re, im), for the FFT method.
pub fn ContinuousWavelet::psi_hat(
  self : ContinuousWavelet,
  omega : Double,
) -> (Double, Double) {
  ignore((self, omega))
  ...
}

///|
/// The frequency of the peak of |ψ̂|, in cycles per unit time; scale s at
/// sampling period dt then reads as frequency center/(s·dt).
pub fn ContinuousWavelet::center_frequency(self : ContinuousWavelet) -> Double {
  ignore(self)
  ...
}

///|
/// Where ψ is supported or, for wavelets of infinite support, the interval
/// outside which it is negligible.
pub fn ContinuousWavelet::support(self : ContinuousWavelet) -> (Double, Double) {
  ignore(self)
  ...
}

///|
/// Scale s ↔ frequency f = center_frequency / (s · sampling_period).
pub fn scale_to_frequency(
  wavelet : ContinuousWavelet,
  scale : Double,
  sampling_period~ : Double = 1.0,
) -> Double {
  ignore((wavelet, scale, sampling_period))
  ...
}

///|
pub fn frequency_to_scale(
  wavelet : ContinuousWavelet,
  frequency : Double,
  sampling_period~ : Double = 1.0,
) -> Double {
  ignore((wavelet, frequency, sampling_period))
  ...
}

///|
/// Geometrically spaced scales with `voices` per octave from `smallest` to
/// `largest` (MATLAB's voices per octave).
pub fn geometric_scales(
  smallest : Double,
  largest : Double,
  voices~ : Int32 = 10,
) -> FixedArray[Double] raise CwtError {
  ignore((smallest, largest, voices))
  ...
}

///|
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Method {
  /// Direct convolution with the sampled wavelet.
  Convolution
  /// Multiplication by ψ̂ in frequency, through gaato/fft.
  Fft
}

///|
/// How coefficients are normalised across scales. Libraries differ, so it
/// is explicit; `pywavelets` reproduces `pywt.cwt`.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Normalization {
  /// 1/s: a sinusoid gives the same peak magnitude at every scale (MATLAB).
  L1
  /// 1/√s: energy is preserved across scales (Torrence and Compo).
  L2
  /// PyWavelets' integrate-then-differentiate scheme, -√s·d/dt(x * ∫ψ).
  PyWavelets
}

///|
/// Scales × time of complex coefficients. The storage order is not part of
/// the API: read with `at`.
struct Scalogram {
  scales : FixedArray[Double]
  frequencies : FixedArray[Double]
  len : Int32
  data : FixedArray[Double]
}

///|
pub fn Scalogram::scales(self : Scalogram) -> ArrayView[Double] {
  self.scales[:]
}

///|
/// The frequency each scale reads as, in cycles per unit time.
pub fn Scalogram::frequencies(self : Scalogram) -> ArrayView[Double] {
  self.frequencies[:]
}

///|
/// Samples per scale.
pub fn Scalogram::length(self : Scalogram) -> Int32 {
  self.len
}

///|
pub fn Scalogram::at(
  self : Scalogram,
  scale_index : Int32,
  t : Int32,
) -> (Double, Double) {
  ignore((self, scale_index, t))
  ...
}

///|
/// The continuous wavelet transform of `x` at `scales`.
pub fn cwt(
  x : ArrayView[Double],
  scales : ArrayView[Double],
  wavelet : ContinuousWavelet,
  sampling_period~ : Double = 1.0,
  method~ : Method = Fft,
  normalization~ : Normalization = L2,
) -> Scalogram raise CwtError {
  ignore((x, scales, wavelet, sampling_period, method, normalization))
  ...
}

///|
/// `pywt.cwt`'s conventions exactly: PyWavelets normalisation, its
/// sampling of ψ at `precision`, and its method names.
pub fn cwt_pywavelets(
  x : ArrayView[Double],
  scales : ArrayView[Double],
  wavelet : ContinuousWavelet,
  sampling_period~ : Double = 1.0,
  method~ : Method = Convolution,
  precision~ : Int32 = 12,
) -> Scalogram raise CwtError {
  ignore((x, scales, wavelet, sampling_period, method, precision))
  ...
}

///|
/// The single-integral (Morlet) reconstruction from the real part over the
/// scales given, with the wavelet's admissibility constant; exact only in
/// the limit of dense scales over the whole band.
pub fn icwt(
  scalogram : Scalogram,
  wavelet : ContinuousWavelet,
) -> FixedArray[Double] raise CwtError {
  ignore((scalogram, wavelet))
  ...
}

///|
/// For each time, the largest scale whose wavelet stays inside the signal:
/// coefficients above it feel the edges.
pub fn cone_of_influence(
  wavelet : ContinuousWavelet,
  len : Int32,
  sampling_period~ : Double = 1.0,
) -> FixedArray[Double] {
  ignore((wavelet, len, sampling_period))
  ...
}
