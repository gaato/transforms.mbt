///|
/// How the signal is extended at its ends when frames are centred. The
/// names describe the result and match `gaato/wavelet`'s `Mode`; numpy.pad's
/// (and so librosa's) names are given where they differ.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Padding {
  /// … 0 0 | x0 x1 … (numpy "constant")
  Zero
  /// … x0 x0 | x0 x1 …
  Edge
  /// … x1 x0 | x0 x1 … (half-sample)
  Symmetric
  /// … x2 x1 | x0 x1 … (whole-sample)
  Reflect
  /// … xn-1 | x0 x1 … (numpy "wrap")
  Periodic
}

///|
/// How frames are scaled after the transform.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Scaling {
  Unscaled
  /// Divide by Σw, so a sinusoid's amplitude reads directly (SciPy's
  /// `stft` default, ShortTimeFFT's 'magnitude').
  Magnitude
  /// Divide by √(fs·Σw²), so |X|² is a power spectral density.
  Psd(sample_rate~ : Double)
}

///|
/// Every convention of an STFT, explicit. The two presets build the
/// configurations that reproduce SciPy and librosa, and are tested against
/// them.
pub struct StftConfig {
  window : FixedArray[Double]
  hop : Int32
  /// At least the window's length; the window is centred in it.
  fft_len : Int32
  /// Pad by fft_len/2 at both ends so frame t is centred on sample t·hop.
  center : Bool
  padding : Padding
  /// Zero-pad the end so the last samples fill a whole frame.
  pad_end : Bool
  scaling : Scaling
  /// Real input keeps the fft_len/2 + 1 nonnegative frequencies.
  onesided : Bool
}

///|
pub fn StftConfig::new(
  window~ : FixedArray[Double],
  hop~ : Int32,
  fft_len? : Int32,
  center~ : Bool = false,
  padding~ : Padding = Zero,
  pad_end~ : Bool = false,
  scaling~ : Scaling = Unscaled,
  onesided~ : Bool = true,
) -> StftConfig raise @fft.FftError {
  ignore((window, hop, fft_len, center, padding, pad_end, scaling, onesided))
  ...
}

///|
/// `scipy.signal.stft`'s conventions: a periodic Hann window of
/// `segment` samples, `overlap` = segment/2, zero padding at both ends and
/// at the end, magnitude scaling.
pub fn StftConfig::scipy(
  segment~ : Int32 = 256,
  overlap? : Int32,
  fft_len? : Int32,
  window? : FixedArray[Double],
) -> StftConfig raise @fft.FftError {
  ignore((segment, overlap, fft_len, window))
  ...
}

///|
/// `librosa.stft`'s conventions: fft_len 2048, hop fft_len/4, a periodic
/// Hann window of `win_len` centred in the frame, centred frames with
/// constant (zero) padding, no scaling.
pub fn StftConfig::librosa(
  fft_len~ : Int32 = 2048,
  hop? : Int32,
  win_len? : Int32,
  window? : FixedArray[Double],
  padding~ : Padding = Zero,
) -> StftConfig raise @fft.FftError {
  ignore((fft_len, hop, win_len, window, padding))
  ...
}

///|
/// Frames × frequency bins of complex values. The storage order is not
/// part of the API: read with `at`, or copy out with `to_bin_major`.
struct Spectrogram {
  frames : Int32
  bins : Int32
  data : FixedArray[Double]
}

///|
pub fn Spectrogram::frames(self : Spectrogram) -> Int32 {
  self.frames
}

///|
pub fn Spectrogram::bins(self : Spectrogram) -> Int32 {
  self.bins
}

///|
pub fn Spectrogram::at(
  self : Spectrogram,
  frame : Int32,
  bin : Int32,
) -> (Double, Double) {
  ignore((self, frame, bin))
  ...
}

///|
/// The same values bin-major, the layout of SciPy's and librosa's arrays.
pub fn Spectrogram::to_bin_major(self : Spectrogram) -> FixedArray[Double] {
  ignore(self)
  ...
}

///|
/// The STFT of real samples.
pub fn stft(
  x : ArrayView[Double],
  config : StftConfig,
) -> Spectrogram raise @fft.FftError {
  ignore((x, config))
  ...
}

///|
/// The STFT of interleaved complex samples (two-sided whatever `onesided`
/// says).
pub fn stft_complex(
  x : ArrayView[Double],
  config : StftConfig,
) -> Spectrogram raise @fft.FftError {
  ignore((x, config))
  ...
}

///|
/// The least-squares inverse by weighted overlap-add. Raises `NolaViolated`
/// when the window and hop cannot recover the signal. `length` trims or
/// pads the result.
pub fn istft(
  spectrogram : Spectrogram,
  config : StftConfig,
  length? : Int32,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((spectrogram, config, length))
  ...
}

///|
/// An STFT over samples that arrive in pieces, with the contract of the
/// codecs' `step`: the output receives whole frames of 2·bins values.
struct StftStream {
  config : StftConfig
  plan : @fft.RealPlan
  pending : FixedArray[Double]
  mut consumed : Int32
  mut produced : Int32
}

///|
pub fn StftStream::new(config : StftConfig) -> StftStream raise @fft.FftError {
  ignore(config)
  ...
}

///|
pub fn StftStream::step(
  self : StftStream,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  ignore((self, input, output, end))
  ...
}

///|
pub fn StftStream::last_consumed(self : StftStream) -> Int32 {
  self.consumed
}

///|
pub fn StftStream::last_produced(self : StftStream) -> Int32 {
  self.produced
}

///|
/// Forgets all input, ready for a new stream with the same plan.
pub fn StftStream::reset(self : StftStream) -> Unit {
  self.pending.fill(0.0)
  self.consumed = 0
  self.produced = 0
}

///|
/// The inverse STFT over frames that arrive in pieces: input is whole
/// frames, output is samples.
struct IstftStream {
  config : StftConfig
  plan : @fft.RealPlan
  overlap : FixedArray[Double]
  mut consumed : Int32
  mut produced : Int32
}

///|
pub fn IstftStream::new(config : StftConfig) -> IstftStream raise @fft.FftError {
  ignore(config)
  ...
}

///|
pub fn IstftStream::step(
  self : IstftStream,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  ignore((self, input, output, end))
  ...
}

///|
pub fn IstftStream::last_consumed(self : IstftStream) -> Int32 {
  self.consumed
}

///|
pub fn IstftStream::last_produced(self : IstftStream) -> Int32 {
  self.produced
}

///|
/// Forgets all input, ready for a new stream with the same plan.
pub fn IstftStream::reset(self : IstftStream) -> Unit {
  self.overlap.fill(0.0)
  self.consumed = 0
  self.produced = 0
}
