///|
/// Which part of the full convolution to return, as in SciPy.
#derive(Eq, Debug)
pub(all) enum Mode {
  /// All len(a) + len(b) - 1 values.
  Full
  /// The centre, len(a) values.
  Same
  /// Only values that need no zero padding.
  Valid
}

///|
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Method {
  /// Direct below a size measured as the crossover, FFT above.
  Auto
  Direct
  Fft
}

///|
/// The convolution of two real sequences.
pub fn convolve(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((a, b, mode, method))
  ...
}

///|
/// The cross-correlation Σ a[j + k] b[j], as `scipy.signal.correlate`.
pub fn correlate(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((a, b, mode, method))
  ...
}

///|
/// The convolution of two interleaved complex sequences.
pub fn convolve_complex(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((a, b, mode, method))
  ...
}

///|
/// The cross-correlation of interleaved complex sequences, conjugating `b`.
pub fn correlate_complex(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  ignore((a, b, mode, method))
  ...
}

///|
/// The N-dimensional convolution of row-major real arrays, by FFT, as
/// `scipy.signal.fftconvolve`; returns the values and their shape.
pub fn convolve_n(
  a : ArrayView[Double],
  a_shape : ArrayView[Int32],
  b : ArrayView[Double],
  b_shape : ArrayView[Int32],
  mode~ : Mode = Full,
) -> (FixedArray[Double], FixedArray[Int32]) raise @fft.FftError {
  ignore((a, a_shape, b, b_shape, mode))
  ...
}

///|
/// Streaming convolution with a fixed kernel by overlap-add, with the
/// contract of the codecs' `step`. Output lags input by nothing: each input
/// block yields its samples of the full convolution, and `end` flushes the
/// tail of len(kernel) - 1.
struct OverlapAdd {
  kernel_spectrum : FixedArray[Double]
  kernel_len : Int32
  block : Int32
  plan : @fft.RealPlan
  tail : FixedArray[Double]
  mut consumed : Int32
  mut produced : Int32
}

///|
/// `block` defaults to a fast length a few times the kernel's.
pub fn OverlapAdd::new(
  kernel : ArrayView[Double],
  block? : Int32,
) -> OverlapAdd raise @fft.FftError {
  ignore((kernel, block))
  ...
}

///|
pub fn OverlapAdd::step(
  self : OverlapAdd,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  ignore((self, input, output, end))
  ...
}

///|
pub fn OverlapAdd::last_consumed(self : OverlapAdd) -> Int32 {
  self.consumed
}

///|
pub fn OverlapAdd::last_produced(self : OverlapAdd) -> Int32 {
  self.produced
}

///|
/// Forgets all input, ready for a new stream with the same plan.
pub fn OverlapAdd::reset(self : OverlapAdd) -> Unit {
  self.tail.fill(0.0)
  self.consumed = 0
  self.produced = 0
}

///|
/// Streaming convolution with a fixed kernel by overlap-save: the same
/// output as `OverlapAdd`, keeping input history instead of an output tail.
struct OverlapSave {
  kernel_spectrum : FixedArray[Double]
  kernel_len : Int32
  block : Int32
  plan : @fft.RealPlan
  history : FixedArray[Double]
  mut consumed : Int32
  mut produced : Int32
}

///|
pub fn OverlapSave::new(
  kernel : ArrayView[Double],
  block? : Int32,
) -> OverlapSave raise @fft.FftError {
  ignore((kernel, block))
  ...
}

///|
pub fn OverlapSave::step(
  self : OverlapSave,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  ignore((self, input, output, end))
  ...
}

///|
pub fn OverlapSave::last_consumed(self : OverlapSave) -> Int32 {
  self.consumed
}

///|
pub fn OverlapSave::last_produced(self : OverlapSave) -> Int32 {
  self.produced
}

///|
/// Forgets all input, ready for a new stream with the same plan.
pub fn OverlapSave::reset(self : OverlapSave) -> Unit {
  self.history.fill(0.0)
  self.consumed = 0
  self.produced = 0
}
