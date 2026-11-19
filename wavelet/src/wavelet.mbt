///|
/// Every error of this module, raised when a call starts. The constructor
/// and its numeric fields are the contract to branch on; a `reason` is for
/// people and may change.
#non_exhaustive
#derive(Debug)
pub(all) suberror WaveletError {
  /// A name PyWavelets does not know, or an order outside a family.
  UnknownWavelet(String)
  /// A decomposition level outside 0 ..= max.
  InvalidLevel(level~ : Int32, max~ : Int32)
  /// A signal or filter length the transform cannot take.
  InvalidLength(Int32)
  /// An argument outside its domain; `name` is the argument's name in the
  /// function's signature.
  InvalidParameter(name~ : String, reason~ : String)
  /// An axis outside 0 ..< dims.
  InvalidAxis(axis~ : Int32, dims~ : Int32)
  /// A dimension of a shape below 1.
  InvalidDimension(axis~ : Int32, size~ : Int32)
  /// A number of values (a grid's data, a band of coefficients) that is not
  /// what the shape or the other inputs need.
  ShapeMismatch(expected~ : Int32, got~ : Int32)
}

///|
/// The discrete families of PyWavelets, with their orders.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Family {
  Haar
  /// db1 … db38
  Daubechies(Int32)
  /// sym2 … sym20
  Symlet(Int32)
  /// coif1 … coif17
  Coiflet(Int32)
  /// biorNr.Nd: reconstruction order, decomposition order
  Biorthogonal(Int32, Int32)
  /// rbioNr.Nd: bior with the filter pairs swapped
  ReverseBiorthogonal(Int32, Int32)
  /// dmey
  DiscreteMeyer
  /// Filters given by the caller.
  Custom
}

///|
/// How symmetric a wavelet's filters are, as PyWavelets reports it.
#derive(Eq, Debug)
pub(all) enum Symmetry {
  Asymmetric
  NearSymmetric
  Symmetric
}

///|
/// A discrete wavelet: its four filters and their properties, as
/// `pywt.Wavelet`.
pub struct Wavelet {
  name : String
  family : Family
  dec_lo : FixedArray[Double]
  dec_hi : FixedArray[Double]
  rec_lo : FixedArray[Double]
  rec_hi : FixedArray[Double]
  orthogonal : Bool
  biorthogonal : Bool
  symmetry : Symmetry
  vanishing_moments_psi : Int32?
  vanishing_moments_phi : Int32?
}

///|
/// The wavelet of a family and order.
pub fn Wavelet::new(family : Family) -> Wavelet raise WaveletError {
  ignore(family)
  ...
}

///|
/// By PyWavelets' name: "haar", "db4", "sym8", "coif3", "bior4.4",
/// "rbio2.2", "dmey".
pub fn Wavelet::named(name : String) -> Wavelet raise WaveletError {
  ignore(name)
  ...
}

///|
/// A wavelet from four filters; checks perfect reconstruction and
/// reports orthogonality.
pub fn Wavelet::from_filters(
  dec_lo~ : ArrayView[Double],
  dec_hi~ : ArrayView[Double],
  rec_lo~ : ArrayView[Double],
  rec_hi~ : ArrayView[Double],
  name~ : String = "custom",
) -> Wavelet raise WaveletError {
  ignore((dec_lo, dec_hi, rec_lo, rec_hi, name))
  ...
}

///|
/// The orthogonal wavelet whose scaling filter is `rec_lo`, the other three
/// filters following by the quadrature-mirror relations
/// (`pywt.orthogonal_filter_bank`).
pub fn Wavelet::orthogonal(
  rec_lo : ArrayView[Double],
) -> Wavelet raise WaveletError {
  ignore(rec_lo)
  ...
}

///|
/// Approximations of the scaling function φ and wavelet ψ by the cascade
/// algorithm at `level` (2^level points per unit), with their grid. For a
/// biorthogonal wavelet the decomposition and reconstruction pairs differ;
/// `reconstruction` picks which.
pub fn Wavelet::wavefun(
  self : Wavelet,
  level~ : Int32 = 8,
  reconstruction~ : Bool = false,
) -> (FixedArray[Double], FixedArray[Double], FixedArray[Double]) {
  ignore((self, level, reconstruction))
  ...
}

///|
/// How a signal is extended past its ends. Names describe the result and
/// are the same in every module of this repository; PyWavelets' and
/// numpy.pad's names are given where they differ.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Mode {
  /// … 0 0 | x0 x1 … xn-1 | 0 0 … (pywt "zero")
  Zero
  /// … x0 x0 | x0 … xn-1 | xn-1 xn-1 … (pywt "constant", numpy "edge")
  Edge
  /// … x1 x0 | x0 x1 … (half-sample, pywt and numpy "symmetric")
  Symmetric
  /// … x2 x1 | x0 x1 … (whole-sample, pywt and numpy "reflect")
  Reflect
  /// … xn-2 xn-1 | x0 x1 … (pywt "periodic", numpy "wrap")
  Periodic
  /// Linear extrapolation from the first and last two values (pywt "smooth").
  Smooth
  /// … -x1 -x0 | x0 x1 … (pywt "antisymmetric")
  Antisymmetric
  /// … 2x0-x2 2x0-x1 | x0 x1 … (pywt "antireflect")
  Antireflect
  /// Periodic, and coefficients cut to ⌈n/2⌉ so the transform is
  /// orthogonal for orthogonal wavelets (pywt "periodization").
  Periodization
}

///|
/// One level of the DWT: approximation and detail coefficients, each of
/// `dwt_coeff_len` values.
pub fn dwt(
  x : ArrayView[Double],
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
) -> (FixedArray[Double], FixedArray[Double]) raise WaveletError {
  ignore((x, wavelet, mode))
  ...
}

///|
/// The inverse of one level. Either part may be missing, standing for
/// zeros.
pub fn idwt(
  approx : ArrayView[Double]?,
  detail : ArrayView[Double]?,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
) -> FixedArray[Double] raise WaveletError {
  ignore((approx, detail, wavelet, mode))
  ...
}

///|
/// A multilevel decomposition in PyWavelets' order: the coarsest
/// approximation, then details from coarsest to finest. Callers may build
/// one (to threshold or replace bands before `waverec`); whether the band
/// lengths fit depends on the wavelet and mode, so `waverec` checks them.
pub(all) struct Decomposition {
  approx : FixedArray[Double]
  details : Array[FixedArray[Double]]
  /// Length of the signal, for reconstruction to the same length.
  signal_len : Int32
}

///|
/// The decomposition to `level` (the maximum useful level when omitted).
pub fn wavedec(
  x : ArrayView[Double],
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  level? : Int32,
) -> Decomposition raise WaveletError {
  ignore((x, wavelet, mode, level))
  ...
}

///|
/// The signal a decomposition came from (`pywt.waverec`), cut to its
/// original length.
pub fn waverec(
  decomposition : Decomposition,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
) -> FixedArray[Double] raise WaveletError {
  ignore((decomposition, wavelet, mode))
  ...
}

///|
/// The deepest level at which the filter still fits the coefficients
/// (`pywt.dwt_max_level`).
pub fn dwt_max_level(signal_len : Int32, filter_len : Int32) -> Int32 {
  ignore((signal_len, filter_len))
  ...
}

///|
/// Coefficients per band after one level (`pywt.dwt_coeff_len`).
pub fn dwt_coeff_len(
  signal_len : Int32,
  filter_len : Int32,
  mode : Mode,
) -> Int32 {
  ignore((signal_len, filter_len, mode))
  ...
}

///|
/// Which filter produced a band: the low-pass approximation or the
/// high-pass detail.
#derive(Eq, Debug)
pub(all) enum Part {
  Approx
  Detail
}

///|
/// The contribution of one band of coefficients, `level` levels up, to the
/// signal (`pywt.upcoef`); `take` keeps that many central values.
pub fn upcoef(
  part : Part,
  coefficients : ArrayView[Double],
  wavelet : Wavelet,
  level~ : Int32 = 1,
  take? : Int32,
) -> FixedArray[Double] raise WaveletError {
  ignore((part, coefficients, wavelet, level, take))
  ...
}

///|
/// One level of the stationary (undecimated) transform. Callers may build
/// one; `iswt` checks that the lengths agree.
pub(all) struct SwtLevel {
  approx : FixedArray[Double]
  detail : FixedArray[Double]
}

///|
/// The stationary wavelet transform, coarsest level first (`pywt.swt`).
/// The signal length must be a multiple of 2^level. With `norm`, the
/// filters are scaled so the transform is a tight frame and energy splits
/// across bands; `trim_approx` keeps only the coarsest approximation.
pub fn swt(
  x : ArrayView[Double],
  wavelet : Wavelet,
  level? : Int32,
  start_level~ : Int32 = 0,
  trim_approx~ : Bool = false,
  norm~ : Bool = false,
) -> Array[SwtLevel] raise WaveletError {
  ignore((x, wavelet, level, start_level, trim_approx, norm))
  ...
}

///|
/// The inverse of `swt` (`pywt.iswt`), with the same `norm`.
pub fn iswt(
  levels : ArrayView[SwtLevel],
  wavelet : Wavelet,
  norm~ : Bool = false,
) -> FixedArray[Double] raise WaveletError {
  ignore((levels, wavelet, norm))
  ...
}

///|
/// Which transform a multiresolution analysis rests on: the stationary
/// one (shift-invariant) or the decimated one.
#derive(Eq, Debug)
pub(all) enum MraTransform {
  Swt
  Dwt
}

///|
/// The multiresolution analysis: components, coarsest approximation first,
/// that add up to the signal (`pywt.mra`).
pub fn mra(
  x : ArrayView[Double],
  wavelet : Wavelet,
  level? : Int32,
  transform~ : MraTransform = Swt,
  mode~ : Mode = Periodization,
) -> Array[FixedArray[Double]] raise WaveletError {
  ignore((x, wavelet, level, transform, mode))
  ...
}

///|
/// The sum of the components.
pub fn imra(components : ArrayView[FixedArray[Double]]) -> FixedArray[Double] {
  ignore(components)
  ...
}

///|
/// A row-major N-dimensional array, with the field names of `gaato/fft`'s
/// `Grid` (this module does not depend on that one). Built with
/// `Grid::new`, so its data always fills its shape.
#derive(Eq, Debug)
pub struct Grid {
  shape : FixedArray[Int32]
  data : FixedArray[Double]
}

///|
/// Copies `data` into a grid of `shape`: at least one dimension, each at
/// least 1, and exactly one value per cell.
pub fn Grid::new(
  shape : ArrayView[Int32],
  data : ArrayView[Double],
) -> Grid raise WaveletError {
  guard shape.length() >= 1 else {
    raise InvalidParameter(name="shape", reason="no dimensions")
  }
  let mut cells = 1
  for i, d in shape {
    guard d >= 1 else { raise InvalidDimension(axis=i, size=d) }
    cells = cells * d
  }
  guard data.length() == cells else {
    raise ShapeMismatch(expected=cells, got=data.length())
  }
  {
    shape: FixedArray::from_iter(shape.iter()),
    data: FixedArray::from_iter(data.iter()),
  }
}

///|
/// One subband of an N-D level: which filter ran along each transformed
/// axis (PyWavelets' key "ad" is [Approx, Detail]) and its coefficients.
/// Callers may build one; `idwtn` checks that the subbands fit together.
pub(all) struct Subband {
  key : FixedArray[Part]
  coefficients : Grid
}

///|
/// One level over `axes` (all when omitted): the 2^d subbands, the all-
/// approximation band first (`pywt.dwtn`).
pub fn dwtn(
  x : Grid,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  axes? : ArrayView[Int32],
) -> Array[Subband] raise WaveletError {
  ignore((x, wavelet, mode, axes))
  ...
}

///|
/// The inverse of `dwtn` (`pywt.idwtn`).
pub fn idwtn(
  subbands : ArrayView[Subband],
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  axes? : ArrayView[Int32],
) -> Grid raise WaveletError {
  ignore((subbands, wavelet, mode, axes))
  ...
}

///|
/// A multilevel N-D decomposition: the coarsest approximation and, per
/// level from coarsest to finest, the 2^d - 1 detail subbands. Callers may
/// build one; `waverecn` checks that the subbands fit together.
pub(all) struct NdDecomposition {
  approx : Grid
  details : Array[Array[Subband]]
  signal_shape : FixedArray[Int32]
}

///|
/// The multilevel N-D decomposition to `level` (`pywt.wavedecn`), the
/// maximum useful level when omitted.
pub fn wavedecn(
  x : Grid,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  level? : Int32,
  axes? : ArrayView[Int32],
) -> NdDecomposition raise WaveletError {
  ignore((x, wavelet, mode, level, axes))
  ...
}

///|
/// The grid a decomposition came from (`pywt.waverecn`).
pub fn waverecn(
  decomposition : NdDecomposition,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  axes? : ArrayView[Int32],
) -> Grid raise WaveletError {
  ignore((decomposition, wavelet, mode, axes))
  ...
}

///|
/// How coefficients below a threshold are shrunk (`pywt.threshold`).
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Thresholding {
  Soft
  Hard
  Garrote
  /// Keep values at or above the threshold, replace the rest.
  Greater
  /// Keep values at or below the threshold, replace the rest.
  Less
}

///|
/// Thresholds `x` at `value`; replaced values become `substitute`. Choosing
/// the threshold (VisuShrink, SURE, BayesShrink) needs a noise estimate and
/// belongs to statistics.
pub fn threshold(
  x : ArrayView[Double],
  value : Double,
  mode : Thresholding,
  substitute~ : Double = 0.0,
) -> FixedArray[Double] {
  ignore((x, value, mode, substitute))
  ...
}
