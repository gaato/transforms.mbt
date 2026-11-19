///|
/// The order of the nodes of one level.
#derive(Eq, Debug)
pub(all) enum Order {
  /// By path, "aa", "ad", "da", "dd".
  Natural
  /// By frequency band (Gray-code order), lowest first.
  Frequency
}

///|
/// A wavelet packet tree over a signal (`pywt.WaveletPacket`): every node
/// splits into approximation "a" and detail "d", to `max_level`. Nodes are
/// computed on demand and cached.
struct WaveletPacket {
  wavelet : @wavelet.Wavelet
  mode : @wavelet.Mode
  max_level : Int32
  nodes : Map[String, FixedArray[Double]]
  signal_len : Int32
}

///|
/// The tree over `x`, to `max_level` (the deepest useful level when
/// omitted).
pub fn WaveletPacket::new(
  x : ArrayView[Double],
  wavelet : @wavelet.Wavelet,
  mode~ : @wavelet.Mode = Symmetric,
  max_level? : Int32,
) -> WaveletPacket raise @wavelet.WaveletError {
  ignore((x, wavelet, mode, max_level))
  ...
}

///|
/// The deepest level of the tree.
pub fn WaveletPacket::max_level(self : WaveletPacket) -> Int32 {
  self.max_level
}

///|
/// The coefficients at a path of "a" and "d", "" being the signal.
pub fn WaveletPacket::get(
  self : WaveletPacket,
  path : String,
) -> FixedArray[Double] raise @wavelet.WaveletError {
  ignore((self, path))
  ...
}

///|
/// Replaces a node's coefficients; its descendants are dropped.
pub fn WaveletPacket::set(
  self : WaveletPacket,
  path : String,
  coefficients : ArrayView[Double],
) -> Unit raise @wavelet.WaveletError {
  ignore((self, path, coefficients))
  ...
}

///|
/// The paths of one level.
pub fn WaveletPacket::paths(
  self : WaveletPacket,
  level : Int32,
  order~ : Order = Natural,
) -> Array[String] raise @wavelet.WaveletError {
  ignore((self, level, order))
  ...
}

///|
/// The signal rebuilt from the deepest nodes present.
pub fn WaveletPacket::reconstruct(
  self : WaveletPacket,
) -> FixedArray[Double] raise @wavelet.WaveletError {
  ignore(self)
  ...
}
