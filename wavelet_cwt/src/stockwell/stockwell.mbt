///|
/// The Stockwell (S) transform: a short-time Fourier transform whose
/// Gaussian window narrows as 1/f, so it keeps absolute phase like the STFT
/// and resolves like a wavelet transform. Computed per frequency in the
/// Fourier domain through gaato/fft, O(n² log n) for all frequencies.
/// Failures are the module's `CwtError`.

///|
/// Frequencies × time of complex values. The storage order is not part of
/// the API: build one with `from_frequency_major`, read with `at`, write
/// with `set`, copy out with `to_frequency_major`.
struct StockwellSpectrum {
  /// Frequency indices k (k / (n·sampling_period) in cycles per unit time).
  frequencies : FixedArray[Int32]
  len : Int32
  /// Frequency-major interleaved values.
  data : FixedArray[Double]
}

///|
/// A spectrum from interleaved values frequency after frequency, each all
/// its samples, at the given frequency indices: nonnegative and
/// increasing. `istockwell` needs every index from 0 to len/2.
pub fn StockwellSpectrum::from_frequency_major(
  values : ArrayView[Double],
  frequencies~ : ArrayView[Int32],
) -> StockwellSpectrum raise @wavelet_cwt.CwtError {
  guard frequencies.length() >= 1 else {
    raise @wavelet_cwt.InvalidParameter(name="frequencies", reason="empty")
  }
  for i, k in frequencies {
    guard k >= 0 && (i == 0 || k > frequencies[i - 1]) else {
      raise @wavelet_cwt.InvalidParameter(
        name="frequencies",
        reason="not nonnegative and increasing at \{i}",
      )
    }
  }
  let width = 2 * frequencies.length()
  guard values.length() % width == 0 else {
    raise @wavelet_cwt.InvalidParameter(
      name="values",
      reason="\{values.length()} values are not whole samples of \{frequencies.length()} frequencies",
    )
  }
  {
    frequencies: FixedArray::from_iter(frequencies.iter()),
    len: values.length() / width,
    data: FixedArray::from_iter(values.iter()),
  }
}

///|
/// The frequency indices present.
pub fn StockwellSpectrum::frequencies(
  self : StockwellSpectrum,
) -> ArrayView[Int32] {
  self.frequencies[:]
}

///|
/// Samples per frequency.
pub fn StockwellSpectrum::length(self : StockwellSpectrum) -> Int32 {
  self.len
}

///|
fn StockwellSpectrum::index(
  self : StockwellSpectrum,
  i : Int32,
  t : Int32,
) -> Int32 {
  guard i >= 0 && i < self.frequencies.length() && t >= 0 && t < self.len else {
    abort(
      "StockwellSpectrum: (\{i}, \{t}) outside \{self.frequencies.length()} × \{self.len}",
    )
  }
  2 * (i * self.len + t)
}

///|
/// The value at the i-th frequency present and time t, as (re, im); aborts
/// outside the spectrum, as array indexing does.
pub fn StockwellSpectrum::at(
  self : StockwellSpectrum,
  i : Int32,
  t : Int32,
) -> (Double, Double) {
  let j = self.index(i, t)
  (self.data[j], self.data[j + 1])
}

///|
/// Replaces the value at the i-th frequency present and time t.
pub fn StockwellSpectrum::set(
  self : StockwellSpectrum,
  i : Int32,
  t : Int32,
  value : (Double, Double),
) -> Unit {
  let j = self.index(i, t)
  self.data[j] = value.0
  self.data[j + 1] = value.1
}

///|
/// The same values frequency after frequency, interleaved: what
/// `from_frequency_major` takes.
pub fn StockwellSpectrum::to_frequency_major(
  self : StockwellSpectrum,
) -> FixedArray[Double] {
  self.data.copy()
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
) -> StockwellSpectrum raise @wavelet_cwt.CwtError {
  ignore((x, min_freq, max_freq, gamma))
  ...
}

///|
/// The inverse from a spectrum over all nonnegative frequencies: summing
/// over time recovers the Fourier transform exactly.
pub fn istockwell(
  spectrum : StockwellSpectrum,
) -> FixedArray[Double] raise @wavelet_cwt.CwtError {
  ignore(spectrum)
  ...
}
