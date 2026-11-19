///|
/// How coefficients below a threshold are shrunk (`pywt.threshold`).
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Thresholding {
  /// x (1 - value/|x|) where |x| ≥ value, shrinking towards 0.
  Soft
  /// x where |x| ≥ value.
  Hard
  /// x (1 - value²/x²) where |x| ≥ value (non-negative garrote).
  Garrote
  /// Keep values at or above the threshold, replace the rest.
  Greater
  /// Keep values at or below the threshold, replace the rest.
  Less
}

///|
/// Thresholds `x` at `value`; replaced values become `substitute`. Choosing
/// the threshold (VisuShrink, SURE, BayesShrink) needs a noise estimate and
/// belongs to statistics. A NaN is kept as it is, as in PyWavelets, except
/// that `Soft` and `Garrote` give 0 for a 0 even at threshold 0, where
/// PyWavelets divides 0 by 0.
pub fn threshold(
  x : ArrayView[Double],
  value : Double,
  mode : Thresholding,
  substitute~ : Double = 0.0,
) -> FixedArray[Double] {
  FixedArray::makei(x.length(), i => {
    let v = x[i]
    let magnitude = v.abs()
    match mode {
      // As PyWavelets: x · max(1 - ratio, 0), so a negative value under
      // the threshold becomes -0 unless a substitute is given.
      Soft | Garrote =>
        if magnitude < value && substitute != 0.0 {
          substitute
        } else if v == 0.0 {
          v
        } else {
          let ratio = if mode == Soft {
            value / magnitude
          } else {
            value * value / (magnitude * magnitude)
          }
          let factor = 1.0 - ratio
          v * (if factor > 0.0 { factor } else { 0.0 })
        }
      Hard => if magnitude < value { substitute } else { v }
      Greater => if v < value { substitute } else { v }
      Less => if v > value { substitute } else { v }
    }
  })
}
