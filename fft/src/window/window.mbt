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
}

///|
/// The window of `len` ≥ 1 points with the given symmetry, as SciPy's
/// `get_window` (periodic) or the window function itself (symmetric).
pub fn make(
  window : Window,
  len : Int32,
  symmetry : Symmetry,
) -> FixedArray[Double] raise @fft.FftError {
  guard len >= 1 else { raise @fft.InvalidLength(len) }
  check_parameters(window)
  // SciPy returns [1] for one point before extending a periodic window.
  if len == 1 {
    return [1.0]
  }
  match symmetry {
    Symmetric => symmetric(window, len)
    Periodic => {
      let w = symmetric(window, len + 1)
      FixedArray::makei(len, i => w[i])
    }
  }
}

///|
/// One period of Σ_k w(j - k·hop), or of Σ_k w(j - k·hop)² with
/// `squared`: what overlap-adding the window at this hop produces.
pub fn overlap_sum(
  window : ArrayView[Double],
  hop : Int32,
  squared~ : Bool = false,
) -> FixedArray[Double] raise @fft.FftError {
  guard hop >= 1 else {
    raise @fft.InvalidParameter(name="hop", reason="below 1: \{hop}")
  }
  let out = FixedArray::make(hop, 0.0)
  for i, w in window {
    out[i % hop] = out[i % hop] + (if squared { w * w } else { w })
  }
  out
}

///|
/// The largest relative deviation of `overlap_sum` from its mean: zero (to
/// rounding) when the window is COLA at this hop.
pub fn cola_error(
  window : ArrayView[Double],
  hop : Int32,
) -> Double raise @fft.FftError {
  let sums = overlap_sum(window, hop)
  let mut mean = 0.0
  for v in sums {
    mean = mean + v
  }
  mean = mean / sums.length().to_double()
  guard mean != 0.0 else { return 1.0 / 0.0 }
  let mut worst = 0.0
  for v in sums {
    let d = ((v - mean) / mean).abs()
    if d > worst {
      worst = d
    }
  }
  worst
}

///|
/// Every window's parameters, checked before any length is looked at, so
/// a bad parameter raises at every length (SciPy's one-point shortcut
/// would otherwise hide it).
fn check_parameters(window : Window) -> Unit raise @fft.FftError {
  match window {
    Kaiser(beta~) =>
      if !(beta.abs() <= 700.0) {
        raise @fft.InvalidParameter(
          name="window",
          reason="Kaiser beta \{beta} not within ±700",
        )
      }
    // At most 0 and at least 1 are SciPy's rectangular and Hann windows.
    Tukey(alpha~) =>
      if alpha != alpha {
        raise @fft.InvalidParameter(name="window", reason="Tukey alpha is NaN")
      }
    Gaussian(std~) =>
      if !(std > 0.0) {
        raise @fft.InvalidParameter(
          name="window",
          reason="Gaussian std \{std} not positive",
        )
      }
    _ => ()
  }
}

///|
/// The symmetric window of length m ≥ 1, as SciPy defines it; the
/// parameters are already checked.
fn symmetric(window : Window, m : Int32) -> FixedArray[Double] {
  if m == 1 {
    return [1.0]
  }
  match window {
    Rectangular => FixedArray::make(m, 1.0)
    Hann => cosine_sum([0.5, 0.5], m)
    Hamming => cosine_sum([0.54, 0.46], m)
    Blackman => cosine_sum([0.42, 0.5, 0.08], m)
    BlackmanHarris => cosine_sum([0.35875, 0.48829, 0.14128, 0.01168], m)
    FlatTop =>
      cosine_sum(
        [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368],
        m,
      )
    Bartlett => {
      let d = (m - 1).to_double()
      FixedArray::makei(m, n => {
        let x = 2.0 * n.to_double() / d
        if 2 * n <= m - 1 {
          x
        } else {
          2.0 - x
        }
      })
    }
    Cosine =>
      FixedArray::makei(m, n => {
        let (_, s) = @kernel.cospi_sinpi(
          (2 * n + 1).to_int64(),
          (2 * m).to_int64(),
        )
        s
      })
    Kaiser(beta~) => {
      let alpha = (m - 1).to_double() / 2.0
      let denominator = bessel_i0(beta)
      FixedArray::makei(m, n => {
        let r = (n.to_double() - alpha) / alpha
        bessel_i0(beta * (1.0 - r * r).sqrt()) / denominator
      })
    }
    Tukey(alpha~) => {
      if alpha <= 0.0 {
        return FixedArray::make(m, 1.0)
      }
      if alpha >= 1.0 {
        return cosine_sum([0.5, 0.5], m)
      }
      let d = (m - 1).to_double()
      let width = (alpha * d / 2.0).floor().to_int()
      FixedArray::makei(m, n => {
        let x = n.to_double()
        if n <= width {
          let (c, _) = @kernel.cospi_sinpi_real(-1.0 + 2.0 * x / alpha / d)
          0.5 * (1.0 + c)
        } else if n < m - width - 1 {
          1.0
        } else {
          let (c, _) = @kernel.cospi_sinpi_real(
            -2.0 / alpha + 1.0 + 2.0 * x / alpha / d,
          )
          0.5 * (1.0 + c)
        }
      })
    }
    Gaussian(std~) => {
      let centre = (m - 1).to_double() / 2.0
      FixedArray::makei(m, n => {
        let x = n.to_double() - centre
        @kernel.exp(-(x * x) / (2.0 * std * std))
      })
    }
  }
}

///|
/// Σ a_k (-1)^k cos(2πkn/(m-1)): SciPy's `general_cosine` on its grid
/// from -π to π.
fn cosine_sum(a : FixedArray[Double], m : Int32) -> FixedArray[Double] {
  FixedArray::makei(m, n => {
    let mut w = a[0]
    for k in 1..<a.length() {
      let (c, _) = @kernel.cospi_sinpi(
        (2 * k * n).to_int64(),
        (m - 1).to_int64(),
      )
      w = if k % 2 == 1 { w - a[k] * c } else { w + a[k] * c }
    }
    w
  })
}

///|
/// The modified Bessel function I0 by its power series, all terms
/// positive; |x| ≤ 700.
fn bessel_i0(x : Double) -> Double {
  let q = x * x / 4.0
  let mut term = 1.0
  let mut sum = 1.0
  let mut k = 1
  while term > sum * 1.0e-17 {
    term = term * q / (k * k).to_double()
    sum = sum + term
    k = k + 1
  }
  sum
}
