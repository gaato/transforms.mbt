///|
/// One level of the stationary (undecimated) transform. Callers may build
/// one; `iswt` checks that the lengths agree.
pub(all) struct SwtLevel {
  approx : FixedArray[Double]
  detail : FixedArray[Double]
}

///|
/// The stationary wavelet transform (`pywt.swt`), coarsest level first,
/// with periodic extension. Levels `start_level + 1` ..= `start_level +
/// level` are computed; the signal length must be a multiple of
/// 2^(start_level + level). `level` defaults to the most the length allows.
/// With `norm`, the filters are scaled by 1/√2 so that, for an orthogonal
/// wavelet, the transform is a tight frame and energy splits across bands.
///
/// PyWavelets' `trim_approx` is not offered: every level keeps its
/// approximation, and dropping the ones not needed is the caller's choice.
pub fn swt(
  x : ArrayView[Double],
  wavelet : Wavelet,
  level? : Int32,
  start_level~ : Int32 = 0,
  norm~ : Bool = false,
) -> Array[SwtLevel] raise WaveletError {
  let n = x.length()
  guard n >= 2 && n % 2 == 0 else { raise InvalidLength(n) }
  let max = swt_max_level(n)
  guard start_level >= 0 && start_level < max else {
    raise InvalidParameter(
      name="start_level",
      reason="outside 0 ..< \{max} for this length",
    )
  }
  let level = match level {
    None => max - start_level
    Some(l) => {
      guard l >= 1 && start_level + l <= max else {
        raise InvalidLevel(level=l, max=max - start_level)
      }
      l
    }
  }
  let scale = if norm { 1.0 / sqrt2 } else { 1.0 }
  let lo = scaled(wavelet.dec_lo, scale)
  let hi = scaled(wavelet.dec_hi, scale)
  let out : Array[SwtLevel] = []
  let mut data = FixedArray::from_iter(x.iter())
  for i in (start_level + 1)..<=(start_level + level) {
    let detail = swt_pass(data, hi, i)
    let approx = swt_pass(data, lo, i)
    out.push(SwtLevel::{ approx, detail, })
    data = approx
  }
  out.rev_in_place()
  out
}

///|
/// The inverse of `swt` (`pywt.iswt`), with the same `norm`. It reads the
/// approximation of the first (coarsest) level and the detail of every
/// level, all of one length, a multiple of 2^levels; it assumes
/// `start_level` 0, as PyWavelets does.
pub fn iswt(
  levels : ArrayView[SwtLevel],
  wavelet : Wavelet,
  norm~ : Bool = false,
) -> FixedArray[Double] raise WaveletError {
  guard levels.length() >= 1 else {
    raise InvalidParameter(name="levels", reason="no levels")
  }
  let n = levels[0].approx.length()
  for level in levels {
    guard level.detail.length() == n else {
      raise ShapeMismatch(expected=n, got=level.detail.length())
    }
  }
  let count = levels.length()
  guard n >= 1 && count < 31 && n % (1 << count) == 0 else {
    raise InvalidLength(n)
  }
  let scale = if norm { sqrt2 } else { 1.0 }
  let lo = scaled(wavelet.rec_lo, scale)
  let hi = scaled(wavelet.rec_hi, scale)
  let output = levels[0].approx.copy()
  for j = count; j >= 1; j = j - 1 {
    let step = 1 << (j - 1)
    let detail = levels[count - j].detail
    let size = n / step
    let a = FixedArray::make(size / 2, 0.0)
    let d = FixedArray::make(size / 2, 0.0)
    for first in 0..<step {
      // Indices first, first + step, …: the even ones and the odd ones,
      // each through one level of the periodized inverse.
      for k in 0..<(size / 2) {
        a[k] = output[first + 2 * k * step]
        d[k] = detail[first + 2 * k * step]
      }
      let x1 = reconstruct(Some(a[:]), Some(d[:]), lo, hi, Periodization)
      for k in 0..<(size / 2) {
        a[k] = output[first + (2 * k + 1) * step]
        d[k] = detail[first + (2 * k + 1) * step]
      }
      let x2 = reconstruct(Some(a[:]), Some(d[:]), lo, hi, Periodization)
      for k in 0..<size {
        let rolled = x2[if k == 0 { size - 1 } else { k - 1 }]
        output[first + k * step] = (x1[k] + rolled) / 2.0
      }
    }
  }
  output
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
/// The multiresolution analysis (`pywt.mra`): components, the coarsest
/// approximation first and then the details from coarsest to finest, each
/// as long as the signal, that add up to it. `Swt` takes only
/// `Periodization` and the normalized transform; `Dwt` takes any mode.
pub fn mra(
  x : ArrayView[Double],
  wavelet : Wavelet,
  level? : Int32,
  transform~ : MraTransform = Swt,
  mode~ : Mode = Periodization,
) -> Array[FixedArray[Double]] raise WaveletError {
  match transform {
    Swt => {
      guard mode == Periodization else {
        raise InvalidParameter(
          name="mode",
          reason="the stationary transform is periodic: Periodization only",
        )
      }
      let levels = swt(x, wavelet, level?, norm=true)
      let n = x.length()
      let zero = FixedArray::make(n, 0.0)
      let blank = levels.map(_ => SwtLevel::{ approx: zero, detail: zero, })
      let out = []
      blank[0] = SwtLevel::{ approx: levels[0].approx, detail: zero, }
      out.push(iswt(blank[:], wavelet, norm=true))
      blank[0] = SwtLevel::{ approx: zero, detail: zero, }
      for j in 0..<levels.length() {
        blank[j] = SwtLevel::{ approx: zero, detail: levels[j].detail, }
        out.push(iswt(blank[:], wavelet, norm=true))
        blank[j] = SwtLevel::{ approx: zero, detail: zero, }
      }
      out
    }
    Dwt => {
      let d = wavedec(x, wavelet, mode~, level?)
      let zeros = d.details.map(b => FixedArray::make(b.length(), 0.0))
      let out = []
      out.push(
        waverec(
          Decomposition::{
            approx: d.approx,
            details: zeros,
            signal_len: d.signal_len,
          },
          wavelet,
          mode~,
        ),
      )
      let empty = FixedArray::make(d.approx.length(), 0.0)
      for j in 0..<d.details.length() {
        let details = zeros.copy()
        details[j] = d.details[j]
        out.push(
          waverec(
            Decomposition::{ approx: empty, details, signal_len: d.signal_len, },
            wavelet,
            mode~,
          ),
        )
      }
      out
    }
  }
}

///|
/// The sum of the components, all of one length.
pub fn imra(
  components : ArrayView[FixedArray[Double]],
) -> FixedArray[Double] raise WaveletError {
  guard components.length() >= 1 else {
    raise InvalidParameter(name="components", reason="no components")
  }
  let out = components[0].copy()
  for c in components[1:] {
    guard c.length() == out.length() else {
      raise ShapeMismatch(expected=out.length(), got=c.length())
    }
    for i in 0..<out.length() {
      out[i] = out[i] + c[i]
    }
  }
  out
}

///|
/// How many times 2 divides n.
fn swt_max_level(n : Int32) -> Int32 {
  if n <= 0 {
    return 0
  }
  let mut m = n
  let mut j = 0
  while m % 2 == 0 {
    m = m / 2
    j = j + 1
  }
  j
}

///|
fn scaled(f : FixedArray[Double], s : Double) -> FixedArray[Double] {
  if s == 1.0 {
    f
  } else {
    FixedArray::makei(f.length(), i => f[i] * s)
  }
}

///|
/// One stationary level `level` ≥ 1: the filter upsampled by 2^(level-1),
/// circular, output o being Σ_t f[t] x[(F/2 + o - t 2^(level-1)) mod n]
/// with F the upsampled length, as PyWavelets aligns it.
fn swt_pass(
  x : FixedArray[Double],
  f : FixedArray[Double],
  level : Int32,
) -> FixedArray[Double] {
  let n = x.length()
  let step = 1 << (level - 1)
  let half = f.length() * step / 2
  FixedArray::makei(n, o => {
    let mut s = 0.0
    for t in 0..<f.length() {
      s = s + f[t] * x[pmod(half + o - t * step, n)]
    }
    s
  })
}
