///|
/// How a signal is extended past its ends. Names describe the result and
/// are the same in every module of this repository; PyWavelets' and
/// numpy.pad's names are given where they differ. Past one period the
/// pattern repeats, as PyWavelets extends it.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Mode {
  /// … 0 0 | x0 x1 … xn-1 | 0 0 … (pywt "zero")
  Zero
  /// … x0 x0 | x0 … xn-1 | xn-1 xn-1 … (pywt "constant", numpy "edge")
  Edge
  /// … x1 x0 | x0 x1 … (half-sample, pywt and numpy "symmetric")
  Symmetric
  /// … x2 x1 | x0 x1 … (whole-sample, pywt and numpy "reflect"); needs two
  /// values or more.
  Reflect
  /// … xn-2 xn-1 | x0 x1 … (pywt "periodic", numpy "wrap")
  Periodic
  /// Linear extrapolation from the first and last two values (pywt
  /// "smooth"); `Edge` for a single value.
  Smooth
  /// … -x1 -x0 | x0 x1 … (pywt "antisymmetric")
  Antisymmetric
  /// … 2x0-x2 2x0-x1 | x0 x1 … (pywt "antireflect"); needs two values or
  /// more.
  Antireflect
  /// Periodic, and coefficients cut to ⌈n/2⌉ so the transform is
  /// orthogonal for orthogonal wavelets (pywt "periodization"). An odd
  /// length is first made even by repeating the last value.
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
  check_signal(x.length(), mode)
  (decompose(x, wavelet.dec_lo, mode), decompose(x, wavelet.dec_hi, mode))
}

///|
/// The inverse of one level. Either part may be missing, standing for
/// zeros; present parts have one length, at least half the filter length
/// unless `mode` is `Periodization`. The result has 2n - filter length + 2
/// values (2n with `Periodization`).
pub fn idwt(
  approx : ArrayView[Double]?,
  detail : ArrayView[Double]?,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
) -> FixedArray[Double] raise WaveletError {
  let n = match (approx, detail) {
    (Some(a), Some(d)) => {
      guard a.length() == d.length() else {
        raise ShapeMismatch(expected=a.length(), got=d.length())
      }
      a.length()
    }
    (Some(a), None) => a.length()
    (None, Some(d)) => d.length()
    (None, None) =>
      raise InvalidParameter(name="approx", reason="both parts are missing")
  }
  check_coefficients(n, wavelet.rec_lo.length(), mode)
  reconstruct(approx, detail, wavelet.rec_lo, wavelet.rec_hi, mode)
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
/// The decomposition to `level`, 0 ..= `dwt_max_level` (that maximum when
/// omitted). PyWavelets also goes deeper, with a warning that every
/// coefficient then feels the boundary; this raises instead.
pub fn wavedec(
  x : ArrayView[Double],
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  level? : Int32,
) -> Decomposition raise WaveletError {
  check_signal(x.length(), mode)
  let max = dwt_max_level(x.length(), wavelet.dec_lo.length())
  let level = match level {
    None => max
    Some(l) => {
      guard l >= 0 && l <= max else { raise InvalidLevel(level=l, max~) }
      l
    }
  }
  let details = []
  let mut a = FixedArray::from_iter(x.iter())
  for _ in 0..<level {
    check_signal(a.length(), mode)
    let (next, d) = dwt(a[:], wavelet, mode~)
    details.push(d)
    a = next
  }
  details.rev_in_place()
  { approx: a, details, signal_len: x.length(), }
}

///|
/// The signal a decomposition came from (`pywt.waverec`), cut to its
/// original length. As in PyWavelets, an approximation one longer than the
/// details of its level loses its last value first.
pub fn waverec(
  decomposition : Decomposition,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
) -> FixedArray[Double] raise WaveletError {
  let mut a = decomposition.approx
  for d in decomposition.details {
    let a_view = if a.length() == d.length() + 1 {
      a[0:d.length()]
    } else {
      guard a.length() == d.length() else {
        raise ShapeMismatch(expected=d.length(), got=a.length())
      }
      a[:]
    }
    a = idwt(Some(a_view), Some(d[:]), wavelet, mode~)
  }
  let n = decomposition.signal_len
  guard n >= 1 && a.length() >= n else {
    raise ShapeMismatch(expected=n, got=a.length())
  }
  if a.length() == n && decomposition.details.length() > 0 {
    a
  } else {
    FixedArray::makei(n, i => a[i])
  }
}

///|
/// The deepest level at which the filter still fits the coefficients
/// (`pywt.dwt_max_level`): ⌊log2(n / (filter_len - 1))⌋, or 0 when the
/// filter is longer than the signal or shorter than 2.
pub fn dwt_max_level(signal_len : Int32, filter_len : Int32) -> Int32 {
  if filter_len <= 1 || signal_len < filter_len - 1 {
    return 0
  }
  let mut q = signal_len / (filter_len - 1)
  let mut level = 0
  while q > 1 {
    q = q / 2
    level = level + 1
  }
  level
}

///|
/// Coefficients per band after one level (`pywt.dwt_coeff_len`):
/// ⌊(n + filter_len - 1) / 2⌋, or ⌈n/2⌉ with `Periodization`; 0 when
/// either length is below 1.
pub fn dwt_coeff_len(
  signal_len : Int32,
  filter_len : Int32,
  mode : Mode,
) -> Int32 {
  if signal_len < 1 || filter_len < 1 {
    return 0
  }
  match mode {
    Periodization => (signal_len + 1) / 2
    _ => (signal_len + filter_len - 1) / 2
  }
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
/// The contribution of one band of coefficients, `level` levels up (at
/// least 1), to the signal (`pywt.upcoef`): full convolutions, without
/// cutting at the boundary. `take` keeps that many central values (all
/// when omitted or larger than the result).
pub fn upcoef(
  part : Part,
  coefficients : ArrayView[Double],
  wavelet : Wavelet,
  level~ : Int32 = 1,
  take? : Int32,
) -> FixedArray[Double] raise WaveletError {
  guard level >= 1 else {
    raise InvalidParameter(name="level", reason="below 1")
  }
  guard coefficients.length() >= 1 else {
    raise InvalidLength(coefficients.length())
  }
  let first = match part {
    Approx => wavelet.rec_lo
    Detail => wavelet.rec_hi
  }
  let rec = cascade(coefficients, first, wavelet.rec_lo, level)
  match take {
    None => rec
    Some(t) => {
      guard t >= 1 else {
        raise InvalidParameter(name="take", reason="below 1")
      }
      if t >= rec.length() {
        rec
      } else {
        let left = (rec.length() - t) / 2
        FixedArray::makei(t, i => rec[left + i])
      }
    }
  }
}

///|
fn check_signal(n : Int32, mode : Mode) -> Unit raise WaveletError {
  let least = match mode {
    Reflect | Antireflect => 2
    _ => 1
  }
  guard n >= least else { raise InvalidLength(n) }
}

///|
fn check_coefficients(
  n : Int32,
  f : Int32,
  mode : Mode,
) -> Unit raise WaveletError {
  let least = match mode {
    Periodization => 1
    _ => if f / 2 > 1 { f / 2 } else { 1 }
  }
  guard n >= least else { raise InvalidLength(n) }
}

///|
fn pmod(a : Int32, m : Int32) -> Int32 {
  let r = a % m
  if r < 0 {
    r + m
  } else {
    r
  }
}

///|
/// The signal with `left` values before it and `right` after, by `mode`
/// (any but `Periodization`).
fn extended(
  x : ArrayView[Double],
  mode : Mode,
  left : Int32,
  right : Int32,
) -> FixedArray[Double] {
  let n = x.length()
  let e = FixedArray::make(left + n + right, 0.0)
  for i in 0..<n {
    e[left + i] = x[i]
  }
  match mode {
    Antireflect => {
      // PyWavelets' recurrence: point reflections about each end of the
      // previous copy.
      let mut le = x[0]
      let mut pos = left - 1
      while pos >= 0 {
        let mut tmp = le
        let mut k = 1
        while k < n && pos >= 0 {
          tmp = le - (x[k] - x[0])
          e[pos] = tmp
          pos = pos - 1
          k = k + 1
        }
        le = tmp
        k = 1
        while k < n && pos >= 0 {
          tmp = le + (x[n - 1 - k] - x[n - 1])
          e[pos] = tmp
          pos = pos - 1
          k = k + 1
        }
        le = tmp
      }
      let mut re = x[n - 1]
      pos = left + n
      while pos < e.length() {
        let mut tmp = re
        let mut k = 1
        while k < n && pos < e.length() {
          tmp = re - (x[n - 1 - k] - x[n - 1])
          e[pos] = tmp
          pos = pos + 1
          k = k + 1
        }
        re = tmp
        k = 1
        while k < n && pos < e.length() {
          tmp = re + (x[k] - x[0])
          e[pos] = tmp
          pos = pos + 1
          k = k + 1
        }
        re = tmp
      }
    }
    _ => {
      for i in 0..<left {
        e[i] = outside(x, mode, i - left)
      }
      for i in 0..<right {
        e[left + n + i] = outside(x, mode, n + i)
      }
    }
  }
  e
}

///|
/// The value at position `p` < 0 or ≥ n.
fn outside(x : ArrayView[Double], mode : Mode, p : Int32) -> Double {
  let n = x.length()
  match mode {
    Zero => 0.0
    Edge => if p < 0 { x[0] } else { x[n - 1] }
    Smooth if n < 2 => if p < 0 { x[0] } else { x[n - 1] }
    Smooth =>
      if p < 0 {
        x[0] + (-p).to_double() * (x[0] - x[1])
      } else {
        x[n - 1] + (p - n + 1).to_double() * (x[n - 1] - x[n - 2])
      }
    Symmetric => {
      let m = pmod(p, 2 * n)
      if m < n {
        x[m]
      } else {
        x[2 * n - 1 - m]
      }
    }
    Antisymmetric => {
      let m = pmod(p, 2 * n)
      if m < n {
        x[m]
      } else {
        -x[2 * n - 1 - m]
      }
    }
    Reflect => {
      let period = 2 * n - 2
      let m = pmod(p, period)
      if m < n {
        x[m]
      } else {
        x[period - m]
      }
    }
    Periodic | Periodization => x[pmod(p, n)]
    // Built by `extended` itself.
    Antireflect => 0.0
  }
}

///|
/// One band of `dwt`: output o is Σ_j f[j] x[2o + 1 - j] over the
/// extended signal, or, with `Periodization`, Σ_j f[j] x'[(f/2 + 2o - j)
/// mod n'] over the signal made even.
fn decompose(
  x : ArrayView[Double],
  f : FixedArray[Double],
  mode : Mode,
) -> FixedArray[Double] {
  let n = x.length()
  let size = f.length()
  match mode {
    Periodization => {
      let np = n + n % 2
      let xp = FixedArray::makei(np, i => if i < n { x[i] } else { x[n - 1] })
      let out = FixedArray::make((n + 1) / 2, 0.0)
      for o in 0..<out.length() {
        let mut s = 0.0
        let mut k = pmod(size / 2 + 2 * o, np)
        for j in 0..<size {
          s = s + f[j] * xp[k]
          k = if k == 0 { np - 1 } else { k - 1 }
        }
        out[o] = s
      }
      out
    }
    _ => {
      let pad = size - 1
      let e = extended(x, mode, pad, pad)
      let out = FixedArray::make((n + size - 1) / 2, 0.0)
      for o in 0..<out.length() {
        let i = pad + 2 * o + 1
        let mut s = 0.0
        for j in 0..<size {
          s = s + f[j] * e[i - j]
        }
        out[o] = s
      }
      out
    }
  }
}

///|
/// `idwt` on checked lengths: the even and odd filter taps against the
/// coefficients, approximation first, then detail added.
fn reconstruct(
  approx : ArrayView[Double]?,
  detail : ArrayView[Double]?,
  lo : FixedArray[Double],
  hi : FixedArray[Double],
  mode : Mode,
) -> FixedArray[Double] {
  let n = match (approx, detail) {
    (Some(a), _) => a.length()
    (None, Some(d)) => d.length()
    (None, None) => 0
  }
  let f = lo.length()
  let half = f / 2
  match mode {
    Periodization => {
      let out = FixedArray::make(2 * n, 0.0)
      let start = f / 4
      let shift = if half % 2 == 0 { 1 } else { 0 }
      let add = (c : ArrayView[Double], g : FixedArray[Double]) => {
        for i in 0..<n {
          let mut even = 0.0
          let mut odd = 0.0
          let mut k = i
          for j in 0..<half {
            even = even + g[2 * j] * c[k]
            odd = odd + g[2 * j + 1] * c[k]
            k = if k == 0 { n - 1 } else { k - 1 }
          }
          // Output m holds y[(m - shift + 2 start) mod 2n], where y is the
          // circular convolution of the upsampled coefficients.
          let m = pmod(2 * i + shift - 2 * start, 2 * n)
          let m1 = if m + 1 == 2 * n { 0 } else { m + 1 }
          out[m] = out[m] + even
          out[m1] = out[m1] + odd
        }
      }
      if approx is Some(a) {
        add(a, lo)
      }
      if detail is Some(d) {
        add(d, hi)
      }
      out
    }
    _ => {
      let out = FixedArray::make(2 * n - f + 2, 0.0)
      let add = (c : ArrayView[Double], g : FixedArray[Double]) => {
        for t in 0..<=(n - half) {
          let i = t + half - 1
          let mut even = 0.0
          let mut odd = 0.0
          for j in 0..<half {
            even = even + g[2 * j] * c[i - j]
            odd = odd + g[2 * j + 1] * c[i - j]
          }
          out[2 * t] = out[2 * t] + even
          out[2 * t + 1] = out[2 * t + 1] + odd
        }
      }
      if approx is Some(a) {
        add(a, lo)
      }
      if detail is Some(d) {
        add(d, hi)
      }
      out
    }
  }
}

///|
/// `level` full upsampling convolutions (`pywt.upcoef`'s loop): the first
/// with `first`, the rest with `rest`.
fn cascade(
  c : ArrayView[Double],
  first : FixedArray[Double],
  rest : FixedArray[Double],
  level : Int32,
) -> FixedArray[Double] {
  let mut out = upsample_full(c, first)
  for _ in 1..<level {
    out = upsample_full(out[:], rest)
  }
  out
}

///|
/// The full convolution of the coefficients, upsampled to the even places,
/// with `g`: 2n + f - 2 values.
fn upsample_full(
  c : ArrayView[Double],
  g : FixedArray[Double],
) -> FixedArray[Double] {
  let n = c.length()
  let f = g.length()
  let half = f / 2
  let out = FixedArray::make(2 * n + f - 2, 0.0)
  for i in 0..<(n + half - 1) {
    let lo = if i - (n - 1) > 0 { i - (n - 1) } else { 0 }
    let hi = if i < half - 1 { i } else { half - 1 }
    let mut even = 0.0
    let mut odd = 0.0
    for j in lo..<=hi {
      even = even + g[2 * j] * c[i - j]
      odd = odd + g[2 * j + 1] * c[i - j]
    }
    out[2 * i] = even
    out[2 * i + 1] = odd
  }
  out
}
