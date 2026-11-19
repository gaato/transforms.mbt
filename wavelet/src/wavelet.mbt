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
  /// A signal or coefficient length the transform cannot take.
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
/// How symmetric a wavelet's filters are, as PyWavelets reports it. For
/// filters given by the caller, `Symmetric` when both low-pass filters,
/// without their leading and trailing zeros, read the same reversed, and
/// `Asymmetric` otherwise.
#derive(Eq, Debug)
pub(all) enum Symmetry {
  Asymmetric
  NearSymmetric
  Symmetric
}

///|
/// A discrete wavelet: its four filters, all of one even length, and their
/// properties, as `pywt.Wavelet`. The filters are the wavelet's own copies;
/// changing one changes what the transforms do with it.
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
/// The wavelet of a family and order. `Custom` has no filters of its own:
/// those wavelets come from `Wavelet::from_filters` and
/// `Wavelet::orthogonal`.
pub fn Wavelet::new(family : Family) -> Wavelet raise WaveletError {
  match family {
    Haar => {
      let h = @filters.daubechies(1).unwrap()
      from_scaling("haar", Haar, h, Asymmetric, Some(1), Some(0))
    }
    Daubechies(n) =>
      match @filters.daubechies(n) {
        Some(h) =>
          from_scaling("db\{n}", family, h, Asymmetric, Some(n), Some(0))
        None => raise UnknownWavelet("db\{n}")
      }
    Symlet(n) =>
      match @filters.symlet(n) {
        Some(h) =>
          from_scaling("sym\{n}", family, h, NearSymmetric, Some(n), Some(0))
        None => raise UnknownWavelet("sym\{n}")
      }
    Coiflet(n) =>
      match @filters.coiflet(n) {
        Some(h) =>
          from_scaling(
            "coif\{n}",
            family,
            h,
            NearSymmetric,
            Some(2 * n),
            Some(2 * n - 1),
          )
        None => raise UnknownWavelet("coif\{n}")
      }
    Biorthogonal(nr, nd) =>
      match @filters.biorthogonal(nr, nd) {
        Some((rec_lo, dec_lo)) =>
          from_pair("bior\{nr}.\{nd}", family, rec_lo, dec_lo, nr, nd)
        None => raise UnknownWavelet("bior\{nr}.\{nd}")
      }
    ReverseBiorthogonal(nr, nd) =>
      match @filters.biorthogonal(nr, nd) {
        // PyWavelets swaps bior's pairs and reverses all four filters.
        Some((rec_lo, dec_lo)) =>
          from_pair(
            "rbio\{nr}.\{nd}",
            family,
            reversed(dec_lo),
            reversed(rec_lo),
            nr,
            nd,
          )
        None => raise UnknownWavelet("rbio\{nr}.\{nd}")
      }
    DiscreteMeyer =>
      from_scaling(
        "dmey",
        DiscreteMeyer,
        @filters.discrete_meyer(),
        Symmetric,
        None,
        None,
      )
    Custom =>
      raise InvalidParameter(
        name="family",
        reason="a custom wavelet comes from Wavelet::from_filters or Wavelet::orthogonal",
      )
  }
}

///|
/// By PyWavelets' name, in any case: "haar", "db4", "sym8", "coif3",
/// "bior4.4", "rbio2.2", "dmey".
pub fn Wavelet::named(name : String) -> Wavelet raise WaveletError {
  let chars : Array[Char] = []
  let builder = StringBuilder()
  for c in name {
    let c = if c >= 'A' && c <= 'Z' {
      (c.to_int() + 32).unsafe_to_char()
    } else {
      c
    }
    chars.push(c)
    builder.write_char(c)
  }
  let lower = builder.to_string()
  let family = if lower == "haar" {
    Some(Haar)
  } else if lower == "dmey" {
    Some(DiscreteMeyer)
  } else if lower.has_prefix("db") {
    order(chars, 2).map(n => Daubechies(n))
  } else if lower.has_prefix("sym") {
    order(chars, 3).map(n => Symlet(n))
  } else if lower.has_prefix("coif") {
    order(chars, 4).map(n => Coiflet(n))
  } else if lower.has_prefix("bior") {
    pair(chars, 4).map(p => Biorthogonal(p.0, p.1))
  } else if lower.has_prefix("rbio") {
    pair(chars, 4).map(p => ReverseBiorthogonal(p.0, p.1))
  } else {
    None
  }
  match family {
    Some(f) => Wavelet::new(f) catch { _ => raise UnknownWavelet(name) }
    None => raise UnknownWavelet(name)
  }
}

///|
/// A wavelet from four filters of one length (an odd length is padded with
/// a trailing zero, as PyWavelets does). Checks that they reconstruct
/// perfectly in PyWavelets' alignment, to 1e-8 relative to the size of the
/// filters, and reports the wavelet orthogonal when each reconstruction
/// filter is its decomposition filter reversed, to the same tolerance.
pub fn Wavelet::from_filters(
  dec_lo~ : ArrayView[Double],
  dec_hi~ : ArrayView[Double],
  rec_lo~ : ArrayView[Double],
  rec_hi~ : ArrayView[Double],
  name~ : String = "custom",
) -> Wavelet raise WaveletError {
  let n = dec_lo.length()
  guard n >= 1 else { raise InvalidLength(n) }
  for f in [dec_hi, rec_lo, rec_hi] {
    guard f.length() == n else {
      raise ShapeMismatch(expected=n, got=f.length())
    }
  }
  let size = n + n % 2
  let padded = (f : ArrayView[Double]) => {
    FixedArray::makei(size, i => if i < n { f[i] } else { 0.0 })
  }
  let dec_lo = padded(dec_lo)
  let dec_hi = padded(dec_hi)
  let rec_lo = padded(rec_lo)
  let rec_hi = padded(rec_hi)
  guard reconstructs(dec_lo, dec_hi, rec_lo, rec_hi) else {
    raise InvalidParameter(
      name="rec_lo",
      reason="the four filters do not reconstruct perfectly",
    )
  }
  let orthogonal = mirrors(rec_lo, dec_lo) && mirrors(rec_hi, dec_hi)
  {
    name,
    family: Custom,
    dec_lo,
    dec_hi,
    rec_lo,
    rec_hi,
    orthogonal,
    biorthogonal: true,
    symmetry: symmetry_of(dec_lo, rec_lo),
    vanishing_moments_psi: None,
    vanishing_moments_phi: None,
  }
}

///|
/// The orthogonal wavelet whose scaling filter is `rec_lo` scaled to sum
/// √2, the other three filters following by the quadrature-mirror
/// relations (`pywt.orthogonal_filter_bank`). The length must be even and
/// the scaled filter orthonormal to its even shifts, to 1e-8.
pub fn Wavelet::orthogonal(
  rec_lo : ArrayView[Double],
) -> Wavelet raise WaveletError {
  let n = rec_lo.length()
  guard n >= 2 && n % 2 == 0 else { raise InvalidLength(n) }
  let mut total = 0.0
  for x in rec_lo {
    total = total + x
  }
  guard total != 0.0 && total - total == 0.0 else {
    raise InvalidParameter(
      name="rec_lo",
      reason="does not have a finite, nonzero sum",
    )
  }
  let h = FixedArray::makei(n, i => sqrt2 * rec_lo[i] / total)
  for m in 0..<(n / 2) {
    let mut s = 0.0
    for k in 0..<(n - 2 * m) {
      s = s + h[k] * h[k + 2 * m]
    }
    let want = if m == 0 { 1.0 } else { 0.0 }
    guard (s - want).abs() <= 1.0e-8 else {
      raise InvalidParameter(
        name="rec_lo",
        reason="not orthonormal to its even shifts",
      )
    }
  }
  let w = from_scaling("custom", Custom, h, Asymmetric, None, None)
  { ..w, symmetry: symmetry_of(w.dec_lo, w.rec_lo), }
}

///|
/// Approximations of the scaling function φ and wavelet ψ by the cascade
/// algorithm at `level` (2^level points per unit, 1 ..= 20), with their
/// grid, as `pywt.Wavelet.wavefun`. For a biorthogonal wavelet the
/// decomposition and reconstruction pairs differ; `reconstruction` picks
/// which, and is ignored for an orthogonal one.
pub fn Wavelet::wavefun(
  self : Wavelet,
  level~ : Int32 = 8,
  reconstruction~ : Bool = false,
) -> (FixedArray[Double], FixedArray[Double], FixedArray[Double]) raise WaveletError {
  guard level >= 1 && level <= 20 else {
    raise InvalidParameter(name="level", reason="outside 1 ..= 20")
  }
  // √2^level, exactly as the nearest double: a power of two, times √2 for
  // an odd level.
  let mut n = 1.0
  for _ in 0..<(level / 2) {
    n = n * 2.0
  }
  if level % 2 == 1 {
    n = n * sqrt2
  }
  let p = (1 << level).to_double()
  let f = self.dec_lo.length()
  let (lo, hi, sign, extra) = if self.orthogonal {
    (self.rec_lo, self.rec_hi, 1.0, 1)
  } else {
    let sign = match self.vanishing_moments_psi {
      Some(v) if v % 4 != 1 => -1.0
      _ => 1.0
    }
    if reconstruction {
      (self.rec_lo, self.rec_hi, sign, 0)
    } else {
      (reversed(self.dec_lo), reversed(self.dec_hi), sign, 0)
    }
  }
  let mut keep = 1
  for _ in 0..<level {
    keep = 2 * keep + f - 2
  }
  let mut length = (f - 1) * (1 << level) + extra
  if length - keep - 2 < 0 {
    length = keep + 2
  }
  let shape = (c : FixedArray[Double]) => {
    let out = FixedArray::make(length, 0.0)
    let left = (c.length() - keep) / 2
    for i in 0..<keep {
      out[1 + i] = c[left + i]
    }
    out
  }
  let phi = shape(cascade([n], lo, lo, level))
  let psi = shape(cascade([sign * n], hi, lo, level))
  let x = FixedArray::makei(length, i => i.to_double() / p)
  (phi, psi, x)
}

///|
let sqrt2 : Double = 1.4142135623730951

///|
fn from_scaling(
  name : String,
  family : Family,
  h : FixedArray[Double],
  symmetry : Symmetry,
  psi : Int32?,
  phi : Int32?,
) -> Wavelet {
  let f = h.length()
  {
    name,
    family,
    dec_lo: FixedArray::makei(f, i => h[f - 1 - i]),
    dec_hi: FixedArray::makei(f, i => {
      if (f - 1 - i) % 2 == 1 {
        -h[i]
      } else {
        h[i]
      }
    }),
    rec_lo: h,
    rec_hi: FixedArray::makei(f, i => {
      if i % 2 == 1 {
        -h[f - 1 - i]
      } else {
        h[f - 1 - i]
      }
    }),
    orthogonal: true,
    biorthogonal: true,
    symmetry,
    vanishing_moments_psi: psi,
    vanishing_moments_phi: phi,
  }
}

///|
fn from_pair(
  name : String,
  family : Family,
  rec_lo : FixedArray[Double],
  dec_lo : FixedArray[Double],
  nr : Int32,
  nd : Int32,
) -> Wavelet {
  let f = rec_lo.length()
  {
    name,
    family,
    dec_lo,
    dec_hi: FixedArray::makei(f, i => {
      if (f - 1 - i) % 2 == 1 {
        -rec_lo[i]
      } else {
        rec_lo[i]
      }
    }),
    rec_lo,
    rec_hi: FixedArray::makei(f, i => {
      if i % 2 == 1 {
        -dec_lo[i]
      } else {
        dec_lo[i]
      }
    }),
    orthogonal: false,
    biorthogonal: true,
    symmetry: Symmetric,
    vanishing_moments_psi: Some(nr),
    vanishing_moments_phi: Some(nd),
  }
}

///|
fn reversed(f : FixedArray[Double]) -> FixedArray[Double] {
  let n = f.length()
  FixedArray::makei(n, i => f[n - 1 - i])
}

///|
/// The order after a family's prefix: digits, no leading zero.
fn order(chars : Array[Char], from : Int32) -> Int32? {
  digits(chars, from, chars.length())
}

///|
/// "N.M" after a family's prefix.
fn pair(chars : Array[Char], from : Int32) -> (Int32, Int32)? {
  for i in from..<chars.length() {
    if chars[i] == '.' {
      match (digits(chars, from, i), digits(chars, i + 1, chars.length())) {
        (Some(a), Some(b)) => return Some((a, b))
        _ => return None
      }
    }
  }
  None
}

///|
fn digits(chars : Array[Char], from : Int32, to : Int32) -> Int32? {
  guard to > from && to - from <= 3 else { return None }
  guard chars[from] != '0' else { return None }
  let mut v = 0
  for i in from..<to {
    let c = chars[i]
    guard c >= '0' && c <= '9' else { return None }
    v = v * 10 + (c.to_int() - '0'.to_int())
  }
  Some(v)
}

///|
fn l1(f : FixedArray[Double]) -> Double {
  let mut s = 0.0
  for x in f {
    s = s + x.abs()
  }
  s
}

///|
/// In PyWavelets' alignment (`dwt` keeps the odd outputs of the
/// convolution, `idwt` upsamples to the even places and drops the first
/// length - 2 outputs), the filters reconstruct when
/// dec_lo * rec_lo + dec_hi * rec_hi = 2 δ[n - (length - 1)] and the same
/// sum with the decomposition filters modulated by (-1)^n vanishes.
fn reconstructs(
  dec_lo : FixedArray[Double],
  dec_hi : FixedArray[Double],
  rec_lo : FixedArray[Double],
  rec_hi : FixedArray[Double],
) -> Bool {
  let f = dec_lo.length()
  let tolerance = 1.0e-8 * (l1(dec_lo) * l1(rec_lo) + l1(dec_hi) * l1(rec_hi))
  for aliased in [false, true] {
    for k in 0..<(2 * f - 1) {
      let mut s = 0.0
      for i in 0..<f {
        let j = k - i
        if j >= 0 && j < f {
          let sign = if aliased && i % 2 == 1 { -1.0 } else { 1.0 }
          s = s + sign * (dec_lo[i] * rec_lo[j] + dec_hi[i] * rec_hi[j])
        }
      }
      let want = if !aliased && k == f - 1 { 2.0 } else { 0.0 }
      if !((s - want).abs() <= tolerance) {
        return false
      }
    }
  }
  true
}

///|
fn mirrors(a : FixedArray[Double], b : FixedArray[Double]) -> Bool {
  let f = a.length()
  let tolerance = 1.0e-8 * l1(b)
  for i in 0..<f {
    if !((a[i] - b[f - 1 - i]).abs() <= tolerance) {
      return false
    }
  }
  true
}

///|
fn symmetry_of(a : FixedArray[Double], b : FixedArray[Double]) -> Symmetry {
  if palindrome(a) && palindrome(b) {
    Symmetric
  } else {
    Asymmetric
  }
}

///|
fn palindrome(f : FixedArray[Double]) -> Bool {
  let mut lo = 0
  let mut hi = f.length() - 1
  while lo <= hi && f[lo] == 0.0 {
    lo = lo + 1
  }
  while hi >= lo && f[hi] == 0.0 {
    hi = hi - 1
  }
  while lo < hi {
    if f[lo] != f[hi] {
      return false
    }
    lo = lo + 1
    hi = hi - 1
  }
  true
}
