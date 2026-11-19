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
/// One level over `axes` (all when omitted; no axis twice): the 2^d
/// subbands in PyWavelets' key order, the first axis varying slowest, so
/// the all-approximation band comes first (`pywt.dwtn`).
pub fn dwtn(
  x : Grid,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  axes? : ArrayView[Int32],
) -> Array[Subband] raise WaveletError {
  let axes = resolve_axes(x.shape.length(), axes)
  let mut bands : Array[(Array[Part], Grid)] = [([], x)]
  for axis in axes {
    let next = []
    for band in bands {
      let (key, g) = band
      let (a, d) = dwt_axis(g, wavelet, mode, axis)
      let ka = key.copy()
      ka.push(Approx)
      let kd = key.copy()
      kd.push(Detail)
      next.push((ka, a))
      next.push((kd, d))
    }
    bands = next
  }
  bands.map(b => Subband::{
    key: FixedArray::from_array(b.0),
    coefficients: b.1,
  })
}

///|
/// The inverse of `dwtn` (`pywt.idwtn`). Missing subbands stand for zeros;
/// those present have keys as long as `axes` (all axes when omitted), no
/// key twice, and one shape.
pub fn idwtn(
  subbands : ArrayView[Subband],
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  axes? : ArrayView[Int32],
) -> Grid raise WaveletError {
  guard subbands.length() >= 1 else {
    raise InvalidParameter(name="subbands", reason="no subbands")
  }
  let shape = subbands[0].coefficients.shape
  let axes = resolve_axes(shape.length(), axes)
  let d = axes.length()
  let slots : Array[Grid?] = Array::make(1 << d, None)
  for band in subbands {
    guard band.key.length() == d else {
      raise InvalidParameter(
        name="subbands",
        reason="a key of \{band.key.length()} parts for \{d} axes",
      )
    }
    guard band.coefficients.shape == shape else {
      raise InvalidParameter(
        name="subbands",
        reason="subbands of different shapes",
      )
    }
    let mut index = 0
    for part in band.key {
      index = index * 2 + (if part == Detail { 1 } else { 0 })
    }
    guard slots[index] is None else {
      raise InvalidParameter(name="subbands", reason="a key given twice")
    }
    slots[index] = Some(band.coefficients)
  }
  check_axis_lengths(shape, axes, wavelet, mode)
  let mut current = slots
  for level = d - 1; level >= 0; level = level - 1 {
    let axis = axes[level]
    let next : Array[Grid?] = Array::make(1 << level, None)
    for p in 0..<next.length() {
      let lo = current[2 * p]
      let hi = current[2 * p + 1]
      if lo is Some(_) || hi is Some(_) {
        next[p] = Some(idwt_axis(lo, hi, wavelet, mode, axis))
      }
    }
    current = next
  }
  current[0].unwrap()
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
/// The multilevel N-D decomposition to `level` (`pywt.wavedecn`), 0 ..=
/// the smallest `dwt_max_level` over the axes, that maximum when omitted.
pub fn wavedecn(
  x : Grid,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  level? : Int32,
  axes? : ArrayView[Int32],
) -> NdDecomposition raise WaveletError {
  let resolved = resolve_axes(x.shape.length(), axes)
  let mut max = 2147483647
  for axis in resolved {
    check_signal(x.shape[axis], mode)
    let m = dwt_max_level(x.shape[axis], wavelet.dec_lo.length())
    if m < max {
      max = m
    }
  }
  let level = match level {
    None => max
    Some(l) => {
      guard l >= 0 && l <= max else { raise InvalidLevel(level=l, max~) }
      l
    }
  }
  let details = []
  let mut a = x
  for _ in 0..<level {
    let bands = dwtn(a, wavelet, mode~, axes=resolved[:])
    a = bands[0].coefficients
    details.push(bands[1:].to_owned())
  }
  details.rev_in_place()
  { approx: a, details, signal_shape: x.shape.copy(), }
}

///|
/// The grid a decomposition came from (`pywt.waverecn`), cut to its
/// original shape. As in PyWavelets, an approximation one longer along an
/// axis than the details of its level loses its last values there first.
pub fn waverecn(
  decomposition : NdDecomposition,
  wavelet : Wavelet,
  mode~ : Mode = Symmetric,
  axes? : ArrayView[Int32],
) -> Grid raise WaveletError {
  let mut a = decomposition.approx
  let ndim = a.shape.length()
  let resolved = resolve_axes(ndim, axes)
  let approx_key = FixedArray::make(resolved.length(), Approx)
  for level in decomposition.details {
    if level.length() > 0 {
      let target = level[0].coefficients.shape
      guard target.length() == ndim else {
        raise InvalidParameter(
          name="decomposition",
          reason="bands of different dimensions",
        )
      }
      for i in 0..<ndim {
        let extra = a.shape[i] - target[i]
        guard extra == 0 || extra == 1 else {
          raise ShapeMismatch(expected=target[i], got=a.shape[i])
        }
      }
      a = cropped(a, target)
    }
    let bands = [Subband::{ key: approx_key, coefficients: a, }]
    for band in level {
      bands.push(band)
    }
    a = idwtn(bands[:], wavelet, mode~, axes=resolved[:])
  }
  let want = decomposition.signal_shape
  guard want.length() == ndim else {
    raise ShapeMismatch(expected=want.length(), got=ndim)
  }
  for i in 0..<ndim {
    guard want[i] >= 1 && a.shape[i] >= want[i] else {
      raise ShapeMismatch(expected=want[i], got=a.shape[i])
    }
  }
  if decomposition.details.length() == 0 {
    // The approximation itself is the caller's; give back a copy.
    a = { shape: a.shape.copy(), data: a.data.copy(), }
  }
  cropped(a, want)
}

///|
fn resolve_axes(
  ndim : Int32,
  axes : ArrayView[Int32]?,
) -> FixedArray[Int32] raise WaveletError {
  match axes {
    None => FixedArray::makei(ndim, i => i)
    Some(list) => {
      guard list.length() >= 1 else {
        raise InvalidParameter(name="axes", reason="no axes")
      }
      let out = FixedArray::make(list.length(), 0)
      for i, axis in list {
        guard axis >= 0 && axis < ndim else {
          raise InvalidAxis(axis~, dims=ndim)
        }
        for j in 0..<i {
          guard out[j] != axis else {
            raise InvalidParameter(name="axes", reason="axis \{axis} twice")
          }
        }
        out[i] = axis
      }
      out
    }
  }
}

///|
/// Checks the coefficient length along each axis before any line is
/// rebuilt.
fn check_axis_lengths(
  shape : FixedArray[Int32],
  axes : FixedArray[Int32],
  wavelet : Wavelet,
  mode : Mode,
) -> Unit raise WaveletError {
  for axis in axes {
    check_coefficients(shape[axis], wavelet.rec_lo.length(), mode)
  }
}

///|
/// (product of the dimensions before `axis`, the dimension, product after).
fn split(shape : FixedArray[Int32], axis : Int32) -> (Int32, Int32, Int32) {
  let mut outer = 1
  let mut inner = 1
  for i in 0..<axis {
    outer = outer * shape[i]
  }
  for i in (axis + 1)..<shape.length() {
    inner = inner * shape[i]
  }
  (outer, shape[axis], inner)
}

///|
fn with_length(
  shape : FixedArray[Int32],
  axis : Int32,
  n : Int32,
) -> FixedArray[Int32] {
  let s = shape.copy()
  s[axis] = n
  s
}

///|
fn dwt_axis(
  g : Grid,
  wavelet : Wavelet,
  mode : Mode,
  axis : Int32,
) -> (Grid, Grid) raise WaveletError {
  let (outer, n, inner) = split(g.shape, axis)
  check_signal(n, mode)
  let m = dwt_coeff_len(n, wavelet.dec_lo.length(), mode)
  let a = FixedArray::make(outer * m * inner, 0.0)
  let d = FixedArray::make(outer * m * inner, 0.0)
  let line = FixedArray::make(n, 0.0)
  for o in 0..<outer {
    for r in 0..<inner {
      for k in 0..<n {
        line[k] = g.data[(o * n + k) * inner + r]
      }
      let la = decompose(line[:], wavelet.dec_lo, mode)
      let ld = decompose(line[:], wavelet.dec_hi, mode)
      for k in 0..<m {
        a[(o * m + k) * inner + r] = la[k]
        d[(o * m + k) * inner + r] = ld[k]
      }
    }
  }
  let shape = with_length(g.shape, axis, m)
  ({ shape, data: a, }, { shape: shape.copy(), data: d, })
}

///|
/// One level of `idwt` along `axis`; at least one part is present, the
/// parts have one shape and their length along `axis` is checked.
fn idwt_axis(
  lo : Grid?,
  hi : Grid?,
  wavelet : Wavelet,
  mode : Mode,
  axis : Int32,
) -> Grid {
  let shape = match (lo, hi) {
    (Some(g), _) => g.shape
    (None, Some(g)) => g.shape
    (None, None) => abort("idwt_axis: no part")
  }
  let (outer, n, inner) = split(shape, axis)
  let f = wavelet.rec_lo.length()
  let m = match mode {
    Periodization => 2 * n
    _ => 2 * n - f + 2
  }
  let out = FixedArray::make(outer * m * inner, 0.0)
  let la = FixedArray::make(n, 0.0)
  let lh = FixedArray::make(n, 0.0)
  for o in 0..<outer {
    for r in 0..<inner {
      for k in 0..<n {
        if lo is Some(g) {
          la[k] = g.data[(o * n + k) * inner + r]
        }
        if hi is Some(g) {
          lh[k] = g.data[(o * n + k) * inner + r]
        }
      }
      let line = reconstruct(
        if lo is Some(_) {
          Some(la[:])
        } else {
          None
        },
        if hi is Some(_) {
          Some(lh[:])
        } else {
          None
        },
        wavelet.rec_lo,
        wavelet.rec_hi,
        mode,
      )
      for k in 0..<m {
        out[(o * m + k) * inner + r] = line[k]
      }
    }
  }
  { shape: with_length(shape, axis, m), data: out, }
}

///|
/// The leading `shape` corner of `g`, every dimension at most `g`'s.
fn cropped(g : Grid, shape : FixedArray[Int32]) -> Grid {
  if g.shape == shape {
    return g
  }
  let ndim = shape.length()
  let mut cells = 1
  for d in shape {
    cells = cells * d
  }
  let data = FixedArray::make(cells, 0.0)
  let index = FixedArray::make(ndim, 0)
  for c in 0..<cells {
    let mut src = 0
    for i in 0..<ndim {
      src = src * g.shape[i] + index[i]
    }
    data[c] = g.data[src]
    let mut i = ndim - 1
    while i >= 0 {
      index[i] = index[i] + 1
      if index[i] < shape[i] {
        break
      }
      index[i] = 0
      i = i - 1
    }
  }
  { shape: shape.copy(), data, }
}
