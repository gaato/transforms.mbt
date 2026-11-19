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
/// How a convolution is computed: by direct sums, by FFT, or chosen by
/// the sizes (`Auto`). The result is the same up to rounding.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Method {
  /// Direct when the shorter input has at most 32 values or the product of
  /// the lengths is at most 4096, FFT otherwise: a provisional crossover
  /// until it is measured.
  Auto
  Direct
  Fft
}

///|
/// Where a mode's output starts in the full convolution, and its length,
/// as SciPy cuts it.
fn mode_range(mode : Mode, n1 : Int32, n2 : Int32) -> (Int32, Int32) {
  let full = n1 + n2 - 1
  match mode {
    Full => (0, full)
    Same => ((full - n1) / 2, n1)
    Valid => {
      let lo = if n1 < n2 { n1 } else { n2 }
      let hi = if n1 < n2 { n2 } else { n1 }
      (lo - 1, hi - lo + 1)
    }
  }
}

///|
fn use_fft(method : Method, n1 : Int32, n2 : Int32) -> Bool {
  match method {
    Direct => false
    Fft => true
    Auto => {
      let shorter = if n1 < n2 { n1 } else { n2 }
      !(shorter <= 32 || n1 * n2 <= 4096)
    }
  }
}

///|
fn check_inputs(n1 : Int32, n2 : Int32) -> Unit raise @fft.FftError {
  guard n1 >= 1 else { raise @fft.InvalidLength(n1) }
  guard n2 >= 1 else { raise @fft.InvalidLength(n2) }
}

///|
/// Real convolution of a and b, values `start ..< start + len` of the full
/// result.
fn real_convolution(
  a : ArrayView[Double],
  b : ArrayView[Double],
  start : Int32,
  len : Int32,
  fft : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  let n1 = a.length()
  let n2 = b.length()
  if !fft {
    return FixedArray::makei(len, i => {
      let k = start + i
      let lo = if k - n2 + 1 > 0 { k - n2 + 1 } else { 0 }
      let hi = if k < n1 - 1 { k } else { n1 - 1 }
      let mut s = 0.0
      for j in lo..<=hi {
        s = s + a[j] * b[k - j]
      }
      s
    })
  }
  let full = n1 + n2 - 1
  let l = @fft.next_fast_len(full, real=true)
  let plan = @fft.RealPlan::new(l)
  let pa = FixedArray::makei(l, i => if i < n1 { a[i] } else { 0.0 })
  let pb = FixedArray::makei(l, i => if i < n2 { b[i] } else { 0.0 })
  let fa = FixedArray::make(2 * (l / 2 + 1), 0.0)
  let fb = FixedArray::make(2 * (l / 2 + 1), 0.0)
  plan.forward(pa[:], fa)
  plan.forward(pb[:], fb)
  multiply(fa, fb, l / 2 + 1)
  plan.inverse(fa[:], pa)
  FixedArray::makei(len, i => pa[start + i])
}

///|
/// fa ← fa · fb, pointwise over `count` complex values.
fn multiply(
  fa : FixedArray[Double],
  fb : FixedArray[Double],
  count : Int32,
) -> Unit {
  for k in 0..<count {
    let ar = fa[2 * k]
    let ai = fa[2 * k + 1]
    let br = fb[2 * k]
    let bi = fb[2 * k + 1]
    fa[2 * k] = ar * br - ai * bi
    fa[2 * k + 1] = ar * bi + ai * br
  }
}

///|
/// Complex convolution of interleaved a and b, complex values
/// `start ..< start + len` of the full result.
fn complex_convolution(
  a : ArrayView[Double],
  b : ArrayView[Double],
  start : Int32,
  len : Int32,
  fft : Bool,
) -> FixedArray[Double] raise @fft.FftError {
  let n1 = a.length() / 2
  let n2 = b.length() / 2
  if !fft {
    let out = FixedArray::make(2 * len, 0.0)
    for i in 0..<len {
      let k = start + i
      let lo = if k - n2 + 1 > 0 { k - n2 + 1 } else { 0 }
      let hi = if k < n1 - 1 { k } else { n1 - 1 }
      let mut sr = 0.0
      let mut si = 0.0
      for j in lo..<=hi {
        let ar = a[2 * j]
        let ai = a[2 * j + 1]
        let br = b[2 * (k - j)]
        let bi = b[2 * (k - j) + 1]
        sr = sr + (ar * br - ai * bi)
        si = si + (ar * bi + ai * br)
      }
      out[2 * i] = sr
      out[2 * i + 1] = si
    }
    return out
  }
  let full = n1 + n2 - 1
  let l = @fft.next_fast_len(full)
  let plan = @fft.ComplexPlan::new(l)
  let pa = FixedArray::makei(2 * l, i => if i < 2 * n1 { a[i] } else { 0.0 })
  let pb = FixedArray::makei(2 * l, i => if i < 2 * n2 { b[i] } else { 0.0 })
  plan.forward(pa)
  plan.forward(pb)
  multiply(pa, pb, l)
  plan.inverse(pa)
  FixedArray::makei(2 * len, i => pa[2 * start + i])
}

///|
fn reversed(b : ArrayView[Double]) -> FixedArray[Double] {
  let n = b.length()
  FixedArray::makei(n, i => b[n - 1 - i])
}

///|
/// The reversed conjugate of interleaved values.
fn reversed_conjugate(b : ArrayView[Double]) -> FixedArray[Double] {
  let n = b.length() / 2
  FixedArray::makei(2 * n, i => {
    let k = n - 1 - i / 2
    if i % 2 == 0 {
      b[2 * k]
    } else {
      -b[2 * k + 1]
    }
  })
}

///|
fn check_complex(
  name : String,
  x : ArrayView[Double],
) -> Unit raise @fft.FftError {
  guard x.length() % 2 == 0 else {
    raise @fft.InvalidParameter(
      name~,
      reason="interleaved complex values of odd length \{x.length()}",
    )
  }
}

///|
/// The convolution of two real sequences, as `scipy.signal.convolve`.
pub fn convolve(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  check_inputs(a.length(), b.length())
  let (start, len) = mode_range(mode, a.length(), b.length())
  real_convolution(a, b, start, len, use_fft(method, a.length(), b.length()))
}

///|
/// The cross-correlation Σ a[j + k] b[j], as `scipy.signal.correlate`:
/// the convolution with b reversed.
pub fn correlate(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  check_inputs(a.length(), b.length())
  let (start, len) = mode_range(mode, a.length(), b.length())
  let rb = reversed(b)
  real_convolution(
    a,
    rb[:],
    start,
    len,
    use_fft(method, a.length(), b.length()),
  )
}

///|
/// The convolution of two interleaved complex sequences.
pub fn convolve_complex(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  check_complex("a", a)
  check_complex("b", b)
  let n1 = a.length() / 2
  let n2 = b.length() / 2
  check_inputs(n1, n2)
  let (start, len) = mode_range(mode, n1, n2)
  complex_convolution(a, b, start, len, use_fft(method, n1, n2))
}

///|
/// The cross-correlation of interleaved complex sequences, conjugating
/// `b`, as `scipy.signal.correlate`.
pub fn correlate_complex(
  a : ArrayView[Double],
  b : ArrayView[Double],
  mode~ : Mode = Full,
  method~ : Method = Auto,
) -> FixedArray[Double] raise @fft.FftError {
  check_complex("a", a)
  check_complex("b", b)
  let n1 = a.length() / 2
  let n2 = b.length() / 2
  check_inputs(n1, n2)
  let (start, len) = mode_range(mode, n1, n2)
  let rb = reversed_conjugate(b)
  complex_convolution(a, rb[:], start, len, use_fft(method, n1, n2))
}

///|
fn size(shape : ArrayView[Int32]) -> Int32 raise @fft.FftError {
  let mut t = 1
  for i, s in shape {
    guard s >= 1 else { raise @fft.InvalidDimension(axis=i, size=s) }
    t = t * s
  }
  t
}

///|
/// A row-major real array of `shape` placed at the origin of a zeroed
/// interleaved complex array of `padded`.
fn embed(
  x : ArrayView[Double],
  shape : ArrayView[Int32],
  padded : FixedArray[Int32],
  total : Int32,
) -> FixedArray[Double] {
  let d = shape.length()
  let out = FixedArray::make(2 * total, 0.0)
  for i in 0..<x.length() {
    let mut rest = i
    let mut target = 0
    let mut stride = 1
    for axis = d - 1; axis >= 0; axis = axis - 1 {
      let coord = rest % shape[axis]
      rest = rest / shape[axis]
      target = target + coord * stride
      stride = stride * padded[axis]
    }
    out[2 * target] = x[i]
  }
  out
}

///|
/// The N-dimensional convolution of row-major real arrays of the same
/// rank, by FFT, as `scipy.signal.fftconvolve`, as a grid of the mode's
/// shape. `Valid` needs one array at least as large as the other along
/// every axis.
pub fn convolve_n(
  a : ArrayView[Double],
  a_shape : ArrayView[Int32],
  b : ArrayView[Double],
  b_shape : ArrayView[Int32],
  mode~ : Mode = Full,
) -> @fft.Grid raise @fft.FftError {
  let d = a_shape.length()
  guard d >= 1 else {
    raise @fft.InvalidParameter(name="a_shape", reason="no dimensions")
  }
  guard b_shape.length() == d else {
    raise @fft.InvalidParameter(
      name="b_shape",
      reason="\{b_shape.length()} dimensions, a_shape has \{d}",
    )
  }
  let a_size = size(a_shape)
  guard a.length() == a_size else {
    raise @fft.ShapeMismatch(expected=a_size, got=a.length())
  }
  let b_size = size(b_shape)
  guard b.length() == b_size else {
    raise @fft.ShapeMismatch(expected=b_size, got=b.length())
  }
  if mode == Valid {
    let mut a_larger = true
    let mut b_larger = true
    for i in 0..<d {
      a_larger = a_larger && a_shape[i] >= b_shape[i]
      b_larger = b_larger && b_shape[i] >= a_shape[i]
    }
    guard a_larger || b_larger else {
      raise @fft.InvalidParameter(
        name="mode",
        reason="Valid needs one array at least as large as the other on every axis",
      )
    }
  }
  let padded = FixedArray::makei(d, i => {
    @fft.next_fast_len(a_shape[i] + b_shape[i] - 1)
  })
  let total = size(padded[:])
  let fa = @fft.fftn(embed(a, a_shape, padded, total)[:], padded[:])
  let fb = @fft.fftn(embed(b, b_shape, padded, total)[:], padded[:])
  multiply(fa, fb, total)
  let full = @fft.ifftn(fa[:], padded[:])
  let starts = FixedArray::make(d, 0)
  let shape = FixedArray::make(d, 0)
  for axis in 0..<d {
    let (s, l) = mode_range(mode, a_shape[axis], b_shape[axis])
    starts[axis] = s
    shape[axis] = l
  }
  let count = size(shape[:])
  let out = FixedArray::make(count, 0.0)
  for i in 0..<count {
    let mut rest = i
    let mut target = 0
    let mut stride = 1
    for axis = d - 1; axis >= 0; axis = axis - 1 {
      let coord = rest % shape[axis]
      rest = rest / shape[axis]
      target = target + (starts[axis] + coord) * stride
      stride = stride * padded[axis]
    }
    out[i] = full[2 * target]
  }
  @fft.Grid::new(shape[:], out[:])
}

///|
/// The block engine behind both streams: a fixed kernel, blocks of
/// `block` input samples, transforms of l = next_fast_len(block + m - 1).
priv struct Fir {
  m : Int32
  block : Int32
  l : Int32
  save : Bool
  plan : @fft.RealPlan
  kernel : FixedArray[Double]
  input : FixedArray[Double]
  mut fill : Int32
  /// Overlap-add: the m - 1 values the next block adds to.
  /// Overlap-save: the last m - 1 input samples.
  carry : FixedArray[Double]
  frame : FixedArray[Double]
  spectrum : FixedArray[Double]
  mut pending : Array[Double]
  mut sent : Int32
  /// Overlap-save feeds m - 1 zeros at the end to flush the tail.
  mut flush_left : Int32
  mut ending : Bool
  mut finished : Bool
  mut consumed : Int32
  mut produced : Int32
}

///|
fn Fir::new(
  kernel : ArrayView[Double],
  block : Int32?,
  save : Bool,
) -> Fir raise @fft.FftError {
  let m = kernel.length()
  guard m >= 1 else { raise @fft.InvalidLength(m) }
  let (l, block) = match block {
    Some(b) => {
      guard b >= 1 else {
        raise @fft.InvalidParameter(name="block", reason="below 1: \{b}")
      }
      let l = @fft.next_fast_len(b + m - 1, real=true)
      (l, b)
    }
    None => {
      let l = @fft.next_fast_len(@cmp.maximum(8 * m, 64), real=true)
      (l, l - m + 1)
    }
  }
  let plan = @fft.RealPlan::new(l)
  let padded = FixedArray::makei(l, i => if i < m { kernel[i] } else { 0.0 })
  let spectrum = FixedArray::make(2 * (l / 2 + 1), 0.0)
  plan.forward(padded[:], spectrum)
  {
    m,
    block,
    l,
    save,
    plan,
    kernel: spectrum,
    input: FixedArray::make(block, 0.0),
    fill: 0,
    carry: FixedArray::make(m - 1, 0.0),
    frame: FixedArray::make(l, 0.0),
    spectrum: FixedArray::make(2 * (l / 2 + 1), 0.0),
    pending: [],
    sent: 0,
    flush_left: m - 1,
    ending: false,
    finished: false,
    consumed: 0,
    produced: 0,
  }
}

///|
/// Convolves the `fill` buffered samples; queues the outputs they finish.
fn Fir::process(self : Fir) -> Unit raise @fft.FftError {
  let c = self.fill
  let m = self.m
  let f = self.frame
  f.fill(0.0)
  if self.save {
    for i in 0..<(m - 1) {
      f[i] = self.carry[i]
    }
    for i in 0..<c {
      f[m - 1 + i] = self.input[i]
    }
  } else {
    for i in 0..<c {
      f[i] = self.input[i]
    }
  }
  self.plan.forward(f[:], self.spectrum)
  multiply(self.spectrum, self.kernel, self.l / 2 + 1)
  self.plan.inverse(self.spectrum[:], f)
  if self.save {
    for i in 0..<c {
      self.pending.push(f[m - 1 + i])
    }
    // The new history: the last m - 1 samples of carry ++ input.
    let joined = FixedArray::makei(m - 1 + c, i => {
      if i < m - 1 {
        self.carry[i]
      } else {
        self.input[i - m + 1]
      }
    })
    for i in 0..<(m - 1) {
      self.carry[i] = joined[c + i]
    }
  } else {
    for i in 0..<c {
      let v = if i < m - 1 { f[i] + self.carry[i] } else { f[i] }
      self.pending.push(v)
    }
    let next = FixedArray::make(m - 1, 0.0)
    for i in 0..<(m - 1) {
      let carried = if c + i < m - 1 { self.carry[c + i] } else { 0.0 }
      next[i] = f[c + i] + carried
    }
    for i in 0..<(m - 1) {
      self.carry[i] = next[i]
    }
  }
  self.fill = 0
}

///|
fn Fir::step(
  self : Fir,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end : Bool,
) -> @fft.Status raise @fft.FftError {
  self.consumed = 0
  self.produced = 0
  for ;; {
    if self.sent < self.pending.length() {
      guard self.produced < output.length() else { return NeedMoreOutput }
      output[self.produced] = self.pending[self.sent]
      self.produced = self.produced + 1
      self.sent = self.sent + 1
      if self.sent == self.pending.length() {
        self.pending = []
        self.sent = 0
      }
      continue
    }
    if self.finished {
      return Done
    }
    if !self.ending && self.consumed < input.length() {
      self.input[self.fill] = input[self.consumed]
      self.fill = self.fill + 1
      self.consumed = self.consumed + 1
      if self.fill == self.block {
        self.process()
      }
      continue
    }
    if !end {
      return NeedMoreInput
    }
    if !self.ending {
      self.ending = true
      if self.fill > 0 {
        self.process()
        continue
      }
    }
    // Flush the last m - 1 values of the full convolution.
    if self.save {
      if self.flush_left > 0 {
        while self.fill < self.block && self.flush_left > 0 {
          self.input[self.fill] = 0.0
          self.fill = self.fill + 1
          self.flush_left = self.flush_left - 1
        }
        self.process()
        continue
      }
    } else {
      for i in 0..<(self.m - 1) {
        self.pending.push(self.carry[i])
      }
    }
    self.finished = true
  }
}

///|
fn Fir::reset(self : Fir) -> Unit {
  self.input.fill(0.0)
  self.fill = 0
  self.carry.fill(0.0)
  self.pending = []
  self.sent = 0
  self.flush_left = self.m - 1
  self.ending = false
  self.finished = false
  self.consumed = 0
  self.produced = 0
}

///|
/// Streaming convolution with a fixed kernel by overlap-add, with the
/// contract of the codecs' `step`: the output is the full convolution, the
/// same values `convolve` gives up to rounding, released as soon as the
/// input determines them; `end` flushes the last len(kernel) - 1. Blocks of
/// fixed size make the result independent of how the input is split.
struct OverlapAdd {
  fir : Fir
}

///|
/// `block` defaults to the samples left in a fast transform of at least
/// 8·len(kernel).
pub fn OverlapAdd::new(
  kernel : ArrayView[Double],
  block? : Int32,
) -> OverlapAdd raise @fft.FftError {
  { fir: Fir::new(kernel, block, false), }
}

///|
/// Convolves the next piece of input, writing what it determines; see the
/// type's contract. `end` says the input is complete.
pub fn OverlapAdd::step(
  self : OverlapAdd,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  self.fir.step(input, output, end)
}

///|
/// The input values the last `step` consumed.
pub fn OverlapAdd::last_consumed(self : OverlapAdd) -> Int32 {
  self.fir.consumed
}

///|
/// The output values the last `step` wrote.
pub fn OverlapAdd::last_produced(self : OverlapAdd) -> Int32 {
  self.fir.produced
}

///|
/// Forgets all input, ready for a new stream with the same kernel.
pub fn OverlapAdd::reset(self : OverlapAdd) -> Unit {
  self.fir.reset()
}

///|
/// Streaming convolution with a fixed kernel by overlap-save: the same
/// output as `OverlapAdd`, keeping input history instead of an output tail.
struct OverlapSave {
  fir : Fir
}

///|
/// `block` defaults as for `OverlapAdd::new`.
pub fn OverlapSave::new(
  kernel : ArrayView[Double],
  block? : Int32,
) -> OverlapSave raise @fft.FftError {
  { fir: Fir::new(kernel, block, true), }
}

///|
/// Convolves the next piece of input, writing what it determines; see the
/// type's contract. `end` says the input is complete.
pub fn OverlapSave::step(
  self : OverlapSave,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  self.fir.step(input, output, end)
}

///|
/// The input values the last `step` consumed.
pub fn OverlapSave::last_consumed(self : OverlapSave) -> Int32 {
  self.fir.consumed
}

///|
/// The output values the last `step` wrote.
pub fn OverlapSave::last_produced(self : OverlapSave) -> Int32 {
  self.fir.produced
}

///|
/// Forgets all input, ready for a new stream with the same kernel.
pub fn OverlapSave::reset(self : OverlapSave) -> Unit {
  self.fir.reset()
}
