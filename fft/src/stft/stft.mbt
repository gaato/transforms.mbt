///|
/// How the signal is extended at its ends when frames are centred. The
/// names describe the result and match `gaato/wavelet`'s `Mode`; numpy.pad's
/// (and so librosa's) names are given where they differ.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Padding {
  /// … 0 0 | x0 x1 … (numpy "constant")
  Zero
  /// … x0 x0 | x0 x1 …
  Edge
  /// … x1 x0 | x0 x1 … (half-sample)
  Symmetric
  /// … x2 x1 | x0 x1 … (whole-sample)
  Reflect
  /// … xn-1 | x0 x1 … (numpy "wrap")
  Periodic
}

///|
/// How frames are scaled after the transform.
#non_exhaustive
#derive(Eq, Debug)
pub(all) enum Scaling {
  Unscaled
  /// Divide by Σw, so a sinusoid's amplitude reads directly (SciPy's
  /// `stft` default, ShortTimeFFT's 'magnitude').
  Magnitude
  /// Divide by √(fs·Σw²), so |X|² is a power spectral density.
  Psd(sample_rate~ : Double)
}

///|
/// Where the window sits in each frame of fft_len samples.
#derive(Eq, Debug)
pub(all) enum Placement {
  /// At the start, zero-padded after it to fft_len; a frame spans the
  /// window's samples (SciPy).
  Start
  /// In the middle, at offset (fft_len - window)/2; a frame spans fft_len
  /// samples (librosa).
  Centered
}

///|
/// Every convention of an STFT, explicit. The two presets build the
/// configurations that reproduce SciPy and librosa, and are tested against
/// them. The window is read through `window()`: a configuration is checked
/// when it is built, so its window cannot be changed afterwards.
pub struct StftConfig {
  priv window : FixedArray[Double]
  hop : Int32
  /// At least the window's length.
  fft_len : Int32
  placement : Placement
  /// Samples added at each end by `padding` before framing: half the
  /// window in SciPy, half of fft_len in librosa (`center=True`).
  boundary : Int32
  padding : Padding
  /// After the boundary, zero-pad the end so the last samples fill a
  /// whole frame (SciPy's `padded`).
  pad_end : Bool
  scaling : Scaling
  /// Real input keeps the fft_len/2 + 1 nonnegative frequencies.
  onesided : Bool
}

///|
/// A configuration with every convention explicit. `fft_len` defaults to
/// the window's length; the defaults otherwise leave the signal unpadded
/// and unscaled, keeping the one-sided spectrum.
pub fn StftConfig::new(
  window~ : FixedArray[Double],
  hop~ : Int32,
  fft_len? : Int32,
  placement~ : Placement = Centered,
  boundary~ : Int32 = 0,
  padding~ : Padding = Zero,
  pad_end~ : Bool = false,
  scaling~ : Scaling = Unscaled,
  onesided~ : Bool = true,
) -> StftConfig raise @fft.FftError {
  let w = window.length()
  guard w >= 1 else { raise @fft.InvalidLength(w) }
  guard hop >= 1 else {
    raise @fft.InvalidParameter(name="hop", reason="below 1: \{hop}")
  }
  let fft_len = match fft_len {
    Some(n) => n
    None => w
  }
  guard fft_len >= w else {
    raise @fft.InvalidParameter(
      name="fft_len",
      reason="\{fft_len} is below the window's length \{w}",
    )
  }
  guard boundary >= 0 else {
    raise @fft.InvalidParameter(name="boundary", reason="negative: \{boundary}")
  }
  match scaling {
    Psd(sample_rate~) =>
      if !(sample_rate > 0.0) {
        raise @fft.InvalidParameter(
          name="scaling",
          reason="sample rate \{sample_rate} not positive",
        )
      }
    _ => ()
  }
  {
    window: window.copy(),
    hop,
    fft_len,
    placement,
    boundary,
    padding,
    pad_end,
    scaling,
    onesided,
  }
}

///|
/// `scipy.signal.stft`'s conventions: a periodic Hann window of `segment`
/// samples at the start of each frame, `overlap` = segment/2, the signal
/// extended by segment/2 zeros at both ends and padded to whole frames,
/// magnitude scaling.
pub fn StftConfig::scipy(
  segment~ : Int32 = 256,
  overlap? : Int32,
  fft_len? : Int32,
  window? : FixedArray[Double],
) -> StftConfig raise @fft.FftError {
  guard segment >= 1 else { raise @fft.InvalidLength(segment) }
  let window = match window {
    Some(w) => w
    None => @window.make(Hann, segment, Periodic)
  }
  guard window.length() == segment else {
    raise @fft.InvalidParameter(
      name="window",
      reason="\{window.length()} values for a segment of \{segment}",
    )
  }
  let overlap = match overlap {
    Some(o) => o
    None => segment / 2
  }
  guard overlap >= 0 && overlap < segment else {
    raise @fft.InvalidParameter(
      name="overlap",
      reason="\{overlap} outside 0 ..< \{segment}",
    )
  }
  StftConfig::new(
    window~,
    hop=segment - overlap,
    fft_len?,
    placement=Start,
    boundary=segment / 2,
    padding=Zero,
    pad_end=true,
    scaling=Magnitude,
  )
}

///|
/// `librosa.stft`'s conventions: a periodic Hann window of `win_len`
/// (default fft_len) centred in frames of fft_len, hop win_len/4, the
/// signal extended by fft_len/2 at both ends with `padding` (librosa's
/// `pad_mode`, default constant zeros), no scaling.
pub fn StftConfig::librosa(
  fft_len~ : Int32 = 2048,
  hop? : Int32,
  win_len? : Int32,
  window? : FixedArray[Double],
  padding~ : Padding = Zero,
) -> StftConfig raise @fft.FftError {
  let window = match window {
    Some(w) => w
    None => {
      let n = match win_len {
        Some(n) => n
        None => fft_len
      }
      guard n >= 1 else { raise @fft.InvalidLength(n) }
      @window.make(Hann, n, Periodic)
    }
  }
  let hop = match hop {
    Some(h) => h
    None => window.length() / 4
  }
  StftConfig::new(
    window~,
    hop~,
    fft_len~,
    placement=Centered,
    boundary=fft_len / 2,
    padding~,
  )
}

///|
/// The analysis window, read-only.
pub fn StftConfig::window(self : StftConfig) -> ArrayView[Double] {
  self.window[:]
}

///|
fn StftConfig::offset(self : StftConfig) -> Int32 {
  match self.placement {
    Start => 0
    Centered => (self.fft_len - self.window.length()) / 2
  }
}

///|
/// The samples one frame spans, for counting frames.
fn StftConfig::extent(self : StftConfig) -> Int32 {
  match self.placement {
    Start => self.window.length()
    Centered => self.fft_len
  }
}

///|
fn StftConfig::bins(self : StftConfig) -> Int32 {
  if self.onesided {
    self.fft_len / 2 + 1
  } else {
    self.fft_len
  }
}

///|
fn StftConfig::factor(self : StftConfig) -> Double {
  match self.scaling {
    Unscaled => 1.0
    Magnitude => {
      let mut s = 0.0
      for w in self.window {
        s = s + w
      }
      1.0 / s
    }
    Psd(sample_rate~) => {
      let mut s = 0.0
      for w in self.window {
        s = s + w * w
      }
      1.0 / (sample_rate * s).sqrt()
    }
  }
}

///|
/// Frames in a padded signal of `len` samples.
fn StftConfig::frame_count(self : StftConfig, len : Int32) -> Int32 {
  let extent = self.extent()
  if len < extent {
    0
  } else {
    (len - extent) / self.hop + 1
  }
}

///|
/// Zeros appended after the boundary so the frames end exactly (SciPy's
/// `(-(L - nperseg) % nstep) % nperseg`).
fn StftConfig::end_zeros(self : StftConfig, len : Int32) -> Int32 {
  if self.pad_end {
    pmod(pmod(-(len - self.extent()), self.hop), self.extent())
  } else {
    0
  }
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
/// Which sample of a signal of n samples index i (possibly outside 0 ..< n)
/// reads under `mode`; `None` reads zero. As numpy.pad.
fn source_index(n : Int32, i : Int32, mode : Padding) -> Int32? {
  if i >= 0 && i < n {
    return Some(i)
  }
  if n == 0 {
    return None
  }
  match mode {
    Zero => None
    Edge => Some(if i < 0 { 0 } else { n - 1 })
    Periodic => Some(pmod(i, n))
    Symmetric => {
      let j = pmod(i, 2 * n)
      Some(if j < n { j } else { 2 * n - 1 - j })
    }
    Reflect =>
      if n == 1 {
        Some(0)
      } else {
        let p = 2 * (n - 1)
        let j = pmod(i, p)
        Some(if j < n { j } else { p - j })
      }
  }
}

///|
/// The signal with its boundary and end padding, `width` values per
/// sample (1 real, 2 complex).
fn padded(
  x : ArrayView[Double],
  config : StftConfig,
  width : Int32,
) -> FixedArray[Double] {
  let n = x.length() / width
  let b = config.boundary
  let core = n + 2 * b
  let len = core + config.end_zeros(core)
  FixedArray::makei(len * width, i => {
    let k = i / width
    if k >= core {
      0.0
    } else {
      match source_index(n, k - b, config.padding) {
        Some(j) => x[j * width + i % width]
        None => 0.0
      }
    }
  })
}

///|
/// Frames × frequency bins of complex values, with the FFT length they
/// come from and whether they are one-sided: the fft_len/2 + 1 nonnegative
/// frequencies of real samples, or all fft_len frequencies. The two can
/// have the same number of bins (fft_len 2), and they are inverted
/// differently (`istft`, `istft_complex`), so the spectrogram records
/// which it is.
///
/// The storage order is not part of the API. Build one with `new`,
/// `from_frames` or `from_bin_major`; read with `at`, write with `set`
/// (to mask or denoise before inverting), copy out with `to_frames` or
/// `to_bin_major`.
struct Spectrogram {
  frames : Int32
  fft_len : Int32
  onesided : Bool
  bins : Int32
  /// Frame-major interleaved values.
  data : FixedArray[Double]
}

///|
fn bin_count(fft_len : Int32, onesided : Bool) -> Int32 {
  if onesided {
    fft_len / 2 + 1
  } else {
    fft_len
  }
}

///|
fn check_layout(frames : Int32, fft_len : Int32) -> Unit raise @fft.FftError {
  guard frames >= 0 else {
    raise @fft.InvalidParameter(name="frames", reason="negative: \{frames}")
  }
  guard fft_len >= 1 else { raise @fft.InvalidLength(fft_len) }
}

///|
/// A spectrogram of zeros.
pub fn Spectrogram::new(
  frames~ : Int32,
  fft_len~ : Int32,
  onesided~ : Bool = true,
) -> Spectrogram raise @fft.FftError {
  check_layout(frames, fft_len)
  let bins = bin_count(fft_len, onesided)
  {
    frames,
    fft_len,
    onesided,
    bins,
    data: FixedArray::make(2 * frames * bins, 0.0),
  }
}

///|
/// A spectrogram from interleaved values frame after frame, each frame
/// all its bins: the layout `StftStream` writes and `IstftStream` reads.
pub fn Spectrogram::from_frames(
  values : ArrayView[Double],
  fft_len~ : Int32,
  onesided~ : Bool = true,
) -> Spectrogram raise @fft.FftError {
  check_layout(0, fft_len)
  let bins = bin_count(fft_len, onesided)
  guard values.length() % (2 * bins) == 0 else {
    raise @fft.InvalidParameter(
      name="values",
      reason="\{values.length()} values are not whole frames of \{2 * bins}",
    )
  }
  {
    frames: values.length() / (2 * bins),
    fft_len,
    onesided,
    bins,
    data: FixedArray::from_iter(values.iter()),
  }
}

///|
/// A spectrogram from interleaved values bin after bin, each bin all its
/// frames: the layout of SciPy's and librosa's arrays, and of
/// `to_bin_major`.
pub fn Spectrogram::from_bin_major(
  values : ArrayView[Double],
  frames~ : Int32,
  fft_len~ : Int32,
  onesided~ : Bool = true,
) -> Spectrogram raise @fft.FftError {
  check_layout(frames, fft_len)
  let bins = bin_count(fft_len, onesided)
  guard values.length() == 2 * frames * bins else {
    raise @fft.ShapeMismatch(expected=2 * frames * bins, got=values.length())
  }
  let data = FixedArray::make(values.length(), 0.0)
  for i in 0..<values.length() {
    let c = i / 2
    let bin = c / frames
    let frame = c % frames
    data[2 * (frame * bins + bin) + i % 2] = values[i]
  }
  { frames, fft_len, onesided, bins, data, }
}

///|
/// The number of frames.
pub fn Spectrogram::frames(self : Spectrogram) -> Int32 {
  self.frames
}

///|
/// fft_len/2 + 1 when one-sided, fft_len otherwise.
pub fn Spectrogram::bins(self : Spectrogram) -> Int32 {
  self.bins
}

///|
/// The FFT length the frames were transformed with.
pub fn Spectrogram::fft_len(self : Spectrogram) -> Int32 {
  self.fft_len
}

///|
/// Whether only the fft_len/2 + 1 nonnegative frequencies are kept.
pub fn Spectrogram::onesided(self : Spectrogram) -> Bool {
  self.onesided
}

///|
fn Spectrogram::index(self : Spectrogram, frame : Int32, bin : Int32) -> Int32 {
  guard frame >= 0 && frame < self.frames && bin >= 0 && bin < self.bins else {
    abort(
      "Spectrogram: (\{frame}, \{bin}) outside \{self.frames} × \{self.bins}",
    )
  }
  2 * (frame * self.bins + bin)
}

///|
/// The value at a frame and bin, as (re, im); aborts outside the
/// spectrogram, as array indexing does.
pub fn Spectrogram::at(
  self : Spectrogram,
  frame : Int32,
  bin : Int32,
) -> (Double, Double) {
  let i = self.index(frame, bin)
  (self.data[i], self.data[i + 1])
}

///|
/// Replaces the value at a frame and bin. In a one-sided spectrogram the
/// imaginary parts at frequency 0 and, for even fft_len, at fft_len/2 do
/// not reach `istft`'s real result, as in NumPy's `irfft`.
pub fn Spectrogram::set(
  self : Spectrogram,
  frame : Int32,
  bin : Int32,
  value : (Double, Double),
) -> Unit {
  let i = self.index(frame, bin)
  self.data[i] = value.0
  self.data[i + 1] = value.1
}

///|
/// The values frame after frame, interleaved: what `from_frames` takes.
pub fn Spectrogram::to_frames(self : Spectrogram) -> FixedArray[Double] {
  self.data.copy()
}

///|
/// The same values bin-major, the layout of SciPy's and librosa's arrays,
/// interleaved.
pub fn Spectrogram::to_bin_major(self : Spectrogram) -> FixedArray[Double] {
  FixedArray::makei(self.data.length(), i => {
    let c = i / 2
    let bin = c / self.frames
    let frame = c % self.frames
    self.data[2 * (frame * self.bins + bin) + i % 2]
  })
}

///|
/// The per-frame analysis: window, transform, scale.
priv struct Analysis {
  config : StftConfig
  real : @fft.RealPlan
  frame : FixedArray[Double]
  spectrum : FixedArray[Double]
  factor : Double
}

///|
fn Analysis::new(config : StftConfig) -> Analysis raise @fft.FftError {
  let n = config.fft_len
  {
    config,
    real: @fft.RealPlan::new(n),
    frame: FixedArray::make(n, 0.0),
    spectrum: FixedArray::make(2 * (n / 2 + 1), 0.0),
    factor: config.factor(),
  }
}

///|
/// Writes the frame whose first sample is `src[start]` to `out[at:]`.
fn Analysis::run(
  self : Analysis,
  src : ArrayView[Double],
  start : Int32,
  out : MutArrayView[Double],
  at : Int32,
) -> Unit raise @fft.FftError {
  let c = self.config
  let n = c.fft_len
  let off = c.offset()
  self.frame.fill(0.0)
  for j, w in c.window {
    self.frame[off + j] = src[start + off + j] * w
  }
  self.real.forward(self.frame[:], self.spectrum)
  let f = self.factor
  let half = n / 2
  for k in 0..<c.bins() {
    let (re, im) = if k <= half {
      (self.spectrum[2 * k], self.spectrum[2 * k + 1])
    } else {
      (self.spectrum[2 * (n - k)], -self.spectrum[2 * (n - k) + 1])
    }
    out[at + 2 * k] = re * f
    out[at + 2 * k + 1] = im * f
  }
}

///|
/// The STFT of real samples.
pub fn stft(
  x : ArrayView[Double],
  config : StftConfig,
) -> Spectrogram raise @fft.FftError {
  let p = padded(x, config, 1)
  let frames = config.frame_count(p.length())
  let bins = config.bins()
  let data = FixedArray::make(2 * frames * bins, 0.0)
  let analysis = Analysis::new(config)
  for t in 0..<frames {
    analysis.run(p[:], t * config.hop, data.mut_view(), 2 * t * bins)
  }
  { frames, fft_len: config.fft_len, onesided: config.onesided, bins, data, }
}

///|
/// The STFT of interleaved complex samples: always all fft_len
/// frequencies, whatever `onesided` says. Invert it with `istft_complex`.
pub fn stft_complex(
  x : ArrayView[Double],
  config : StftConfig,
) -> Spectrogram raise @fft.FftError {
  guard x.length() % 2 == 0 else {
    raise @fft.InvalidParameter(
      name="x",
      reason="interleaved complex values of odd length \{x.length()}",
    )
  }
  let p = padded(x, config, 2)
  let frames = config.frame_count(p.length() / 2)
  let n = config.fft_len
  let data = FixedArray::make(2 * frames * n, 0.0)
  let plan = @fft.ComplexPlan::new(n)
  let frame = FixedArray::make(2 * n, 0.0)
  let off = config.offset()
  let f = config.factor()
  for t in 0..<frames {
    frame.fill(0.0)
    for j, w in config.window {
      let i = 2 * (t * config.hop + off + j)
      frame[2 * (off + j)] = p[i] * w
      frame[2 * (off + j) + 1] = p[i + 1] * w
    }
    plan.forward(frame)
    for i in 0..<(2 * n) {
      data[2 * t * n + i] = frame[i] * f
    }
  }
  { frames, fft_len: n, onesided: false, bins: n, data, }
}

///|
/// SciPy's `check_NOLA` threshold.
let nola_tolerance : Double = 1.0e-10

///|
fn check_nola(config : StftConfig) -> Unit raise @fft.FftError {
  let sums = @window.overlap_sum(config.window[:], config.hop, squared=true)
  let mut min = sums[0]
  for v in sums {
    if v < min {
      min = v
    }
  }
  guard min > nola_tolerance else { raise @fft.NolaViolated(min~) }
}

///|
/// The per-frame synthesis: unscale, inverse transform, window.
priv struct Synthesis {
  config : StftConfig
  real : @fft.RealPlan
  spectrum : FixedArray[Double]
  frame : FixedArray[Double]
  unfactor : Double
}

///|
fn Synthesis::new(config : StftConfig) -> Synthesis raise @fft.FftError {
  let n = config.fft_len
  {
    config,
    real: @fft.RealPlan::new(n),
    spectrum: FixedArray::make(2 * (n / 2 + 1), 0.0),
    frame: FixedArray::make(n, 0.0),
    unfactor: 1.0 / config.factor(),
  }
}

///|
/// Adds the windowed inverse of the frame at `src[at:]` (bins complex
/// values) into `acc` and the squared window into `wsum`, starting at
/// `start`.
fn Synthesis::run(
  self : Synthesis,
  src : ArrayView[Double],
  at : Int32,
  acc : MutArrayView[Double],
  wsum : MutArrayView[Double],
  start : Int32,
) -> Unit raise @fft.FftError {
  let c = self.config
  let half = c.fft_len / 2
  for i in 0..<(2 * (half + 1)) {
    self.spectrum[i] = src[at + i] * self.unfactor
  }
  self.real.inverse(self.spectrum[:], self.frame)
  let off = c.offset()
  for j, w in c.window {
    acc[start + off + j] = acc[start + off + j] + self.frame[off + j] * w
    wsum[start + off + j] = wsum[start + off + j] + w * w
  }
}

///|
#inline
fn normalised(acc : Double, wsum : Double) -> Double {
  if wsum > nola_tolerance {
    acc / wsum
  } else {
    acc
  }
}

///|
/// The least-squares inverse by weighted overlap-add, as SciPy's `istft`
/// and librosa's: the boundary is trimmed from both ends; `length` instead
/// takes that many samples after the leading boundary, zero-padding if
/// short (librosa's `length`). The spectrogram must be one-sided (from
/// real samples) and have the configuration's fft_len; a two-sided one is
/// inverted by `istft_complex`. Raises `NolaViolated` when the window and
/// hop cannot recover the signal.
pub fn istft(
  spectrogram : Spectrogram,
  config : StftConfig,
  length? : Int32,
) -> FixedArray[Double] raise @fft.FftError {
  guard spectrogram.onesided else {
    raise @fft.InvalidParameter(
      name="spectrogram",
      reason="two-sided (all fft_len frequencies); invert it with istft_complex",
    )
  }
  check_inverse(spectrogram, config, length)
  let frames = spectrogram.frames
  let total = span(frames, config)
  let acc = FixedArray::make(total, 0.0)
  let wsum = FixedArray::make(total, 0.0)
  let synthesis = Synthesis::new(config)
  for t in 0..<frames {
    synthesis.run(
      spectrogram.data[:],
      2 * t * spectrogram.bins,
      acc.mut_view(),
      wsum.mut_view(),
      t * config.hop,
    )
  }
  trimmed(acc, wsum, config, length, 1)
}

///|
/// The inverse of `stft_complex`: interleaved complex samples, by the same
/// weighted overlap-add as `istft` (SciPy's `istft` with
/// `input_onesided=False`). The spectrogram must be two-sided.
pub fn istft_complex(
  spectrogram : Spectrogram,
  config : StftConfig,
  length? : Int32,
) -> FixedArray[Double] raise @fft.FftError {
  guard !spectrogram.onesided else {
    raise @fft.InvalidParameter(
      name="spectrogram",
      reason="one-sided, so from real samples; invert it with istft",
    )
  }
  check_inverse(spectrogram, config, length)
  let n = config.fft_len
  let frames = spectrogram.frames
  let total = span(frames, config)
  let acc = FixedArray::make(2 * total, 0.0)
  let wsum = FixedArray::make(total, 0.0)
  let plan = @fft.ComplexPlan::new(n)
  let frame = FixedArray::make(2 * n, 0.0)
  let unfactor = 1.0 / config.factor()
  let off = config.offset()
  for t in 0..<frames {
    for i in 0..<(2 * n) {
      frame[i] = spectrogram.data[2 * t * n + i] * unfactor
    }
    plan.inverse(frame)
    for j, w in config.window {
      let k = t * config.hop + off + j
      acc[2 * k] = acc[2 * k] + frame[2 * (off + j)] * w
      acc[2 * k + 1] = acc[2 * k + 1] + frame[2 * (off + j) + 1] * w
      wsum[k] = wsum[k] + w * w
    }
  }
  trimmed(acc, wsum, config, length, 2)
}

///|
/// What both inverses check before any work.
fn check_inverse(
  spectrogram : Spectrogram,
  config : StftConfig,
  length : Int32?,
) -> Unit raise @fft.FftError {
  guard spectrogram.fft_len == config.fft_len else {
    raise @fft.InvalidParameter(
      name="spectrogram",
      reason="fft_len \{spectrogram.fft_len} for a configuration of \{config.fft_len}",
    )
  }
  if length is Some(n) && n < 0 {
    raise @fft.InvalidParameter(name="length", reason="negative: \{n}")
  }
  check_nola(config)
}

///|
/// Samples the overlap-added frames span, boundary included.
fn span(frames : Int32, config : StftConfig) -> Int32 {
  if frames == 0 {
    0
  } else {
    (frames - 1) * config.hop + config.extent()
  }
}

///|
/// The normalised overlap-add without its boundary, or `length` samples
/// after the leading boundary; `width` values per sample.
fn trimmed(
  acc : FixedArray[Double],
  wsum : FixedArray[Double],
  config : StftConfig,
  length : Int32?,
  width : Int32,
) -> FixedArray[Double] {
  let total = wsum.length()
  let b = config.boundary
  let len = match length {
    Some(n) => n
    None => if total > 2 * b { total - 2 * b } else { 0 }
  }
  FixedArray::makei(len * width, i => {
    let k = b + i / width
    if k < total {
      normalised(acc[b * width + i], wsum[k])
    } else {
      0.0
    }
  })
}

///|
/// An STFT over samples that arrive in pieces, with the contract of the
/// codecs' `step`: the output receives whole frames of 2·bins values, in
/// the order `stft` gives them, and the result does not depend on how the
/// input is split. As in gaato/codec_image, which writes whole rows,
/// `NeedMoreOutput` means the next frame does not fit, and a call with
/// `room_needed()` values of room always makes progress or returns
/// `NeedMoreInput`. `Spectrogram::from_frames` makes a spectrogram of what
/// was written. Periodic boundary padding needs the whole signal and is
/// refused.
struct StftStream {
  config : StftConfig
  analysis : Analysis
  /// The last boundary + 1 raw samples, indexed by raw index modulo its
  /// length; before the left boundary is built it holds all of them.
  ring : FixedArray[Double]
  /// Padded samples from padded index `base`.
  mut pending : Array[Double]
  mut base : Int32
  mut raw : Int32
  mut started : Bool
  mut finished : Bool
  mut total_frames : Int32
  mut next_frame : Int32
  mut consumed : Int32
  mut produced : Int32
}

///|
/// A stream for `config`; raises for periodic boundary padding.
pub fn StftStream::new(config : StftConfig) -> StftStream raise @fft.FftError {
  if config.boundary > 0 && config.padding == Periodic {
    raise @fft.InvalidParameter(
      name="config",
      reason="periodic boundary padding needs the whole signal; use stft",
    )
  }
  {
    config,
    analysis: Analysis::new(config),
    ring: FixedArray::make(config.boundary + 1, 0.0),
    pending: [],
    base: 0,
    raw: 0,
    started: false,
    finished: false,
    total_frames: 0,
    next_frame: 0,
    consumed: 0,
    produced: 0,
  }
}

///|
/// Raw sample j, which must be among the last boundary + 1 (or the whole
/// signal so far, when it is no longer).
fn StftStream::raw_at(self : StftStream, j : Int32) -> Double {
  self.ring[j % self.ring.length()]
}

///|
/// Writes the left boundary from the samples in the ring. `n` is the
/// signal's length when it is already known to be that short.
fn StftStream::start(self : StftStream, n : Int32) -> Unit {
  let b = self.config.boundary
  let pending = []
  for i in -b..<0 {
    pending.push(
      match source_index(n, i, self.config.padding) {
        Some(j) => self.raw_at(j)
        None => 0.0
      },
    )
  }
  for j in 0..<self.raw {
    pending.push(self.raw_at(j))
  }
  self.pending = pending
  self.base = 0
  self.started = true
}

///|
/// The end of the input: the right boundary and the end zeros.
fn StftStream::finish(self : StftStream) -> Unit {
  let n = self.raw
  if !self.started {
    self.start(n)
  }
  let b = self.config.boundary
  for i in n..<(n + b) {
    self.pending.push(
      match source_index(n, i, self.config.padding) {
        Some(j) => self.raw_at(j)
        None => 0.0
      },
    )
  }
  let core = n + 2 * b
  for _ in 0..<self.config.end_zeros(core) {
    self.pending.push(0.0)
  }
  self.total_frames = self.config.frame_count(
    core + self.config.end_zeros(core),
  )
  self.finished = true
}

///|
fn StftStream::frame_ready(self : StftStream) -> Bool {
  if self.finished {
    self.next_frame < self.total_frames
  } else {
    self.started &&
    self.next_frame * self.config.hop + self.config.extent() <=
    self.base + self.pending.length()
  }
}

///|
/// Drops pending samples no later frame reads, once they are half of it.
fn StftStream::compact(self : StftStream) -> Unit {
  let keep_from = self.next_frame * self.config.hop - self.base
  if keep_from > 0 && 2 * keep_from >= self.pending.length() {
    self.pending = self.pending[keep_from:].to_array()
    self.base = self.base + keep_from
  }
}

///|
/// Consumes samples and writes whole frames; see the type's contract.
/// `end` says the input is complete.
pub fn StftStream::step(
  self : StftStream,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  self.consumed = 0
  self.produced = 0
  let width = 2 * self.config.bins()
  let b = self.config.boundary
  for ;; {
    if self.frame_ready() {
      guard output.length() - self.produced >= width else {
        return NeedMoreOutput
      }
      self.analysis.run(
        self.pending[:],
        self.next_frame * self.config.hop - self.base,
        output,
        self.produced,
      )
      self.produced = self.produced + width
      self.next_frame = self.next_frame + 1
      self.compact()
      continue
    }
    if self.finished {
      return Done
    }
    if self.consumed < input.length() {
      let v = input[self.consumed]
      self.consumed = self.consumed + 1
      self.ring[self.raw % self.ring.length()] = v
      self.raw = self.raw + 1
      if self.started {
        self.pending.push(v)
      } else if self.raw == b + 1 {
        self.start(self.raw + 1)
      }
      continue
    }
    if end {
      self.finish()
      continue
    }
    return NeedMoreInput
  }
}

///|
/// The values one frame takes in the output, 2·bins: less room than this
/// makes no progress.
pub fn StftStream::room_needed(self : StftStream) -> Int32 {
  2 * self.config.bins()
}

///|
/// The input samples the last `step` consumed.
pub fn StftStream::last_consumed(self : StftStream) -> Int32 {
  self.consumed
}

///|
/// The output values the last `step` wrote.
pub fn StftStream::last_produced(self : StftStream) -> Int32 {
  self.produced
}

///|
/// Forgets all input, ready for a new stream with the same plan.
pub fn StftStream::reset(self : StftStream) -> Unit {
  self.ring.fill(0.0)
  self.pending = []
  self.base = 0
  self.raw = 0
  self.started = false
  self.finished = false
  self.total_frames = 0
  self.next_frame = 0
  self.consumed = 0
  self.produced = 0
}

///|
/// The inverse STFT over frames that arrive in pieces: input is frames of
/// 2·bins values (split anywhere), output is samples, the same as `istft`
/// without `length`. The configuration must be one-sided: the frames are
/// those of real samples. An error sticks, as the codecs' do: every later
/// call raises it again, consuming and writing nothing, until `reset`.
struct IstftStream {
  config : StftConfig
  synthesis : Synthesis
  frame : FixedArray[Double]
  mut filled : Int32
  /// Overlap-add sums from padded index `base`.
  mut acc : Array[Double]
  mut wsum : Array[Double]
  mut base : Int32
  mut frames : Int32
  /// The next padded index to write out.
  mut next : Int32
  mut done : Bool
  mut failed : @fft.FftError?
  mut consumed : Int32
  mut produced : Int32
}

///|
/// A stream for a one-sided `config` that passes the NOLA condition.
pub fn IstftStream::new(config : StftConfig) -> IstftStream raise @fft.FftError {
  guard config.onesided else {
    raise @fft.InvalidParameter(
      name="config",
      reason="two-sided: the inverse stream takes the one-sided frames of real samples",
    )
  }
  check_nola(config)
  {
    config,
    synthesis: Synthesis::new(config),
    frame: FixedArray::make(2 * config.bins(), 0.0),
    filled: 0,
    acc: [],
    wsum: [],
    base: 0,
    frames: 0,
    next: config.boundary,
    done: false,
    failed: None,
    consumed: 0,
    produced: 0,
  }
}

///|
fn IstftStream::add_frame(self : IstftStream) -> Unit raise @fft.FftError {
  let start = self.frames * self.config.hop
  let need = start + self.config.extent() - self.base
  while self.acc.length() < need {
    self.acc.push(0.0)
    self.wsum.push(0.0)
  }
  self.synthesis.run(
    self.frame[:],
    0,
    self.acc.mut_view(),
    self.wsum.mut_view(),
    start - self.base,
  )
  self.frames = self.frames + 1
  self.filled = 0
}

///|
/// Padded samples before this index are final.
fn IstftStream::final_end(self : IstftStream, end : Bool) -> Int32 {
  if self.frames == 0 {
    return self.config.boundary
  }
  let b = self.config.boundary
  let last_end = (self.frames - 1) * self.config.hop + self.config.extent() - b
  if end {
    last_end
  } else {
    let ready = self.frames * self.config.hop + self.config.offset()
    if ready < last_end {
      ready
    } else {
      last_end
    }
  }
}

///|
/// Consumes frame values and writes the samples they complete; see the
/// type's contract. `end` says the input is complete.
pub fn IstftStream::step(
  self : IstftStream,
  input : ArrayView[Double],
  output : MutArrayView[Double],
  end~ : Bool,
) -> @fft.Status raise @fft.FftError {
  self.consumed = 0
  self.produced = 0
  if self.failed is Some(e) {
    raise e
  }
  if self.done {
    return Done
  }
  for ;; {
    let limit = self.final_end(end && self.consumed == input.length())
    if self.next < limit {
      guard self.produced < output.length() else { return NeedMoreOutput }
      let k = self.next - self.base
      output[self.produced] = normalised(self.acc[k], self.wsum[k])
      self.produced = self.produced + 1
      self.next = self.next + 1
      continue
    }
    if self.consumed < input.length() {
      self.frame[self.filled] = input[self.consumed]
      self.consumed = self.consumed + 1
      self.filled = self.filled + 1
      if self.filled == self.frame.length() {
        self.add_frame()
        // Keep what the next frame adds into: it starts at
        // frames·hop + offset, which can lie before `next` (the leading
        // boundary is not a multiple of the hop).
        let upcoming = self.frames * self.config.hop + self.config.offset()
        let keep_from = if upcoming < self.next { upcoming } else { self.next }
        let drop = keep_from - self.base
        if drop > 0 && 2 * drop >= self.acc.length() {
          self.acc = self.acc[drop:].to_array()
          self.wsum = self.wsum[drop:].to_array()
          self.base = self.base + drop
        }
      }
      continue
    }
    if end {
      guard self.filled == 0 else {
        let e = @fft.InvalidParameter(
          name="input",
          reason="ended inside a frame of \{self.frame.length()} values",
        )
        self.failed = Some(e)
        raise e
      }
      self.done = true
      return Done
    }
    return NeedMoreInput
  }
}

///|
/// The input values the last `step` consumed.
pub fn IstftStream::last_consumed(self : IstftStream) -> Int32 {
  self.consumed
}

///|
/// The output samples the last `step` wrote.
pub fn IstftStream::last_produced(self : IstftStream) -> Int32 {
  self.produced
}

///|
/// Forgets all input, ready for a new stream with the same plan.
pub fn IstftStream::reset(self : IstftStream) -> Unit {
  self.filled = 0
  self.acc = []
  self.wsum = []
  self.base = 0
  self.frames = 0
  self.next = self.config.boundary
  self.done = false
  self.failed = None
  self.consumed = 0
  self.produced = 0
}
