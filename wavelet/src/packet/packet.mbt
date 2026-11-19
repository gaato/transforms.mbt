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
}

///|
/// The tree over `x`, to `max_level`, 0 ..= `dwt_max_level` (that maximum
/// when omitted).
pub fn WaveletPacket::new(
  x : ArrayView[Double],
  wavelet : @wavelet.Wavelet,
  mode~ : @wavelet.Mode = Symmetric,
  max_level? : Int32,
) -> WaveletPacket raise @wavelet.WaveletError {
  let n = x.length()
  guard n >= 1 else { raise @wavelet.InvalidLength(n) }
  let deepest = @wavelet.dwt_max_level(n, wavelet.dec_lo.length())
  let max_level = match max_level {
    None => deepest
    Some(l) => {
      guard l >= 0 && l <= deepest else {
        raise @wavelet.InvalidLevel(level=l, max=deepest)
      }
      l
    }
  }
  let nodes : Map[String, FixedArray[Double]] = Map([])
  nodes.set("", FixedArray::from_iter(x.iter()))
  { wavelet, mode, max_level, nodes, }
}

///|
/// The deepest level of the tree.
pub fn WaveletPacket::max_level(self : WaveletPacket) -> Int32 {
  self.max_level
}

///|
/// A copy of the coefficients at a path of "a" and "d", at most
/// `max_level` long, "" being the signal. Missing nodes on the way are
/// computed from their parents; a parent's other child is computed too
/// unless it is already there, so coefficients set by the caller stay.
pub fn WaveletPacket::get(
  self : WaveletPacket,
  path : String,
) -> FixedArray[Double] raise @wavelet.WaveletError {
  self.check_path(path)
  self.node(path).copy()
}

///|
/// Replaces a node's coefficients; its descendants are dropped. The nodes
/// on the way to it are computed if missing.
pub fn WaveletPacket::set(
  self : WaveletPacket,
  path : String,
  coefficients : ArrayView[Double],
) -> Unit raise @wavelet.WaveletError {
  self.check_path(path)
  guard coefficients.length() >= 1 else {
    raise @wavelet.InvalidLength(coefficients.length())
  }
  if path.length() > 0 {
    ignore(self.node(parent_of(path)))
  }
  let below = []
  for key, _ in self.nodes {
    if key.length() > path.length() && key.has_prefix(path) {
      below.push(key)
    }
  }
  for key in below {
    self.nodes.remove(key)
  }
  self.nodes.set(path, FixedArray::from_iter(coefficients.iter()))
}

///|
/// The paths of one level, 0 ..= `max_level`.
pub fn WaveletPacket::paths(
  self : WaveletPacket,
  level : Int32,
  order~ : Order = Natural,
) -> Array[String] raise @wavelet.WaveletError {
  guard level >= 0 && level <= self.max_level else {
    raise @wavelet.InvalidLevel(level~, max=self.max_level)
  }
  let mut paths = [""]
  for _ in 0..<level {
    let next = []
    match order {
      Natural =>
        for p in paths {
          next.push(p + "a")
          next.push(p + "d")
        }
      // Gray code: "a" before the level so far, "d" before it reversed.
      Frequency => {
        for p in paths {
          next.push("a" + p)
        }
        for i = paths.length() - 1; i >= 0; i = i - 1 {
          next.push("d" + paths[i])
        }
      }
    }
    paths = next
  }
  paths
}

///|
/// The signal rebuilt from the deepest nodes present: a node with a child
/// is rebuilt from its children (a missing one standing for zeros) and cut
/// to its own length; a node without is taken as it is. The tree is not
/// changed.
pub fn WaveletPacket::reconstruct(
  self : WaveletPacket,
) -> FixedArray[Double] raise @wavelet.WaveletError {
  self.rebuild("")
}

///|
fn WaveletPacket::rebuild(
  self : WaveletPacket,
  path : String,
) -> FixedArray[Double] raise @wavelet.WaveletError {
  let own = self.nodes.get(path)
  let a = path + "a"
  let d = path + "d"
  let has_a = self.nodes.contains(a)
  let has_d = self.nodes.contains(d)
  match own {
    Some(data) if !has_a && !has_d => return data.copy()
    _ => ()
  }
  let ra = if has_a { Some(self.rebuild(a)) } else { None }
  let rd = if has_d { Some(self.rebuild(d)) } else { None }
  let rec = @wavelet.idwt(
    ra.map(x => x[:]),
    rd.map(x => x[:]),
    self.wavelet,
    mode=self.mode,
  )
  let n = match own {
    Some(data) => data.length()
    None => rec.length()
  }
  guard rec.length() >= n else {
    raise @wavelet.ShapeMismatch(expected=n, got=rec.length())
  }
  FixedArray::makei(n, i => rec[i])
}

///|
/// The node at a checked path, computing missing ancestors.
fn WaveletPacket::node(
  self : WaveletPacket,
  path : String,
) -> FixedArray[Double] raise @wavelet.WaveletError {
  match self.nodes.get(path) {
    Some(data) => data
    None => {
      let parent = parent_of(path)
      let data = self.node(parent)
      let (a, d) = @wavelet.dwt(data[:], self.wavelet, mode=self.mode)
      if !self.nodes.contains(parent + "a") {
        self.nodes.set(parent + "a", a)
      }
      if !self.nodes.contains(parent + "d") {
        self.nodes.set(parent + "d", d)
      }
      self.nodes.get(path).unwrap()
    }
  }
}

///|
fn WaveletPacket::check_path(
  self : WaveletPacket,
  path : String,
) -> Unit raise @wavelet.WaveletError {
  let mut level = 0
  for c in path {
    guard c == 'a' || c == 'd' else {
      raise @wavelet.InvalidParameter(name="path", reason="only a and d")
    }
    level = level + 1
  }
  guard level <= self.max_level else {
    raise @wavelet.InvalidLevel(level~, max=self.max_level)
  }
}

///|
fn parent_of(path : String) -> String {
  let builder = StringBuilder()
  let mut remaining = path.length() - 1
  for c in path {
    if remaining == 0 {
      break
    }
    builder.write_char(c)
    remaining = remaining - 1
  }
  builder.to_string()
}
