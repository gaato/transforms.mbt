///|
fn signal(n : Int32, offset : Int32) -> FixedArray[Double] {
  FixedArray::makei(n, i => {
    (((i + offset) * 7919 + 13) % 1021).to_double() / 512.0 - 1.0
  })
}

///|
fn tree() -> @packet.WaveletPacket raise {
  @packet.WaveletPacket::new(
    signal(24, 29)[:],
    @wavelet.Wavelet::named("db2"),
    max_level=3,
  )
}

///|
test "nodes match PyWavelets" {
  let wp = tree()
  for case in packet_nodes {
    let (path, want) = case
    let got = wp.get(path)
    assert_eq(got.length(), want.length(), msg=path)
    for i in 0..<got.length() {
      assert_true(
        (got[i] - want[i]).abs() <= 1.0e-14 * @cmp.maximum(1.0, want[i].abs()),
        msg="\{path}[\{i}]",
      )
    }
  }
}

///|
test "paths in natural and frequency order" {
  let wp = tree()
  debug_inspect(
    wp.paths(2),
    content=(
      #|["aa", "ad", "da", "dd"]
    ),
  )
  assert_eq(wp.paths(3, order=Frequency), packet_frequency_order)
  debug_inspect(wp.paths(0), content="[\"\"]")
}

///|
test "reconstruct gives the signal back, and set changes it" {
  let wp = tree()
  let x = signal(24, 29)
  ignore(wp.get("aad"))
  ignore(wp.get("dda"))
  let y = wp.reconstruct()
  for i in 0..<24 {
    assert_true((y[i] - x[i]).abs() <= 1.0e-12)
  }
  let d = wp.get("d")
  wp.set("d", FixedArray::make(d.length(), 0.0)[:])
  let low = wp.reconstruct()
  let w = @wavelet.Wavelet::named("db2")
  let (a, _) = @wavelet.dwt(x[:], w)
  let want = @wavelet.idwt(Some(a[:]), None, w)
  for i in 0..<24 {
    assert_true((low[i] - want[i]).abs() <= 1.0e-12)
  }
}

///|
test "paths are checked" {
  let wp = tree()
  let bad = try wp.get("ax") catch {
    e => Some(e)
  } noraise {
    _ => None
  }
  assert_true(bad is Some(InvalidParameter(name="path", ..)))
  let deep = try wp.get("aaaa") catch {
    e => Some(e)
  } noraise {
    _ => None
  }
  assert_true(deep is Some(InvalidLevel(level=4, max=3)))
}
