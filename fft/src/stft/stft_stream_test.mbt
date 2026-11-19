///|
/// Feeds `x` to a StftStream `piece` samples at a time into an output of
/// `room` values, as codecs' `decode_in_pieces`; returns everything written.
fn stream_stft(
  config : @stft.StftConfig,
  x : FixedArray[Double],
  piece : Int32,
  room : Int32,
) -> Array[Double] raise {
  let s = @stft.StftStream::new(config)
  let out = FixedArray::make(room, 0.0)
  let got = []
  let mut pos = 0
  for ;; {
    let stop = @cmp.minimum(pos + piece, x.length())
    let last = stop == x.length()
    let mut rest = x[pos:stop]
    for ;; {
      let status = s.step(rest, out.mut_view(), end=last)
      rest = rest[s.last_consumed():]
      for i in 0..<s.last_produced() {
        got.push(out[i])
      }
      match status {
        Done => return got
        NeedMoreOutput => continue
        NeedMoreInput => break
      }
    }
    pos = stop
  }
}

///|
/// The same for an IstftStream over frame values.
fn stream_istft(
  config : @stft.StftConfig,
  frames : Array[Double],
  piece : Int32,
  room : Int32,
) -> Array[Double] raise {
  let s = @stft.IstftStream::new(config)
  let out = FixedArray::make(room, 0.0)
  let got = []
  let mut pos = 0
  for ;; {
    let stop = @cmp.minimum(pos + piece, frames.length())
    let last = stop == frames.length()
    let mut rest = frames[pos:stop]
    for ;; {
      let status = s.step(rest, out.mut_view(), end=last)
      rest = rest[s.last_consumed():]
      for i in 0..<s.last_produced() {
        got.push(out[i])
      }
      match status {
        Done => return got
        NeedMoreOutput => continue
        NeedMoreInput => break
      }
    }
    pos = stop
  }
}

///|
fn frame_major(s : @stft.Spectrogram) -> Array[Double] {
  let out = []
  for t in 0..<s.frames() {
    for k in 0..<s.bins() {
      let (re, im) = s.at(t, k)
      out.push(re)
      out.push(im)
    }
  }
  out
}

///|
fn same_bits(a : Array[Double], b : ArrayView[Double]) -> Bool {
  a.length() == b.length() &&
  a
  .iter()
  .zip(b.iter())
  .all(p => p.0.reinterpret_as_uint64() == p.1.reinterpret_as_uint64())
}

///|
fn stream_configs() -> Array[@stft.StftConfig] raise {
  [
    @stft.StftConfig::scipy(segment=64),
    @stft.StftConfig::scipy(segment=50, overlap=30, fft_len=64),
    @stft.StftConfig::librosa(fft_len=64, win_len=50, hop=10, padding=Reflect),
    @stft.StftConfig::librosa(fft_len=32, padding=Symmetric),
    @stft.StftConfig::librosa(fft_len=33, padding=Edge),
  ]
}

///|
test "streamed STFT equals stft whatever the split" {
  let long = signal()
  let signals = [
    long,
    FixedArray::makei(5, i => long[i]),
    FixedArray::make(0, 0.0),
  ]
  for c, config in stream_configs() {
    for x in signals {
      let whole = frame_major(@stft.stft(x[:], config))
      let frame = 2 *
        (if config.onesided { config.fft_len / 2 + 1 } else { config.fft_len })
      for piece in [1, 7, 16, @cmp.maximum(x.length(), 1)] {
        for room in [frame, frame * 7 / 2, 1 << 16] {
          let got = stream_stft(config, x, piece, room)
          assert_true(
            same_bits(got, whole[:]),
            msg="config \{c}, \{x.length()} samples, pieces of \{piece}, room \{room}",
          )
        }
      }
    }
  }
}

///|
test "streamed inverse equals istft whatever the split" {
  for c, config in stream_configs() {
    let s = @stft.stft(signal()[:], config)
    let whole = @stft.istft(s, config)
    let frames = frame_major(s)
    for piece in [1, 13, frames.length()] {
      for room in [1, 17, 1 << 16] {
        let got = stream_istft(config, frames, piece, room)
        assert_true(
          same_bits(got, whole[:]),
          msg="config \{c}, pieces of \{piece}, room \{room}",
        )
      }
    }
  }
}

///|
test "istft undoes stft" {
  let x = signal()
  for config in stream_configs() {
    let y = @stft.istft(@stft.stft(x[:], config), config, length=x.length())
    let mut gap = 0.0
    for i in 0..<x.length() {
      gap = @cmp.maximum(gap, (x[i] - y[i]).abs())
    }
    assert_true(gap < 1.0e-14, msg="gap \{gap}")
  }
}

///|
test "conditions that cannot hold are refused" {
  let refused = try {
    ignore(
      @stft.StftStream::new(
        @stft.StftConfig::librosa(fft_len=32, padding=Periodic),
      ),
    )
    None
  } catch {
    e => Some(e)
  }
  assert_true(refused is Some(_))
  // A hop longer than the window leaves samples no frame covers.
  let gappy = @stft.StftConfig::new(
    window=@window.make(Hann, 16, Periodic),
    hop=20,
  )
  let nola = try {
    ignore(@stft.istft(@stft.stft(signal()[:], gappy), gappy))
    None
  } catch {
    e => Some(e)
  }
  assert_true(nola is Some(NolaViolated(..)))
}

///|
test "a frame stream says how much room a frame needs" {
  let config = @stft.StftConfig::scipy(segment=16)
  let s = @stft.StftStream::new(config)
  let x = signal()
  let small = FixedArray::make(s.room_needed() - 1, 0.0)
  let mut rest = x[:]
  // Less room than a frame makes no progress once a frame is ready.
  let first = s.step(rest, small.mut_view(), end=true)
  rest = rest[s.last_consumed():]
  assert_eq(first, NeedMoreOutput)
  assert_eq(s.last_produced(), 0)
  let room = FixedArray::make(s.room_needed(), 0.0)
  let got = []
  for ;; {
    let status = s.step(rest, room.mut_view(), end=true)
    rest = rest[s.last_consumed():]
    assert_true(s.last_produced() > 0 || status == Done)
    for i in 0..<s.last_produced() {
      got.push(room[i])
    }
    if status == Done {
      break
    }
  }
  // What the stream wrote is a spectrogram equal to the one-shot result.
  let streamed = @stft.Spectrogram::from_frames(got[:], fft_len=16)
  assert_true(
    same_bits(
      Array::from_iter(streamed.to_frames().iter()),
      @stft.stft(x[:], config).to_frames()[:],
    ),
  )
}

///|
test "an inverse stream's error sticks until reset" {
  let config = @stft.StftConfig::scipy(segment=16)
  let s = @stft.IstftStream::new(config)
  let out = FixedArray::make(1000, 0.0)
  let partial = FixedArray::make(5, 0.0)
  let step = (input : ArrayView[Double], end : Bool) => {
    try s.step(input, out.mut_view(), end~) catch {
      e => Some(e)
    } noraise {
      _ => None
    }
  }
  assert_true(
    step(partial[:], true) is Some(InvalidParameter(name="input", ..)),
  )
  assert_eq(s.last_consumed(), 5)
  assert_true(
    step(partial[:], false) is Some(InvalidParameter(name="input", ..)),
  )
  assert_eq(s.last_consumed(), 0)
  s.reset()
  assert_true(step(partial[:], false) is None)
  let two_sided = @stft.StftConfig::new(
    window=@window.make(Hann, 16, Periodic),
    hop=4,
    onesided=false,
  )
  let refused = try {
    ignore(@stft.IstftStream::new(two_sided))
    None
  } catch {
    e => Some(e)
  }
  assert_true(refused is Some(InvalidParameter(name="config", ..)))
}
