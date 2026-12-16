///|
/// Lengths: powers of 2, 3, 5, 7, a mixed length, primes on both sides of
/// the Bluestein threshold (100) and a large prime.
let lengths : Array[Int32] = [
  1024, 65536, 1048576, 6561, 15625, 16807, 15015, 97, 101, 1009, 10007,
]

///|
test "complex forward" (b : @bench.T) {
  for n in lengths {
    let plan = @fft.ComplexPlan::new(n) catch { _ => abort("plan") }
    let buf = samples(2 * n)
    b.bench(name="complex n=\{n}", () => {
      plan.forward(buf, norm=Ortho) catch {
        _ => abort("forward")
      }
      b.keep(buf[0])
    })
  }
}

///|
fn samples(n : Int32) -> FixedArray[Double] {
  FixedArray::makei(n, i => ((i * 7919 + 13) % 1021).to_double() / 512.0 - 1.0)
}

///|
test "real plans" (b : @bench.T) {
  for
    n in [
      1024, 2048, 4096, 8192, 16384, 32768, 65536, 1000, 3840, 48000, 1048576, 6561,
      1009,
    ] {
    let plan = @fft.RealPlan::new(n) catch { _ => abort("plan") }
    let x = samples(n)
    let out = FixedArray::make(2 * (n / 2 + 1), 0.0)
    b.bench(name="real n=\{n}", () => {
      plan.forward(x[:], out) catch {
        _ => abort("forward")
      }
      b.keep(out[0])
    })
    let back = FixedArray::make(n, 0.0)
    b.bench(name="inverse n=\{n}", () => {
      plan.inverse(out[:], back) catch {
        _ => abort("inverse")
      }
      b.keep(back[0])
    })
  }
}

///|
test "real streams" (b : @bench.T) {
  // A centred Hann window gives 33 frames for 32 hops of input.
  let config = @stft.StftConfig::scipy(segment=2048, overlap=1536) catch {
    _ => abort("config")
  }
  let stream = @stft.StftStream::new(config) catch { _ => abort("stream") }
  let input = samples(32 * 512)
  let frames = FixedArray::make(33 * stream.room_needed(), 0.0)
  b.bench(name="stft n=2048 hop=512", () => {
    stream.reset()
    let status = stream.step(input[:], frames.mut_view(), end=true) catch {
      _ => abort("stft")
    }
    guard status == Done && stream.last_produced() == frames.length() else {
      abort("incomplete STFT")
    }
    b.keep(frames[0])
  })
  // One full block per step. The filter spectrum is computed only once.
  let filter = @conv.OverlapSave::new(samples(513)[:], block=3584) catch {
    _ => abort("filter")
  }
  let block = samples(3584)
  let output = FixedArray::make(3584, 0.0)
  b.bench(name="overlap-save taps=513 block=3584", () => {
    let _ = filter.step(block[:], output.mut_view(), end=false) catch {
      _ => abort("overlap-save")
    }
    guard filter.last_produced() == output.length() else {
      abort("incomplete block")
    }
    b.keep(output[0])
  })
}
