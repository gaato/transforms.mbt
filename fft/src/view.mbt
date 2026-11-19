///|
/// How to make and read a caller's complex type. A record of functions
/// rather than a trait, so anyone can write one for any type: a trait could
/// be implemented only by this module or by the type's owner.
pub(all) struct ComplexCodec[C] {
  make : (Double, Double) -> C
  re : (C) -> Double
  im : (C) -> Double
}

///|
/// Complex values as `(re, im)` tuples.
pub let tuple_codec : ComplexCodec[(Double, Double)] = {
  make: (re, im) => (re, im),
  re: z => z.0,
  im: z => z.1,
}

///|
/// Interleaved complex values seen as a caller's type, without copying.
/// For moving values in and out at a boundary. Every `v[k]` calls the
/// codec's functions, which Wasm backends do not inline: loops over many
/// values belong on the interleaved array itself.
struct ComplexView[C] {
  buf : FixedArray[Double]
  offset : Int32
  len : Int32
  codec : ComplexCodec[C]
}

///|
/// Views `len` complex values of `buf` from complex index `offset` (to the
/// end when `len` is omitted).
pub fn[C] view(
  buf : FixedArray[Double],
  codec : ComplexCodec[C],
  offset~ : Int32 = 0,
  len? : Int32,
) -> ComplexView[C] raise FftError {
  guard offset >= 0 else {
    raise InvalidParameter(name="offset", reason="negative: \{offset}")
  }
  let len = match len {
    Some(len) => {
      guard len >= 0 else {
        raise InvalidParameter(name="len", reason="negative: \{len}")
      }
      len
    }
    None => buf.length() / 2 - offset
  }
  if len < 0 || 2 * (offset + len) > buf.length() {
    raise BufferTooShort(needed=2 * (offset + len), got=buf.length())
  }
  { buf, offset, len, codec, }
}

///|
/// The number of complex values in view.
pub fn[C] ComplexView::length(self : ComplexView[C]) -> Int32 {
  self.len
}

///|
/// The k-th complex value as the caller's type; aborts outside the view.
#alias("_[_]")
pub fn[C] ComplexView::get(self : ComplexView[C], k : Int32) -> C {
  guard k >= 0 && k < self.len else { abort("index out of bounds") }
  let i = 2 * (self.offset + k)
  (self.codec.make)(self.buf[i], self.buf[i + 1])
}

///|
/// Writes the k-th complex value; aborts outside the view.
#alias("_[_]=_")
pub fn[C] ComplexView::set(self : ComplexView[C], k : Int32, z : C) -> Unit {
  guard k >= 0 && k < self.len else { abort("index out of bounds") }
  let i = 2 * (self.offset + k)
  self.buf[i] = (self.codec.re)(z)
  self.buf[i + 1] = (self.codec.im)(z)
}

///|
/// Copies interleaved values out as the caller's type.
pub fn[C] to_array(x : ArrayView[Double], codec : ComplexCodec[C]) -> Array[C] {
  Array::makei(x.length() / 2, k => (codec.make)(x[2 * k], x[2 * k + 1]))
}

///|
/// Copies the caller's values into a new interleaved array.
pub fn[C] from_array(
  xs : ArrayView[C],
  codec : ComplexCodec[C],
) -> FixedArray[Double] {
  FixedArray::makei(2 * xs.length(), i => {
    let z = xs[i / 2]
    if i % 2 == 0 {
      (codec.re)(z)
    } else {
      (codec.im)(z)
    }
  })
}
