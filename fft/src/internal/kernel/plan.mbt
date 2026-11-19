///|
/// One stage of a mixed-radix transform.
#derive(Eq, Debug)
pub(all) enum Pass {
  Radix2
  Radix3
  Radix4
  Radix5
  Radix7
  /// A generic odd radix, O(r²) per butterfly; used up to the Bluestein
  /// threshold.
  Odd(Int32)
}

///|
/// Above this largest prime factor a length goes through Bluestein instead
/// of a generic odd pass. Set from measurements.
pub let bluestein_threshold : Int32 = 100

///|
/// The passes for n, radix 4 first, or `None` when its largest prime factor
/// is above `bluestein_threshold`.
pub fn factorize(n : Int32) -> Array[Pass]? {
  ignore(n)
  ...
}

///|
/// The smallest m ≥ n whose factorization needs no Bluestein, preferring
/// the fast radices.
pub fn next_smooth(n : Int32) -> Int32 {
  ignore(n)
  ...
}

///|
/// A Stockham auto-sort transform of n complex values: each pass reads one
/// buffer and writes the other, so no bit-reversal permutation is needed and
/// memory is read in order. `sign` is -1 forward and +1 inverse. Returns
/// whichever of `src` and `dst` holds the result. No scaling.
pub fn[T : Real] stockham(
  src : FixedArray[T],
  dst : FixedArray[T],
  n : Int32,
  passes : ArrayView[Pass],
  twiddles : FixedArray[T],
  sign : Int32,
) -> FixedArray[T] {
  ignore((src, dst, n, passes, twiddles, sign))
  ...
}

///|
/// Bluestein's algorithm: a length-n DFT as a convolution of length
/// m = next_smooth(2n - 1), done with the Stockham kernel.
pub struct Bluestein[T] {
  n : Int32
  m : Int32
  chirp : FixedArray[T]
  /// The FFT of the conjugate chirp, length m, precomputed.
  kernel : FixedArray[T]
  passes : Array[Pass]
  twiddles : FixedArray[T]
}

///|
pub fn[T : Real] Bluestein::new(n : Int32) -> Bluestein[T] {
  ignore(n)
  ...
}

///|
/// Transforms `buf` (n interleaved values) in place, using `work` (at least
/// 4m scalars) as scratch.
pub fn[T : Real] Bluestein::run(
  self : Bluestein[T],
  buf : FixedArray[T],
  work : FixedArray[T],
  sign : Int32,
) -> Unit {
  ignore((self, buf, work, sign))
  ...
}
