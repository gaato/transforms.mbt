# gaato/wavelet_cwt

Continuous wavelet and Stockwell transforms for MoonBit, on
[gaato/fft](https://github.com/gaato/transforms.mbt/tree/main/fft):
PyWavelets' continuous families and MATLAB's analytic wavelets (analytic
Morlet, generalized Morse, bump), scales and frequencies, the cone of
influence and the inverse transform.

> **Status**: pre-release; not on mooncakes.io yet. The public types are in
> place; the transforms have no bodies yet and stop with `...` when called.

## Install

Once the module is published:

```sh
moon add gaato/wavelet_cwt
```

## Example

A scalogram can be built from values, edited and copied out, so a masked
transform can be inverted:

```mbt check
///|
test "a scalogram of two scales and two samples" {
  let s = @wavelet_cwt.Scalogram::from_scale_major(
    [1.0, 2, 3, 4, 5, 6, 7, 8][:],
    scales=[1.0, 2.0][:],
    frequencies=[0.5, 0.25][:],
  )
  s.set(0, 1, (0.0, 0.0))
  debug_inspect(s.at(1, 0), content="(5, 6)")
}
```

## What a caller should know

- **Two conventions.** `cwt` uses the FFT and L2 normalisation (Torrence
  and Compo); `cwt_pywavelets` reproduces `pywt.cwt` exactly.
- **The Stockwell transform** lives in the `stockwell` package, with its
  exact inverse.
- **Errors.** Every misuse raises `CwtError` when the call starts, from
  both packages.

The reasons behind these choices are in
[DESIGN.md](https://github.com/gaato/transforms.mbt/blob/main/wavelet_cwt/DESIGN.md).

## License

[Apache-2.0](https://github.com/gaato/transforms.mbt/blob/main/wavelet_cwt/LICENSE)
