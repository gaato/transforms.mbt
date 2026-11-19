# gaato/wavelet

Discrete wavelet transforms for MoonBit with PyWavelets' families and
conventions: Daubechies, symlets, coiflets, biorthogonal and discrete Meyer
wavelets; DWT, multilevel, stationary and N-dimensional transforms,
multiresolution analysis, wavelet packets and thresholding.

> **Status**: pre-release; not on mooncakes.io yet. The public types are in
> place; the transforms have no bodies yet and stop with `...` when called.

## Install

Once the module is published:

```sh
moon add gaato/wavelet
```

## Example

N-dimensional data is a `Grid`: a shape and row-major values, checked when
it is built.

```mbt check
///|
test "a grid holds one value per cell" {
  let image = @wavelet.Grid::new([2, 3][:], [1.0, 2, 3, 4, 5, 6][:])
  debug_inspect(image.shape, content="<FixedArray: [2, 3]>")
}
```

## What a caller should know

- **PyWavelets' conventions.** Function names, output order (coarsest
  approximation first), lengths and boundary modes follow PyWavelets;
  `Mode` documents each name that differs (PyWavelets' "constant" is
  `Edge`).
- **Results can be edited.** `Decomposition`, `SwtLevel`, `Subband` and
  `NdDecomposition` can be built and changed by the caller (to threshold
  or replace bands); the inverse transforms check that the bands fit.
- **Errors.** Every misuse raises `WaveletError` when the call starts.

The reasons behind these choices are in
[DESIGN.md](https://github.com/gaato/transforms.mbt/blob/main/wavelet/DESIGN.md).

## License

[Apache-2.0](https://github.com/gaato/transforms.mbt/blob/main/wavelet/LICENSE)
