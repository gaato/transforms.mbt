# transforms.mbt

Transforms on uniform grids for MoonBit, one module per family.

| Module | Contents |
|---|---|
| [`gaato/fft`](fft) | Complex and real FFTs of any length, DCT/DST I–IV, MDCT, windows, STFT, FFT convolution |
| [`gaato/wavelet`](wavelet) | Discrete wavelets: the PyWavelets families, DWT, multilevel and stationary transforms, MRA, N-D, packets, lifting |
| [`gaato/wavelet_cwt`](wavelet_cwt) | Continuous wavelet and Stockwell transforms |

Under design. The FFT kernel and the complex, real and N-D transforms of
`gaato/fft` work; the rest has its public types and no bodies yet. See
[`DESIGN.md`](DESIGN.md) and each module's `DESIGN.md`.
