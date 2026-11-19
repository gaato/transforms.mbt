"""Generate the STFT convention tests of gaato/fft from SciPy and librosa.

The signal is exact dyadic doubles produced by the same formula in the
tests. Each case pairs a StftConfig (written as MoonBit) with the library
call it must reproduce, and stores the library's output; the test checks the
largest difference relative to the largest magnitude. Accuracy proper is the
FFT oracle's job; this pins conventions (padding, placement, hop, scaling,
trimming).

Run: uv run --no-project --with scipy --with librosa python -I scripts/gen_fft_stft_tests.py
"""

import pathlib

import librosa
import numpy as np
import scipy.signal as sig

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "fft/src/stft/stft_oracle_test.mbt"
N = 200
X = np.array([((i * 7919 + 13) % 1021) / 512.0 - 1.0 for i in range(N)])
# The complex signal of the tests: X plus an imaginary part by a second
# dyadic formula.
Z = X + 1j * np.array([((i * 3571 + 7) % 1021) / 512.0 - 1.0 for i in range(N)])


def mbt(x):
    r = repr(float(x))
    mant, sep, exp = r.partition("e")
    if sep and "." not in mant:
        r = f"{mant}.0e{exp}"
    return r


def hann(m):
    return f"@window.make(Hann, {m}, Periodic)"


STFT = [
    ("scipy preset", "@stft.StftConfig::scipy(segment=64)",
     lambda: sig.stft(X, nperseg=64)[2]),
    ("scipy zero-padded fft", "@stft.StftConfig::scipy(segment=50, overlap=30, fft_len=64)",
     lambda: sig.stft(X, nperseg=50, noverlap=30, nfft=64)[2]),
    ("scipy psd", f"@stft.StftConfig::new(window={hann(64)}, hop=32, placement=Start, boundary=32, pad_end=true, scaling=Psd(sample_rate=8.0))",
     lambda: sig.stft(X, fs=8.0, nperseg=64, scaling="psd")[2]),
    ("librosa preset", "@stft.StftConfig::librosa(fft_len=128)",
     lambda: librosa.stft(X, n_fft=128)),
    ("librosa reflect, short window", "@stft.StftConfig::librosa(fft_len=128, win_len=100, hop=25, padding=Reflect)",
     lambda: librosa.stft(X, n_fft=128, win_length=100, hop_length=25, pad_mode="reflect")),
    ("librosa edge", "@stft.StftConfig::librosa(fft_len=64, padding=Edge)",
     lambda: librosa.stft(X, n_fft=64, pad_mode="edge")),
    ("librosa symmetric", "@stft.StftConfig::librosa(fft_len=64, padding=Symmetric)",
     lambda: librosa.stft(X, n_fft=64, pad_mode="symmetric")),
    ("librosa wrap", "@stft.StftConfig::librosa(fft_len=64, padding=Periodic)",
     # librosa refuses pad_mode="wrap"; numpy.pad then center=False is the same.
     lambda: librosa.stft(np.pad(X, 32, mode="wrap"), n_fft=64, center=False)),
    ("librosa odd fft", "@stft.StftConfig::librosa(fft_len=63, win_len=50, hop=10)",
     lambda: librosa.stft(X, n_fft=63, win_length=50, hop_length=10)),
]

ISTFT = [
    ("scipy preset", "@stft.StftConfig::scipy(segment=64)", "None",
     lambda: sig.istft(sig.stft(X, nperseg=64)[2], nperseg=64)[1]),
    ("scipy zero-padded fft", "@stft.StftConfig::scipy(segment=50, overlap=30, fft_len=64)", "None",
     lambda: sig.istft(sig.stft(X, nperseg=50, noverlap=30, nfft=64)[2], nperseg=50, noverlap=30, nfft=64)[1]),
    ("librosa preset with length", "@stft.StftConfig::librosa(fft_len=128)", f"Some({N})",
     lambda: librosa.istft(librosa.stft(X, n_fft=128), n_fft=128, length=N)),
    ("librosa reflect without length", "@stft.StftConfig::librosa(fft_len=128, win_len=100, hop=25, padding=Reflect)", "None",
     lambda: librosa.istft(librosa.stft(X, n_fft=128, win_length=100, hop_length=25, pad_mode="reflect"),
                           n_fft=128, win_length=100, hop_length=25)),
]


# Complex samples: SciPy's two-sided STFT and its inverse with
# input_onesided=False, against stft_complex and istft_complex.
STFT_COMPLEX = [
    ("scipy preset", "@stft.StftConfig::scipy(segment=64)",
     lambda: sig.stft(Z, nperseg=64, return_onesided=False)[2]),
    ("scipy zero-padded fft", "@stft.StftConfig::scipy(segment=50, overlap=30, fft_len=64)",
     lambda: sig.stft(Z, nperseg=50, noverlap=30, nfft=64, return_onesided=False)[2]),
]

ISTFT_COMPLEX = [
    ("scipy preset", "@stft.StftConfig::scipy(segment=64)",
     lambda: sig.istft(sig.stft(Z, nperseg=64, return_onesided=False)[2],
                       nperseg=64, input_onesided=False)[1]),
    ("scipy zero-padded fft", "@stft.StftConfig::scipy(segment=50, overlap=30, fft_len=64)",
     lambda: sig.istft(sig.stft(Z, nperseg=50, noverlap=30, nfft=64, return_onesided=False)[2],
                       nperseg=50, noverlap=30, nfft=64, input_onesided=False)[1]),
]


def interleaved(z):
    return ", ".join(f"{mbt(v.real)}, {mbt(v.imag)}" for v in z.reshape(-1))


def main():
    blocks = []
    for name, config, ref in STFT:
        z = np.asarray(ref())  # bins x frames
        bins, frames = z.shape
        flat = ", ".join(f"{mbt(v.real)}, {mbt(v.imag)}" for v in z.reshape(-1))
        blocks.append(
            f'///|\ntest "stft: {name}" {{\n'
            f"  check_stft({config}, {frames}, {bins}, [{flat}])\n}}\n"
        )
    for name, config, length, ref in ISTFT:
        y = np.asarray(ref())
        vals = ", ".join(mbt(v) for v in y)
        blocks.append(
            f'///|\ntest "istft: {name}" {{\n'
            f"  check_istft({config}, {length}, [{vals}])\n}}\n"
        )
    for name, config, ref in STFT_COMPLEX:
        z = np.asarray(ref())  # bins x frames
        bins, frames = z.shape
        blocks.append(
            f'///|\ntest "stft_complex: {name}" {{\n'
            f"  check_stft_complex({config}, {frames}, {bins}, [{interleaved(z)}])\n}}\n"
        )
    for name, config, ref in ISTFT_COMPLEX:
        y = np.asarray(ref())
        assert np.iscomplexobj(y)
        blocks.append(
            f'///|\ntest "istft_complex: {name}" {{\n'
            f"  check_istft_complex({config}, [{interleaved(y)}])\n}}\n"
        )
    OUT.write_text(

        "// Generated by scripts/gen_fft_stft_tests.py from SciPy and librosa; do not edit.\n\n"
        + "\n".join(blocks)
    )
    print(f"wrote {len(blocks)} cases to", OUT.relative_to(ROOT))


main()
