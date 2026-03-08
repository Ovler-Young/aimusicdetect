import numpy as np
import librosa


def detect_fake_lossless(samples: np.ndarray, sr: int) -> dict:
    """Detect if a lossless file was transcoded from a lossy format.

    Looks for a hard frequency cutoff typical of MP3/AAC encoding.
    """
    # Mix to mono for overall spectral analysis
    if samples.ndim == 2:
        mono = samples.mean(axis=1)
    else:
        mono = samples

    # STFT
    S = np.abs(librosa.stft(mono, n_fft=4096, hop_length=1024))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)

    # Mean energy per frequency bin (in dB)
    mean_energy = np.mean(S, axis=1)
    mean_energy_db = librosa.amplitude_to_db(mean_energy, ref=np.max(mean_energy))

    # Reference energy: average in 10-14 kHz band
    ref_mask = (freqs >= 10000) & (freqs <= 14000)
    if not np.any(ref_mask):
        return {
            "is_suspect": False,
            "cutoff_freq_hz": None,
            "drop_db": 0.0,
            "verdict": "Sample rate too low for fake lossless detection.",
            "freqs": freqs,
            "mean_energy_db": mean_energy_db,
        }
    ref_energy = np.mean(mean_energy_db[ref_mask])

    # Scan from 14 kHz upward, find where energy drops >40 dB below reference
    scan_mask = freqs >= 14000
    scan_freqs = freqs[scan_mask]
    scan_energy = mean_energy_db[scan_mask]

    cutoff_freq = None
    drop_db = 0.0

    for i in range(len(scan_freqs) - 1):
        local_drop = ref_energy - scan_energy[i]
        if local_drop > 40:
            cutoff_freq = float(scan_freqs[i])
            drop_db = float(local_drop)
            break

    if cutoff_freq is not None:
        if cutoff_freq < 17000:
            verdict = f"Suspect: hard cutoff at {cutoff_freq:.0f} Hz ({drop_db:.1f} dB drop). Likely transcoded from low-bitrate MP3."
        elif cutoff_freq < 21000:
            verdict = f"Suspect: cutoff at {cutoff_freq:.0f} Hz ({drop_db:.1f} dB drop). Possibly transcoded from high-bitrate lossy."
        else:
            cutoff_freq = None
            verdict = "Clean: no abnormal frequency cutoff detected."
    else:
        verdict = "Clean: no abnormal frequency cutoff detected."

    return {
        "is_suspect": cutoff_freq is not None,
        "cutoff_freq_hz": cutoff_freq,
        "drop_db": drop_db,
        "verdict": verdict,
        "freqs": freqs,
        "mean_energy_db": mean_energy_db,
    }
