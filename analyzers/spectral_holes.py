import numpy as np
import librosa
from scipy import ndimage


def detect_spectral_holes(samples: np.ndarray, sr: int) -> dict:
    """Detect unnatural rectangular voids in the spectrogram ('Tetris effect').

    AI diffusion models sometimes leave block-shaped gaps in the 7-16 kHz range.
    """
    if samples.ndim == 2:
        mono = samples.mean(axis=1)
    else:
        mono = samples

    n_fft = 4096
    hop_length = 1024

    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop_length))
    S_db = librosa.amplitude_to_db(S, ref=np.max(S))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # Focus on 7-16 kHz
    freq_mask = (freqs >= 7000) & (freqs <= 16000)
    if not np.any(freq_mask):
        return {
            "num_holes": 0,
            "holes": [],
            "is_suspect": False,
            "verdict": "Sample rate too low for spectral hole detection.",
            "S_db": S_db,
            "freqs": freqs,
            "sr": sr,
            "hop_length": hop_length,
        }

    S_region = S_db[freq_mask, :]
    region_freqs = freqs[freq_mask]

    # Binary threshold: pixels below local median - 20 dB = "hole"
    local_median = np.median(S_region)
    hole_mask = S_region < (local_median - 20)

    # Label connected components
    labeled, num_features = ndimage.label(hole_mask)
    objects = ndimage.find_objects(labeled)

    # Filter for rectangular holes with minimum size
    freq_resolution = freqs[1] - freqs[0]
    time_resolution = hop_length / sr

    qualifying_holes = []
    for obj in objects:
        if obj is None:
            continue
        freq_slice, time_slice = obj
        height_bins = freq_slice.stop - freq_slice.start
        width_bins = time_slice.stop - time_slice.start

        height_hz = height_bins * freq_resolution
        width_s = width_bins * time_resolution

        # Minimum size: >500 Hz tall, >50ms wide
        if height_hz < 500 or width_s < 0.05:
            continue

        # Compute fill ratio (how rectangular is the hole)
        region = hole_mask[freq_slice, time_slice]
        fill_ratio = np.sum(region) / region.size

        if fill_ratio > 0.7:
            qualifying_holes.append({
                "freq_start_hz": float(region_freqs[freq_slice.start]),
                "freq_end_hz": float(region_freqs[min(freq_slice.stop - 1, len(region_freqs) - 1)]),
                "time_start_s": float(time_slice.start * time_resolution),
                "time_end_s": float(time_slice.stop * time_resolution),
                "fill_ratio": float(fill_ratio),
                "width_s": float(width_s),
                "height_hz": float(height_hz),
            })

    num_holes = len(qualifying_holes)
    if num_holes > 3:
        verdict = f"Suspect: {num_holes} rectangular spectral voids found in 7-16 kHz range."
    elif num_holes > 0:
        verdict = f"Minor: {num_holes} rectangular void(s) found. May be normal or borderline."
    else:
        verdict = "Clean: no rectangular spectral voids detected."

    return {
        "num_holes": num_holes,
        "holes": qualifying_holes,
        "is_suspect": num_holes > 3,
        "verdict": verdict,
        "S_db": S_db,
        "freqs": freqs,
        "sr": sr,
        "hop_length": hop_length,
    }
