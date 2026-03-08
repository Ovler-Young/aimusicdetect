import numpy as np
import librosa


def analyze_highfreq_ms(mid: np.ndarray, side: np.ndarray, sr: int) -> dict:
    """Compare Mid vs Side energy in the 16-22 kHz band.

    AI-generated music often has near-zero Side energy above 16 kHz.
    """
    n_fft = 4096
    hop_length = 1024

    S_mid = np.abs(librosa.stft(mid, n_fft=n_fft, hop_length=hop_length))
    S_side = np.abs(librosa.stft(side, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    # 16-22 kHz mask
    hf_mask = (freqs >= 16000) & (freqs <= 22000)
    if not np.any(hf_mask):
        return {
            "mid_energy_16k": 0.0,
            "side_energy_16k": 0.0,
            "ratio": 1.0,
            "is_suspect": False,
            "verdict": "Sample rate too low to analyze 16+ kHz band.",
            "freqs": freqs,
            "mid_mean": np.mean(S_mid, axis=1),
            "side_mean": np.mean(S_side, axis=1),
        }

    mid_hf = np.mean(S_mid[hf_mask, :])
    side_hf = np.mean(S_side[hf_mask, :])

    ratio = float(side_hf / mid_hf) if mid_hf > 1e-10 else 1.0

    if ratio < 0.01:
        verdict = f"Strong indicator: Side/Mid ratio = {ratio:.4f}. Side channel is nearly silent above 16 kHz."
    elif ratio < 0.05:
        verdict = f"Suspect: Side/Mid ratio = {ratio:.4f}. Side energy is unusually low above 16 kHz."
    else:
        verdict = f"Normal: Side/Mid ratio = {ratio:.4f}. Both channels have high-frequency content."

    return {
        "mid_energy_16k": float(mid_hf),
        "side_energy_16k": float(side_hf),
        "ratio": ratio,
        "is_suspect": ratio < 0.05,
        "verdict": verdict,
        "freqs": freqs,
        "mid_mean": np.mean(S_mid, axis=1),
        "side_mean": np.mean(S_side, axis=1),
    }
