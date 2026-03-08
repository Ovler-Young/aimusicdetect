import numpy as np
import librosa


def analyze_transients(mid: np.ndarray, side: np.ndarray, sr: int) -> dict:
    """Detect transients in Mid and check for corresponding Side energy.

    In real music, drum hits and transients have stereo room/pan info.
    AI music often has transients perfectly centered with zero Side activity.
    """
    hop_length = 512

    # Onset strength on Mid channel
    onset_env = librosa.onset.onset_strength(y=mid, sr=sr, hop_length=hop_length)

    # Peak-pick transients
    threshold = np.mean(onset_env) + 2.0 * np.std(onset_env)
    peaks = []
    for i in range(1, len(onset_env) - 1):
        if onset_env[i] > threshold and onset_env[i] > onset_env[i - 1] and onset_env[i] > onset_env[i + 1]:
            peaks.append(i)

    if len(peaks) == 0:
        return {
            "num_transients": 0,
            "transients_with_side": 0,
            "ratio": 1.0,
            "is_suspect": False,
            "timestamps": [],
            "verdict": "No strong transients detected.",
        }

    # Convert peak frames to sample indices
    window_samples = int(0.005 * sr)  # ±5ms window
    transients_with_side = 0
    timestamps = []

    for peak_frame in peaks:
        center_sample = peak_frame * hop_length
        start = max(0, center_sample - window_samples)
        end = min(len(mid), center_sample + window_samples)

        mid_energy = np.sqrt(np.mean(mid[start:end] ** 2))
        side_energy = np.sqrt(np.mean(side[start:end] ** 2))

        has_side = side_energy > mid_energy * 0.1  # Side > -20dB relative to Mid
        if has_side:
            transients_with_side += 1

        timestamps.append({
            "time_s": float(center_sample / sr),
            "mid_rms": float(mid_energy),
            "side_rms": float(side_energy),
            "has_side": has_side,
        })

    ratio = transients_with_side / len(peaks)

    if ratio < 0.2:
        verdict = f"Suspect: only {transients_with_side}/{len(peaks)} transients ({ratio:.0%}) have Side energy. Most transients are mono."
    elif ratio < 0.4:
        verdict = f"Borderline: {transients_with_side}/{len(peaks)} transients ({ratio:.0%}) have Side energy."
    else:
        verdict = f"Normal: {transients_with_side}/{len(peaks)} transients ({ratio:.0%}) have Side energy."

    return {
        "num_transients": len(peaks),
        "transients_with_side": transients_with_side,
        "ratio": float(ratio),
        "is_suspect": ratio < 0.2,
        "timestamps": timestamps,
        "verdict": verdict,
    }
