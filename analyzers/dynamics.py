import numpy as np


def analyze_dynamics(samples: np.ndarray, sr: int) -> dict:
    """Analyze loudness range and dynamic characteristics.

    AI-generated music often has extremely flat dynamics (LRA < 2 LU).
    """
    if samples.ndim == 2:
        mono = samples.mean(axis=1)
    else:
        mono = samples

    # Short-term loudness in 3-second windows, 1-second hop
    window_samples = int(3.0 * sr)
    hop_samples = int(1.0 * sr)
    total_samples = len(mono)

    loudness_values = []
    times = []

    pos = 0
    while pos + window_samples <= total_samples:
        window = mono[pos : pos + window_samples]
        rms = np.sqrt(np.mean(window ** 2))
        if rms > 0:
            rms_db = 20.0 * np.log10(rms + 1e-10)
        else:
            rms_db = -100.0

        # Absolute gate: skip very quiet windows
        if rms_db > -70.0:
            loudness_values.append(rms_db)
            times.append(pos / sr + 1.5)  # center of window
        pos += hop_samples

    if len(loudness_values) < 3:
        return {
            "lra_lu": 0.0,
            "rms_db": -100.0,
            "crest_factor_db": 0.0,
            "is_suspect": False,
            "verdict": "Audio too short or too quiet for dynamics analysis.",
            "loudness_values": [],
            "times": [],
        }

    loudness_arr = np.array(loudness_values)

    # LRA: difference between 95th and 10th percentile
    p95 = np.percentile(loudness_arr, 95)
    p10 = np.percentile(loudness_arr, 10)
    lra = float(p95 - p10)

    # Overall RMS
    overall_rms = np.sqrt(np.mean(mono ** 2))
    overall_rms_db = float(20.0 * np.log10(overall_rms + 1e-10))

    # Crest factor: peak / RMS
    peak = np.max(np.abs(mono))
    crest_factor_db = float(20.0 * np.log10(peak / (overall_rms + 1e-10)))

    if lra < 2.0:
        verdict = f"Suspect: LRA = {lra:.1f} LU. Extremely flat dynamics, typical of AI-generated or heavily brickwalled audio."
    elif lra < 3.0:
        verdict = f"Borderline: LRA = {lra:.1f} LU. Very compressed dynamics."
    else:
        verdict = f"Normal: LRA = {lra:.1f} LU. Healthy dynamic range."

    return {
        "lra_lu": lra,
        "rms_db": overall_rms_db,
        "crest_factor_db": crest_factor_db,
        "is_suspect": lra < 3.0,
        "verdict": verdict,
        "loudness_values": loudness_values,
        "times": times,
    }
