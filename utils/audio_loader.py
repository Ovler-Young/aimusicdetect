import io
import soundfile as sf
import numpy as np


def load_audio(uploaded_file) -> dict:
    """Load audio from a Streamlit uploaded file and return metadata + samples."""
    file_bytes = uploaded_file.read()
    buf = io.BytesIO(file_bytes)

    info = sf.info(buf)
    buf.seek(0)
    samples, sr = sf.read(buf, dtype="float32")

    channels = 1 if samples.ndim == 1 else samples.shape[1]
    duration = len(samples) / sr if samples.ndim == 1 else samples.shape[0] / sr

    return {
        "samples": samples,
        "sr": sr,
        "channels": channels,
        "duration": duration,
        "format_info": f"{info.format} {info.subtype}, {sr} Hz, {channels}ch",
    }
