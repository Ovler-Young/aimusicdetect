import numpy as np
import librosa
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Max pixels for heatmaps to keep Plotly message size manageable
_MAX_TIME_BINS = 800
_MAX_FREQ_BINS = 512


def _downsample_spectrogram(S_db, freqs, times):
    """Downsample spectrogram matrix to fit within size limits."""
    freq_step = max(1, S_db.shape[0] // _MAX_FREQ_BINS)
    time_step = max(1, S_db.shape[1] // _MAX_TIME_BINS)
    return (
        S_db[::freq_step, ::time_step],
        freqs[::freq_step],
        times[::time_step],
    )


def plot_spectrogram(samples, sr, title="Spectrogram"):
    """Plot a full spectrogram with dB color scale."""
    if samples.ndim == 2:
        mono = samples.mean(axis=1)
    else:
        mono = samples

    S = np.abs(librosa.stft(mono, n_fft=4096, hop_length=1024))
    S_db = librosa.amplitude_to_db(S, ref=np.max(S))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=1024)

    S_db, freqs, times = _downsample_spectrogram(S_db, freqs, times)

    fig = go.Figure(data=go.Heatmap(
        z=S_db,
        x=times,
        y=freqs,
        colorscale="Viridis",
        colorbar=dict(title="dB"),
        zmin=-80,
        zmax=0,
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=400,
    )
    return fig


def plot_ms_comparison(mid, side, sr):
    """Plot Mid and Side spectrograms stacked vertically."""
    n_fft = 4096
    hop_length = 1024

    S_mid_amp = np.abs(librosa.stft(mid, n_fft=n_fft, hop_length=hop_length))
    S_side_amp = np.abs(librosa.stft(side, n_fft=n_fft, hop_length=hop_length))
    # Use shared reference (Mid max) so Side's lower energy is visually apparent
    shared_ref = np.max(S_mid_amp)
    S_mid = librosa.amplitude_to_db(S_mid_amp, ref=shared_ref)
    S_side = librosa.amplitude_to_db(S_side_amp, ref=shared_ref)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(S_mid.shape[1]), sr=sr, hop_length=hop_length)

    S_mid, freqs_d, times_d = _downsample_spectrogram(S_mid, freqs, times)
    S_side, _, _ = _downsample_spectrogram(S_side, freqs, times)

    fig = make_subplots(rows=2, cols=1, subplot_titles=("Mid Channel", "Side Channel"),
                        shared_xaxes=True, vertical_spacing=0.08)

    fig.add_trace(go.Heatmap(
        z=S_mid, x=times_d, y=freqs_d,
        colorscale="Viridis", zmin=-80, zmax=0,
        colorbar=dict(title="dB", x=1.02, len=0.45, y=0.78),
        showscale=True,
    ), row=1, col=1)

    fig.add_trace(go.Heatmap(
        z=S_side, x=times_d, y=freqs_d,
        colorscale="Viridis", zmin=-80, zmax=0,
        colorbar=dict(title="dB", x=1.02, len=0.45, y=0.22),
        showscale=True,
    ), row=2, col=1)

    # Add 16 kHz reference line to both
    for row in [1, 2]:
        fig.add_hline(y=16000, line_dash="dash", line_color="red",
                      annotation_text="16 kHz", row=row, col=1)

    fig.update_layout(height=700, xaxis2_title="Time (s)")
    fig.update_yaxes(title_text="Frequency (Hz)", row=1, col=1)
    fig.update_yaxes(title_text="Frequency (Hz)", row=2, col=1)
    return fig


def plot_frequency_energy(freqs, mid_energy, side_energy):
    """Line chart comparing Mid vs Side energy by frequency."""
    mid_db = librosa.amplitude_to_db(mid_energy + 1e-10, ref=np.max(mid_energy))
    side_db = librosa.amplitude_to_db(side_energy + 1e-10, ref=np.max(mid_energy))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs, y=mid_db, name="Mid", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=freqs, y=side_db, name="Side", line=dict(color="#ff7f0e")))
    fig.add_vline(x=16000, line_dash="dash", line_color="red", annotation_text="16 kHz")

    fig.update_layout(
        title="Mid vs Side Frequency Energy",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Energy (dB)",
        height=400,
        xaxis_type="log",
        xaxis=dict(range=[np.log10(100), np.log10(max(freqs))]),
    )
    return fig


def plot_fake_lossless(freqs, mean_energy_db, cutoff_freq_hz):
    """Plot frequency rolloff with cutoff marker."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs, y=mean_energy_db, name="Mean Energy",
                             line=dict(color="#1f77b4")))
    if cutoff_freq_hz is not None:
        fig.add_vline(x=cutoff_freq_hz, line_dash="dash", line_color="red",
                      annotation_text=f"Cutoff: {cutoff_freq_hz:.0f} Hz")

    fig.update_layout(
        title="Frequency Energy Rolloff",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Energy (dB)",
        height=350,
        xaxis_type="log",
        xaxis=dict(range=[np.log10(1000), np.log10(max(freqs))]),
    )
    return fig


def plot_transient_markers(timestamps, duration):
    """Plot transient detection results as a timeline."""
    if not timestamps:
        return go.Figure().update_layout(title="No transients detected", height=250)

    times_with = [t["time_s"] for t in timestamps if t["has_side"]]
    times_without = [t["time_s"] for t in timestamps if not t["has_side"]]
    mid_rms_with = [t["mid_rms"] for t in timestamps if t["has_side"]]
    mid_rms_without = [t["mid_rms"] for t in timestamps if not t["has_side"]]

    fig = go.Figure()
    if times_with:
        fig.add_trace(go.Scatter(
            x=times_with, y=mid_rms_with,
            mode="markers", name="Has Side energy",
            marker=dict(color="green", size=6, symbol="circle"),
        ))
    if times_without:
        fig.add_trace(go.Scatter(
            x=times_without, y=mid_rms_without,
            mode="markers", name="No Side energy",
            marker=dict(color="red", size=6, symbol="x"),
        ))

    fig.update_layout(
        title="Transient Alignment: Mid vs Side",
        xaxis_title="Time (s)",
        yaxis_title="Mid RMS at transient",
        height=350,
        xaxis=dict(range=[0, duration]),
    )
    return fig


def plot_spectral_holes_map(S_db, freqs, sr, hop_length, holes):
    """Plot spectrogram with hole bounding boxes overlaid."""
    times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=hop_length)

    S_db, freqs, times = _downsample_spectrogram(S_db, freqs, times)

    fig = go.Figure(data=go.Heatmap(
        z=S_db, x=times, y=freqs,
        colorscale="Viridis", zmin=-80, zmax=0,
        colorbar=dict(title="dB"),
    ))

    # Draw bounding boxes for detected holes
    for hole in holes:
        fig.add_shape(
            type="rect",
            x0=hole["time_start_s"], x1=hole["time_end_s"],
            y0=hole["freq_start_hz"], y1=hole["freq_end_hz"],
            line=dict(color="red", width=2),
            fillcolor="rgba(255,0,0,0.1)",
        )

    fig.add_hline(y=7000, line_dash="dot", line_color="yellow",
                  annotation_text="7 kHz")
    fig.add_hline(y=16000, line_dash="dot", line_color="yellow",
                  annotation_text="16 kHz")

    fig.update_layout(
        title="Spectral Hole Detection (7-16 kHz focus)",
        xaxis_title="Time (s)",
        yaxis_title="Frequency (Hz)",
        height=450,
        yaxis=dict(range=[0, min(22000, max(freqs))]),
    )
    return fig


def plot_loudness_timeline(loudness_values, times):
    """Plot short-term loudness over time."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=loudness_values,
        mode="lines", name="Short-term loudness",
        line=dict(color="#1f77b4"),
    ))

    if loudness_values:
        mean_val = np.mean(loudness_values)
        fig.add_hline(y=mean_val, line_dash="dash", line_color="orange",
                      annotation_text=f"Mean: {mean_val:.1f} dB")

    fig.update_layout(
        title="Short-term Loudness (3s windows)",
        xaxis_title="Time (s)",
        yaxis_title="Loudness (dB RMS)",
        height=350,
    )
    return fig
