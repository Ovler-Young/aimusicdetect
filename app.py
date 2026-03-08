import streamlit as st

from utils.audio_loader import load_audio
from analyzers.ms_separation import separate_ms
from analyzers.fake_lossless import detect_fake_lossless
from analyzers.highfreq_cutoff import analyze_highfreq_ms
from analyzers.transient_alignment import analyze_transients
from analyzers.spectral_holes import detect_spectral_holes
from analyzers.dynamics import analyze_dynamics
from utils.plotting import (
    plot_ms_comparison,
    plot_frequency_energy,
    plot_fake_lossless,
    plot_transient_markers,
    plot_spectral_holes_map,
    plot_loudness_timeline,
)

st.set_page_config(page_title="AI Music Detector", layout="wide")

st.title("AI Music Detector")
st.markdown("Analyze lossless audio files for AI-generated artifacts.")

# Sidebar: explanation
with st.sidebar:
    st.header("About")
    st.markdown("""
    This tool examines lossless audio (FLAC/WAV) for patterns commonly
    found in AI-generated music (especially diffusion models).

    **Detection methods:**
    - **Fake Lossless** — detects MP3-to-FLAC transcoding
    - **High-Freq M/S** — compares Mid vs Side energy above 16 kHz
    - **Transient Alignment** — checks if drum hits have stereo info
    - **Spectral Holes** — finds unnatural rectangular voids
    - **Dynamics** — measures loudness range (LRA)
    """)

# File upload
uploaded_file = st.file_uploader(
    "Upload a FLAC or WAV file",
    type=["flac", "wav"],
    help="Only lossless formats are supported for accurate analysis.",
)

if uploaded_file is not None:
    with st.spinner("Loading audio..."):
        try:
            audio = load_audio(uploaded_file)
        except Exception as e:
            st.error(f"Failed to load audio: {e}")
            st.stop()

    # File info
    duration_min = int(audio["duration"] // 60)
    duration_sec = audio["duration"] % 60
    st.info(
        f"**File:** {uploaded_file.name} | "
        f"**Format:** {audio['format_info']} | "
        f"**Duration:** {duration_min}:{duration_sec:04.1f} | "
        f"**Channels:** {audio['channels']}"
    )

    if audio["duration"] > 900:
        st.warning("File is longer than 15 minutes. Analysis may take a while.")

    samples = audio["samples"]
    sr = audio["sr"]
    is_stereo = audio["channels"] == 2

    # M/S separation
    if is_stereo:
        mid, side = separate_ms(samples)
    else:
        st.warning("Mono file detected. M/S-based analyses will be skipped.")
        mid = samples if samples.ndim == 1 else samples[:, 0]
        side = None

    # --- Analysis ---
    with st.spinner("Running analysis..."):

        # 1. Fake lossless
        fake_result = detect_fake_lossless(samples, sr)

        # 2-4: Only for stereo
        if is_stereo:
            hf_result = analyze_highfreq_ms(mid, side, sr)
            transient_result = analyze_transients(mid, side, sr)
        else:
            hf_result = None
            transient_result = None

        # 5. Spectral holes
        holes_result = detect_spectral_holes(samples, sr)

        # 6. Dynamics
        dynamics_result = analyze_dynamics(samples, sr)

    # --- Display Results ---

    # 1. Fake Lossless
    with st.expander("Fake Lossless Check (Pre-filter)", expanded=True):
        if fake_result["is_suspect"]:
            st.warning(fake_result["verdict"])
        else:
            st.success(fake_result["verdict"])
        fig = plot_fake_lossless(
            fake_result["freqs"],
            fake_result["mean_energy_db"],
            fake_result["cutoff_freq_hz"],
        )
        st.plotly_chart(fig, width="stretch")

    # 2. High-Freq M/S
    if is_stereo and hf_result is not None:
        with st.expander("High-Frequency Mid/Side Analysis", expanded=True):
            if hf_result["is_suspect"]:
                st.warning(hf_result["verdict"])
                st.caption(
                    "Note: If the backing track (BGM) was sourced from a lossy format (e.g. MP3) "
                    "while vocals are lossless, the Side channel may lack high-frequency content "
                    "due to the BGM's lossy compression — not because the track is AI-generated. "
                    "Cross-check with the Fake Lossless result above."
                )
            else:
                st.success(hf_result["verdict"])

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mid Energy (16-22 kHz)", f"{hf_result['mid_energy_16k']:.6f}")
            with col2:
                st.metric("Side Energy (16-22 kHz)", f"{hf_result['side_energy_16k']:.6f}")

            fig_energy = plot_frequency_energy(
                hf_result["freqs"],
                hf_result["mid_mean"],
                hf_result["side_mean"],
            )
            st.plotly_chart(fig_energy, width="stretch")

            fig_ms = plot_ms_comparison(mid, side, sr)
            st.plotly_chart(fig_ms, width="stretch")

    # 3. Transient Alignment
    if is_stereo and transient_result is not None:
        with st.expander("Transient Alignment", expanded=True):
            if transient_result["is_suspect"]:
                st.warning(transient_result["verdict"])
            else:
                st.success(transient_result["verdict"])

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Transients", transient_result["num_transients"])
            with col2:
                st.metric("With Side Energy", transient_result["transients_with_side"])
            with col3:
                st.metric("Ratio", f"{transient_result['ratio']:.0%}")

            fig = plot_transient_markers(transient_result["timestamps"], audio["duration"])
            st.plotly_chart(fig, width="stretch")

    # 4. Spectral Holes
    with st.expander("Spectral Hole Detection", expanded=True):
        if holes_result["is_suspect"]:
            st.warning(holes_result["verdict"])
        elif holes_result["num_holes"] > 0:
            st.info(holes_result["verdict"])
        else:
            st.success(holes_result["verdict"])

        st.metric("Rectangular Voids Found", holes_result["num_holes"])

        fig = plot_spectral_holes_map(
            holes_result["S_db"],
            holes_result["freqs"],
            holes_result["sr"],
            holes_result["hop_length"],
            holes_result["holes"],
        )
        st.plotly_chart(fig, width="stretch")

    # 5. Dynamics
    with st.expander("Dynamics Analysis", expanded=True):
        if dynamics_result["is_suspect"]:
            st.warning(dynamics_result["verdict"])
        else:
            st.success(dynamics_result["verdict"])

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Loudness Range (LRA)", f"{dynamics_result['lra_lu']:.1f} LU")
        with col2:
            st.metric("Overall RMS", f"{dynamics_result['rms_db']:.1f} dB")
        with col3:
            st.metric("Crest Factor", f"{dynamics_result['crest_factor_db']:.1f} dB")

        if dynamics_result["loudness_values"]:
            fig = plot_loudness_timeline(
                dynamics_result["loudness_values"],
                dynamics_result["times"],
            )
            st.plotly_chart(fig, width="stretch")
