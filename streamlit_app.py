from __future__ import annotations

import pandas as pd
import streamlit as st

from mockingbird.audio import build_spectrogram_figure, build_waveform_figure, load_audio
from mockingbird.config import MODEL_PATH, SAMPLE_RATE
from mockingbird.inference import load_artifact, predict_from_source
from mockingbird import match_ui
from mockingbird.settings import get_contribution_app_url


st.set_page_config(
    page_title="Mockingbird",
    page_icon="bird",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(205, 164, 94, 0.18), transparent 30%),
                linear-gradient(180deg, #f7f3e9 0%, #efe5d6 100%);
        }
        .hero {
            padding: 1.25rem 1.5rem;
            border-radius: 1.25rem;
            background: linear-gradient(135deg, rgba(53, 82, 74, 0.96), rgba(94, 123, 96, 0.92));
            color: #fff9ef;
            box-shadow: 0 16px 40px rgba(31, 42, 29, 0.15);
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0 0 0.3rem 0;
            font-family: "Avenir Next", "Trebuchet MS", sans-serif;
            letter-spacing: 0.02em;
        }
        .hero p {
            margin: 0;
            font-size: 1rem;
            max-width: 44rem;
        }
        .result-card {
            background: rgba(255, 250, 241, 0.94);
            border: 1px solid rgba(53, 82, 74, 0.12);
            border-radius: 1rem;
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
        }
        .result-card h4 {
            margin: 0 0 0.3rem 0;
            color: #21312c;
        }
        .result-card p {
            margin: 0.15rem 0;
            color: #4a554e;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_model():
    if not MODEL_PATH.exists():
        return None
    return load_artifact(MODEL_PATH)


def render_predictions(result: dict) -> None:
    chart_df = pd.DataFrame(result["predictions"]).rename(columns={"label": "Species", "probability": "Confidence"})
    st.bar_chart(chart_df, x="Species", y="Confidence", horizontal=True, color="#B5651D")

    for entry in result["predictions"]:
        st.markdown(
            f"""
            <div class="result-card">
                <h4>{entry["label"]} · {entry["probability"]:.1%}</h4>
                <p><strong>Call cue:</strong> {entry["mnemonic"]}</p>
                <p><strong>Where you might hear it:</strong> {entry["habitat_hint"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_cross_links() -> None:
    contribution_url = get_contribution_app_url()
    if contribution_url:
        st.info(
            f"Want to help improve the model with your own imitation recordings? "
            f"[Open the contribution app]({contribution_url})"
        )
        st.caption(f"Contribution app: {contribution_url}")
    else:
        st.warning("Set `contribution_app_url` in secrets to show the public contribution link.")


def main() -> None:
    inject_styles()
    if match_ui.ready() and not st.sidebar.checkbox("Use the original ten-species model"):
        match_ui.render_matcher()
        return
    st.markdown(
        """
        <div class="hero">
            <h1>Mockingbird</h1>
            <p>
                Record or upload a short bird imitation and get a ranked shortlist of likely matches from the current MVP model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_cross_links()

    artifact = load_model()
    if artifact is None:
        st.error("This prediction app does not have a trained model yet.")
        st.caption("An administrator needs to finish data collection and training before predictions can go live.")
        return

    metrics = artifact.get("metrics", {})

    with st.sidebar:
        st.subheader("About this demo")
        st.write(
            "This hierarchical sequence model is trained on bird references plus human mimic examples, "
            "and the headline metrics are measured on held-out human imitation recordings."
        )
        top1 = metrics.get("human_mimic_val_top1_accuracy")
        top3 = metrics.get("human_mimic_val_top3_accuracy")
        top5 = metrics.get("human_mimic_val_top5_accuracy")
        st.metric("Human Mimic Top-1", "N/A" if top1 is None else f"{top1:.1%}")
        st.metric("Human Mimic Top-3", "N/A" if top3 is None else f"{top3:.1%}")
        st.metric("Human Mimic Top-5", "N/A" if top5 is None else f"{top5:.1%}")
        st.caption(f"Reference classes: {', '.join(artifact['class_names'])}")
        if contribution_url := get_contribution_app_url():
            st.markdown(f"[Submit your imitation]({contribution_url})")

    record_clip = st.audio_input("Record a short imitation")
    uploaded_clip = st.file_uploader(
        "Or upload a short WAV/OGG/FLAC/MP3 clip",
        type=["wav", "ogg", "flac", "mp3", "m4a"],
    )
    source = record_clip or uploaded_clip

    if source is None:
        st.info("Add a short recording to see waveform, spectrogram, and the top bird matches.")
        return

    audio_bytes = source.read()
    source.seek(0)
    audio, sr = load_audio(audio_bytes, sample_rate=SAMPLE_RATE)

    st.audio(audio_bytes)
    left, right = st.columns(2)
    with left:
        st.pyplot(build_waveform_figure(audio, sr=sr), clear_figure=True, use_container_width=True)
    with right:
        st.pyplot(build_spectrogram_figure(audio, sr=sr), clear_figure=True, use_container_width=True)

    with st.spinner("Comparing your imitation against the model..."):
        result = predict_from_source(audio_bytes, artifact, top_k=5)

    if result["uncertain"]:
        st.warning("The model is not very confident. Try a shorter, cleaner, or more exaggerated imitation.")
    else:
        st.success("Here are the strongest matches from the current model.")

    st.caption(
        f"Processed {result['phrases_evaluated']} phrase segment(s) as one ordered imitation sequence from "
        f"{result['duration_seconds']:.1f} seconds of audio."
    )
    render_predictions(result)


if __name__ == "__main__":
    main()
