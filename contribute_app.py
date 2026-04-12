from __future__ import annotations

from collections import Counter
from io import BytesIO

import pandas as pd
import streamlit as st

from mockingbird.contributions import (
    list_submission_species,
    recent_public_contributions,
    save_public_contribution,
    supabase_store_available,
)
from mockingbird.settings import get_prediction_app_url, get_streamlit_secret_example
from mockingbird.species import load_species, species_lookup


st.set_page_config(
    page_title="Mockingbird Contributions",
    page_icon="bird",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(143, 180, 145, 0.18), transparent 28%),
                linear-gradient(180deg, #f4f2ea 0%, #e8dfcf 100%);
        }
        .hero {
            padding: 1.25rem 1.5rem;
            border-radius: 1.25rem;
            background: linear-gradient(135deg, rgba(34, 60, 53, 0.96), rgba(94, 123, 96, 0.92));
            color: #fffaf0;
            box-shadow: 0 16px 40px rgba(31, 42, 29, 0.14);
            margin-bottom: 1rem;
        }
        .hero h1 {
            margin: 0 0 0.3rem 0;
            font-family: "Avenir Next", "Trebuchet MS", sans-serif;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_setup_help() -> None:
    st.error("Supabase is not configured for this contribution app yet.")
    st.write(
        "Add Supabase secrets in Streamlit before deploying this public collector. "
        "The app expects a bucket for audio files and a database table for submission metadata."
    )
    st.code(get_streamlit_secret_example(), language="toml")
    st.info(
        "Also create the `mimic_submissions` table in Supabase using the SQL file in "
        "`supabase/mimic_submissions.sql`."
    )


def render_cross_links() -> None:
    prediction_url = get_prediction_app_url()
    left, right = st.columns([2, 1])
    with left:
        st.caption("Want to test the current model before or after you contribute?")
    with right:
        if prediction_url:
            st.link_button("Try Prediction App", prediction_url, use_container_width=True)
        else:
            st.caption("Set `prediction_app_url` in secrets to show the public prediction link.")


def render_contribution_form() -> None:
    species_rows = load_species()
    lookup = species_lookup(species_rows)
    st.subheader("Submit Your Bird Imitation")
    st.write(
        "Choose the bird you were trying to mimic, then record or upload one short imitation. "
        "These submissions help improve the model over time."
    )

    selected_species = st.selectbox(
        "Target bird species",
        [row.common_name for row in species_rows],
        index=0,
    )
    species_info = lookup[selected_species]
    st.caption(f"Call cue: {species_info.mnemonic} · Habitat hint: {species_info.habitat_hint}")

    performer = st.text_input("Performer alias", placeholder="Optional name or nickname")
    notes = st.text_area(
        "Notes",
        placeholder="Optional: whistled, hummed, sped up, noisy room, exact phrase you were aiming for, etc.",
    )
    uploaded_reference = st.file_uploader(
        "Optional: upload the exact bird clip you were trying to imitate",
        type=["wav", "ogg", "flac", "mp3", "m4a"],
        key="public_reference_upload",
    )
    recorded_mimic = st.audio_input("Record your imitation", key="public_mimic_audio")
    uploaded_mimic = st.file_uploader(
        "Or upload an imitation you already recorded",
        type=["wav", "ogg", "flac", "mp3", "m4a"],
        key="public_mimic_upload",
    )
    consent = st.checkbox(
        "I agree that this recording can be stored and used to improve the Mockingbird research/demo model.",
    )

    chosen_audio = recorded_mimic or uploaded_mimic
    if chosen_audio is not None:
        st.audio(chosen_audio)

    if st.button("Submit contribution", type="primary", use_container_width=True):
        if chosen_audio is None:
            st.error("Record or upload an imitation first.")
            return
        if not consent:
            st.error("Please confirm consent before submitting.")
            return

        chosen_audio.seek(0)
        reference_payload = None
        reference_name = None
        if uploaded_reference is not None:
            uploaded_reference.seek(0)
            reference_payload = BytesIO(uploaded_reference.read())
            reference_name = getattr(uploaded_reference, "name", "reference.wav")

        try:
            saved = save_public_contribution(
                audio_bytes=chosen_audio.read(),
                species_common_name=selected_species,
                performer=performer,
                notes=notes,
                consent_to_research=True,
                mimic_file_name=getattr(chosen_audio, "name", "mimic.wav"),
                mimic_content_type=getattr(chosen_audio, "type", None),
                custom_reference_upload=reference_payload,
                reference_file_name=reference_name,
            )
        except Exception as exc:
            st.error("Submission failed.")
            st.code(str(exc), language="text")
            return

        st.success("Thanks for contributing a bird imitation.")
        st.caption(f"Submission id: {saved.submission_id}")
        st.caption(f"Stored in Supabase bucket `{saved.bucket_name}` and table `{saved.table_name}`.")


def render_recent_activity() -> None:
    recent_rows = recent_public_contributions(limit=12)
    species_counts = Counter(list_submission_species(limit=1000))

    left, mid = st.columns(2)
    with left:
        st.subheader("Recent Contributions")
        if recent_rows:
            st.dataframe(pd.DataFrame(recent_rows), use_container_width=True)
        else:
            st.info("No public submissions have been stored yet.")
    with mid:
        st.subheader("Coverage So Far")
        if species_counts:
            coverage = pd.DataFrame(
                [{"species": species, "submissions": count} for species, count in sorted(species_counts.items())]
            )
            st.dataframe(coverage, use_container_width=True)
        else:
            st.info("Species coverage will appear here after the first uploads.")


def main() -> None:
    inject_styles()
    st.markdown(
        """
        <div class="hero">
            <h1>Mockingbird Contributions</h1>
            <p>
                Citizen-science collection portal for bird-call imitation recordings. Public submissions are stored
                remotely in Supabase so they can be reviewed and pulled into future training rounds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_cross_links()

    if not supabase_store_available():
        render_setup_help()
        return

    render_contribution_form()
    st.divider()
    render_recent_activity()


if __name__ == "__main__":
    main()
