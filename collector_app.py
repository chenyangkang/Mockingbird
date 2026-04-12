from __future__ import annotations

import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from mockingbird.collection import (
    available_reference_rows,
    recent_mimic_rows,
    save_mimic_example,
    save_reference_upload,
)
from mockingbird.config import HUMAN_MIMICS_METADATA_PATH, METRICS_PATH, MODEL_PATH, RAW_DATA_DIR, SUPABASE_IMPORTS_METADATA_PATH
from mockingbird.inference import load_artifact
from mockingbird.species import load_species, species_lookup


st.set_page_config(
    page_title="Mockingbird Admin",
    page_icon="bird",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(77, 104, 92, 0.18), transparent 32%),
                linear-gradient(180deg, #f4f1e8 0%, #e9dfcf 100%);
        }
        .hero {
            padding: 1.25rem 1.5rem;
            border-radius: 1.25rem;
            background: linear-gradient(135deg, rgba(33, 49, 44, 0.96), rgba(92, 114, 96, 0.92));
            color: #fff9ef;
            box-shadow: 0 16px 40px rgba(31, 42, 29, 0.15);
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def render_collection_workspace() -> None:
    species_rows = load_species()
    lookup = species_lookup(species_rows)
    references = available_reference_rows()
    references_by_species: dict[str, list[dict[str, str]]] = {}
    for row in references:
        references_by_species.setdefault(row["common_name"], []).append(row)

    st.subheader("Collect Training Mimics")
    st.write(
        "This private workspace stores labeled imitation examples for training. "
        "Each recording should represent one target bird species."
    )

    selected_species = st.selectbox(
        "Target bird species",
        [row.common_name for row in species_rows],
        index=0,
    )
    species_info = lookup[selected_species]
    st.caption(f"Target cue: {species_info.mnemonic} · Habitat hint: {species_info.habitat_hint}")

    reference_options = references_by_species.get(selected_species, [])
    selected_reference = None
    if reference_options:
        labels = [
            f'XC{row["xc_id"]} · {row["quality"]} · {row["type"] or "unspecified"} · {row["recordist"] or "unknown recordist"}'
            for row in reference_options
        ]
        chosen_label = st.selectbox("Reference clip from downloaded bird library", ["None"] + labels)
        if chosen_label != "None":
            selected_reference = reference_options[labels.index(chosen_label)]
            st.audio(Path(selected_reference["local_path"]).read_bytes())
            st.caption(f'[Open Xeno-Canto source]({selected_reference["page_url"]})')
    else:
        st.info("No downloaded bird reference clips are available yet for this species.")

    uploaded_reference = st.file_uploader(
        "Optional: upload the exact bird clip being imitated",
        type=["wav", "ogg", "flac", "mp3", "m4a"],
        key="collector_reference",
    )
    performer = st.text_input("Performer alias", placeholder="Your name or initials")
    notes = st.text_area(
        "Notes",
        placeholder="Optional: whistle vs hum, slower variation, noisy room, confidence, etc.",
    )
    recorded_mimic = st.audio_input("Record a training mimic", key="collector_audio")

    if recorded_mimic is not None:
        st.audio(recorded_mimic)

    if st.button("Save training example", type="primary", use_container_width=True):
        if recorded_mimic is None:
            st.error("Record a mimic first so there is something to save.")
        else:
            custom_reference_path = None
            if uploaded_reference is not None:
                custom_reference_path = save_reference_upload(uploaded_reference, selected_species)
            recorded_mimic.seek(0)
            saved_path, metadata_path = save_mimic_example(
                audio_bytes=recorded_mimic.read(),
                species_common_name=selected_species,
                performer=performer,
                notes=notes,
                reference_row=selected_reference,
                custom_reference_path=custom_reference_path,
            )
            st.success(f"Saved mimic to {saved_path}")
            st.caption(f"Metadata appended to {metadata_path}")

    recent_rows = recent_mimic_rows(limit=10)
    if recent_rows:
        st.markdown("#### Recent collected examples")
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True)


def render_training_workspace() -> None:
    st.subheader("Train Or Refresh Model")

    downloaded_rows = read_csv_rows(RAW_DATA_DIR / "downloads.csv")
    local_mimic_rows = read_csv_rows(HUMAN_MIMICS_METADATA_PATH)
    imported_mimic_rows = read_csv_rows(SUPABASE_IMPORTS_METADATA_PATH)
    mimic_rows = local_mimic_rows + imported_mimic_rows
    downloaded_counts = Counter(row["common_name"] for row in downloaded_rows)
    mimic_counts = Counter(row["species_common_name"] for row in mimic_rows)

    left, mid, right = st.columns(3)
    with left:
        st.metric("Downloaded Bird References", len(downloaded_rows))
    with mid:
        st.metric("Collected Human Mimics", len(mimic_rows))
    with right:
        st.metric("Species With Mimics", len(mimic_counts))

    if downloaded_counts:
        st.markdown("#### Reference library coverage")
        st.dataframe(
            pd.DataFrame([{"species": key, "reference_rows": value} for key, value in sorted(downloaded_counts.items())]),
            use_container_width=True,
        )

    if mimic_counts:
        st.markdown("#### Human mimic coverage")
        st.dataframe(
            pd.DataFrame([{"species": key, "mimic_rows": value} for key, value in sorted(mimic_counts.items())]),
            use_container_width=True,
        )
        st.caption(
            f"Includes {len(local_mimic_rows)} local/private examples and {len(imported_mimic_rows)} synced public contributions."
        )

    augmentations = st.slider("Mimic-style augmentations per clip", min_value=0, max_value=5, value=2)
    st.caption(
        "Training uses bird references plus human mimic training examples. Validation is held-out human imitation "
        "recordings only."
    )

    if st.button("Train model now", type="primary", use_container_width=True):
        command = [sys.executable, "train.py", "--augmentations", str(augmentations)]
        try:
            with st.spinner("Training the model and writing a fresh artifact..."):
                result = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parent,
                    capture_output=True,
                    text=True,
                    check=True,
                )
            st.success(f"Training finished and wrote {MODEL_PATH}")
            if METRICS_PATH.exists():
                st.json(json.loads(METRICS_PATH.read_text(encoding="utf-8")))
            st.code(result.stdout or "Training completed.", language="text")
        except subprocess.CalledProcessError as exc:
            message = exc.stderr or exc.stdout or str(exc)
            st.error("Training failed.")
            st.code(message, language="text")

    if MODEL_PATH.exists():
        artifact = load_artifact(MODEL_PATH)
        st.markdown("#### Current model metrics")
        st.caption("These scores are measured on held-out human imitation recordings, not bird-to-bird validation.")
        metrics = artifact.get("metrics", {})
        left, mid, right = st.columns(3)
        with left:
            st.metric(
                "Human Mimic Top-1",
                "N/A" if metrics.get("human_mimic_val_top1_accuracy") is None else f"{metrics['human_mimic_val_top1_accuracy']:.1%}",
            )
        with mid:
            st.metric(
                "Human Mimic Top-3",
                "N/A" if metrics.get("human_mimic_val_top3_accuracy") is None else f"{metrics['human_mimic_val_top3_accuracy']:.1%}",
            )
        with right:
            st.metric(
                "Human Mimic Top-5",
                "N/A" if metrics.get("human_mimic_val_top5_accuracy") is None else f"{metrics['human_mimic_val_top5_accuracy']:.1%}",
            )
        st.json(metrics)
    else:
        st.info("No trained model artifact exists yet.")


def main() -> None:
    inject_styles()
    st.markdown(
        """
        <div class="hero">
            <h1>Mockingbird Admin</h1>
            <p>
                Private workspace for collecting labeled mimic data and retraining the model. Do not deploy this app publicly.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning("Keep this app private. The public-facing prediction demo should use streamlit_app.py only.")
    collect_tab, train_tab = st.tabs(["Collect Data", "Train Model"])
    with collect_tab:
        render_collection_workspace()
    with train_tab:
        render_training_workspace()


if __name__ == "__main__":
    main()
