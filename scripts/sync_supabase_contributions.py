from __future__ import annotations

import argparse
import csv
from pathlib import Path

from mockingbird.contributions import download_storage_object, list_public_contributions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public Supabase mimic submissions into a local CSV/audio folder.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/human_mimics") / "supabase_imports",
        help="Directory where downloaded mimic audio files will be stored.",
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=Path("data/human_mimics") / "supabase_imports.csv",
        help="CSV file to write with local metadata paths for training.",
    )
    parser.add_argument(
        "--review-status",
        type=str,
        default="approved",
        help="Only sync rows with this review status. Use an empty string to sync all consented rows.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Maximum number of submissions to fetch from Supabase.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    review_status = args.review_status.strip() or None
    rows = list_public_contributions(limit=args.limit, review_status=review_status, consent_only=True)
    if not rows:
        print("No consented Supabase submissions matched the requested filter.")
        return

    exported_rows: list[dict[str, str]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        mimic_storage_path = row["mimic_storage_path"]
        species_slug = _slugify(row["species_common_name"])
        suffix = Path(mimic_storage_path).suffix or ".wav"
        local_species_dir = args.output_dir / species_slug
        local_species_dir.mkdir(parents=True, exist_ok=True)
        local_mimic_path = local_species_dir / f'{row["id"]}{suffix}'
        if not local_mimic_path.exists():
            local_mimic_path.write_bytes(download_storage_object(mimic_storage_path))

        local_reference_path = ""
        reference_storage_path = row.get("reference_storage_path", "")
        if reference_storage_path:
            reference_suffix = Path(reference_storage_path).suffix or ".wav"
            local_reference_dir = args.output_dir / "reference_uploads"
            local_reference_dir.mkdir(parents=True, exist_ok=True)
            reference_target = local_reference_dir / f'{row["id"]}{reference_suffix}'
            if not reference_target.exists():
                reference_target.write_bytes(download_storage_object(reference_storage_path))
            local_reference_path = str(reference_target)

        exported_rows.append(
            {
                "created_at": row.get("created_at", ""),
                "species_common_name": row["species_common_name"],
                "species_scientific_name": row.get("species_scientific_name", ""),
                "performer": row.get("performer", ""),
                "notes": row.get("notes", ""),
                "mimic_path": str(local_mimic_path),
                "reference_source": row.get("reference_source", ""),
                "reference_local_path": local_reference_path,
                "reference_download_url": row.get("reference_download_url", ""),
                "reference_page_url": row.get("reference_page_url", ""),
                "reference_xc_id": row.get("reference_xc_id", ""),
                "reference_recordist": row.get("reference_recordist", ""),
                "reference_type": row.get("reference_type", ""),
                "source": row.get("source", "streamlit_contribute_app"),
                "submission_id": row.get("id", ""),
                "review_status": row.get("review_status", ""),
            }
        )

    _write_csv(args.metadata_out, exported_rows)
    print(f"Downloaded {len(exported_rows)} Supabase submissions to {args.output_dir}")
    print(f"Wrote metadata CSV to {args.metadata_out}")


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _slugify(value: str) -> str:
    return value.lower().replace(" ", "_")


if __name__ == "__main__":
    main()
