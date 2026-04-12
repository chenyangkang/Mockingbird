from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import requests

from mockingbird.config import RAW_DATA_DIR
from mockingbird.species import load_species
from mockingbird.xc import download_recording, fetch_recordings_for_species, write_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a small Xeno-Canto dataset for the Mockingbird MVP.")
    parser.add_argument("--per-species", type=int, default=10, help="Maximum recordings to download per species.")
    parser.add_argument("--api-key", type=str, default="", help="Optional Xeno-Canto API key. Falls back to XENO_CANTO_API_KEY.")
    parser.add_argument(
        "--strict-licenses",
        action="store_true",
        help="Only allow CC BY, CC BY-SA, and CC0. By default, NC licenses are also accepted for local use.",
    )
    parser.add_argument(
        "--metadata-out",
        type=Path,
        default=RAW_DATA_DIR / "downloads.csv",
        help="Where to write dataset metadata.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    species_rows = load_species()
    metadata_rows: list[dict[str, str]] = []
    saved_counts: dict[str, int] = {}

    with requests.Session() as session:
        for species in species_rows:
            print(f"Fetching {species.common_name}...")
            recordings = fetch_recordings_for_species(
                species=species,
                per_species=args.per_species,
                session=session,
                api_key=args.api_key or None,
                allow_noncommercial=not args.strict_licenses,
            )
            saved_counts[species.common_name] = 0
            for recording in recordings:
                target_path = download_recording(recording, session=session)
                metadata_rows.append(
                    {
                        **asdict(recording),
                        "local_path": str(target_path),
                    }
                )
                saved_counts[species.common_name] += 1
                print(f"  saved {target_path.name}")
            if saved_counts[species.common_name] == 0:
                print(
                    "  warning: no recordings matched the current quality/license filters for this species"
                )

    write_metadata(metadata_rows, args.metadata_out)
    print(f"Wrote metadata to {args.metadata_out}")
    if args.strict_licenses:
        print("License mode: strict (BY / BY-SA / CC0 only)")
    else:
        print("License mode: local-use friendly (including BY-NC / BY-NC-SA)")
    print("Download summary:")
    for name, count in saved_counts.items():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
