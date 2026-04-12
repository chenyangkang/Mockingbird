from __future__ import annotations

from dataclasses import dataclass, asdict
import csv
from typing import Iterable

from mockingbird.config import SPECIES_CSV_PATH


@dataclass(frozen=True)
class Species:
    slug: str
    common_name: str
    scientific_name: str
    mnemonic: str
    habitat_hint: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def load_species(path=SPECIES_CSV_PATH) -> list[Species]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [Species(**row) for row in reader]


def species_lookup(species_rows: Iterable[Species]) -> dict[str, Species]:
    return {row.common_name: row for row in species_rows}
