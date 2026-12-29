"""Check the packaged search against every evaluation rank and top-five list."""

import sys

from evaluate import trials
from library import rows
from calibrate_rules import V3
from mockingbird.rule_matcher import load_index, match
from mockingbird.transfer import COMMON


def verify():
    data = load_index()
    expected = rows(V3 / "predictions.csv")
    results = {(r["kind"], r["query"], r["scope"]): r for r in expected if r["kind"] != "prompt"}
    scopes = {
        "expanded": set(data["label"]),
        "regional": set(data["label"][data["zh"] != ""]),
        "practice_10": {k for k, v in zip(data["label"], data["zh"]) if v in COMMON},
    }
    for kind, name, truth, exclude, wave in trials():
        found = list(match(wave, data, exclude=exclude))
        assert all(r["group"] != exclude for r in found)
        for scope, keep in scopes.items():
            if truth not in keep:
                continue
            rank = [r["label"] for r in found if r["label"] in keep]
            check = results.pop((kind, name, scope))
            assert int(check["program"]) == rank.index(truth) + 1
            assert check["matches"] == " | ".join(rank[:5])
    assert not results
    assert not set(sys.modules).intersection(
        {"torch", "tensorflow", "mockingbird.embeddings", "birdnetlib", "ai_edge_litert"}
    )
    print("All application rankings reproduced without neural libraries.")


if __name__ == "__main__":
    verify()
