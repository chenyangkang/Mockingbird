"""Fetch region-specific, credited iNaturalist reference sounds for local research."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time
from urllib.parse import urlencode, urlsplit

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT/"data/03_global_search/china_v1"
CONFIG = PROJECT/"resources/configs/china_birds.csv"
LICENSES = {
    "cc-" + k: "https://creativecommons.org/licenses/" + k + "/4.0/"
    for k in ("by", "by-nc", "by-sa", "by-nc-sa")
}
LICENSES["cc0"] = "https://creativecommons.org/publicdomain/zero/1.0/"
FIELDS = "id,taxon.name,user.login,sounds.id,sounds.license_code,sounds.file_url,place_ids,observed_on"
PLACE = 6903
REGIONS = {6903: "China", 6737: "Japan", 6891: "South Korea"}


def fetch(url, dest, cap):
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix+".part")
    subprocess.run(["curl", "-fsSL", "--compressed", "--retry", "2", "--connect-timeout", "12",
                    "--max-time", "70", "--max-filesize", str(cap), "--proto", "=https",
                    "-o", str(temp), url], check=True)
    temp.replace(dest)


def slug(row):
    return row["scientific"].replace(" ", "_")


def species():
    with CONFIG.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def query(row, place=PLACE):
    params = dict(taxon_name=row["scientific"], quality_grade="research", sounds="true",
                  sound_license=",".join(LICENSES), per_page=60, place_id=place,
                  fields=FIELDS, order_by="id", order="desc", d2="2026-12-13")
    url = "https://api.inaturalist.org/v2/observations?" + urlencode(params)
    suffix = "" if place == PLACE else f"_{place}"
    dest = ROOT/"metadata"/(slug(row)+suffix+".json")
    if not dest.exists():
        fetch(url, dest, 2000000)
    return json.loads(dest.read_bytes())["results"]


def candidates(row, results, place=PLACE):
    seen = set()
    repeats = []
    for obs in results:
        name = obs["taxon"]["name"]
        if " ".join(name.split()[:2]) not in (row["scientific"], row["birdnet"]) or place not in obs["place_ids"]:
            continue
        for sound in obs["sounds"]:
            url = sound.get("file_url") or ""
            host = urlsplit(url).hostname
            code = sound.get("license_code")
            if code not in LICENSES or host not in ("static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com"):
                continue
            author = obs["user"]["login"]
            item = dict(**row, region=REGIONS[place], observation=obs["id"], author=author, date=obs.get("observed_on"),
                        taxon=name, sound=sound["id"], url=url, license=LICENSES[code],
                        source="https://www.inaturalist.org/observations/"+str(obs["id"]))
            if author in seen:
                repeats.append(item)
            else:
                seen.add(author)
                yield item
            break
    yield from repeats


def location(item):
    extension = Path(urlsplit(item["url"]).path).suffix.lower()
    if extension not in {".wav", ".mp3", ".mpga", ".aac", ".m4a", ".ogg", ".flac", ".mp4", ".aiff", ".caf", ".amr"}:
        raise ValueError(extension)
    return ROOT/"raw"/(str(int(item["sound"]))+extension)


def download(item):
    try:
        path = location(item)
        fetch(item["url"], path, 12000000)
        return {**item, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    except (ValueError, subprocess.CalledProcessError) as exc:
        print("Skipped", item["sound"], str(exc), flush=True)


FOCUS = {"白头鹎", "珠颈斑鸠", "喜鹊", "灰喜鹊", "八哥", "画眉", "鹊鸲", "乌鸫", "树麻雀", "大山雀"}


def budget(row, n):
    if row["zh"] == "白头鹎":
        return max(32, n)
    return max(16, n) if row["zh"] in FOCUS else n


def fallback_places(row):
    if row["zh"] == "白头鹤":
        return (6737, 6891)
    if row["zh"] in {"苍鹭", "斑嘴鸭", "灰椋鸟", "普通翠鸟", "白鹭", "黑鸢", "小嘴乌鸦", "普通䴓"}:
        return (6737,)
    return ()


def restore():
    """Restore the pinned public recordings. Verify every item before analysis."""
    with (CONFIG.parent/"china_recordings.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["observation"], row["sound"] = int(row["observation"]), int(row["sound"])
        u = urlsplit(row["url"])
        if u.scheme != "https" or u.hostname not in ("static.inaturalist.org", "inaturalist-open-data.s3.amazonaws.com"):
            raise ValueError("Unexpected media source")
    with ThreadPoolExecutor(5) as pool:
        received = list(pool.map(download, rows))
    missing = [r["sound"] for r, item in zip(rows,received) if not item or item["sha256"] != r["sha256"]]
    if missing:
        raise ValueError(f"Unavailable or changed public sound IDs: {missing}")
    (ROOT/"downloaded.json").write_text(json.dumps(received, ensure_ascii=False, indent=2))
    print("Verified", len(rows), "source files")


def main(n):
    jobs = []
    with ThreadPoolExecutor(5) as pool:
        last = 0.
        for row in species():
            fresh = not (ROOT/"metadata"/(slug(row)+".json")).exists()
            if fresh:
                time.sleep(max(0., 1.25 - (time.monotonic()-last)))
                last = time.monotonic()
            try:
                results = query(row)
            except (subprocess.CalledProcessError, ValueError, KeyError) as exc:
                print("Metadata failed", slug(row), str(exc), flush=True)
                continue
            items = list(candidates(row, results))
            print(slug(row), len(results), len(items), flush=True)
            for item in items[:budget(row, n)]:
                jobs.append(pool.submit(download, item))
        downloaded = [job.result() for job in jobs if job.result()]
    for row in species():
        for place in fallback_places(row):
            time.sleep(1.3)
            results = query(row, place)
            options = list(candidates(row, results, place))
            print(row["zh"], REGIONS[place], len(options), flush=True)
            with ThreadPoolExecutor(4) as pool:
                downloaded.extend(v for v in pool.map(download, options[:n]) if v)
    (ROOT/"downloaded.json").write_text(json.dumps(downloaded, ensure_ascii=False, indent=2))
    print("Downloaded", len(downloaded))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-species", type=int, default=7)
    parser.add_argument("--discover", action="store_true", help="Query the API instead of restoring the pinned sample.")
    args = parser.parse_args()
    if args.discover:
        main(args.per_species)
    else:
        restore()
