"""Local imitation search with ranked references and no recording retention."""

import csv
from io import BytesIO

import numpy as np
import soundfile as sf
import streamlit as st

from .config import PROJECT_ROOT
from .embeddings import BirdEncoder
from .retrieval import classify_sound, search
from .transfer import COMMON, matches as transfer_matches
from .window_search import load_sequence, search_sequence

GLOBAL = PROJECT_ROOT / "data/03_global_search/china_v1/model"
MODELS = PROJECT_ROOT / "data/02_retrieval/v1"
SLIDING = PROJECT_ROOT / "data/04_sliding_search/v1"
STYLES = {
    "auto": "自动判断",
    "voice": "字音 / 哼唱",
    "rhythm": "只比节奏",
    "whistle": "口哨",
    "field": "真实鸟声",
}


def ready():
    return all((MODELS / name).exists() for name in ("reference_index.npz", "sound_model.npz"))


@st.cache_resource
def encoder():
    return BirdEncoder()


@st.cache_resource
def model(path, modified):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def load(name):
    path = MODELS / name
    return model(path, path.stat().st_mtime_ns)


@st.cache_resource
def sequences(versions):
    return load_sequence(SLIDING, GLOBAL / "transfer.npz")


def public_example(index, gallery):
    if not (MODELS / "public_examples.npz").exists():
        return None
    examples = load("public_examples.npz")
    kind = "sound" if gallery == "sounds" else "bird"
    labels = examples[kind + "_label"]
    options = [f"{i + 1:03} · {label}" for i, label in enumerate(labels)]
    choice = st.selectbox(
        "Try a public imitation",
        options,
        index=None,
        placeholder="Choose an example",
        key=f"demo_{kind}",
    )
    if choice is None:
        return None
    i = options.index(choice)
    path = PROJECT_ROOT / examples[kind + "_audio"][i]
    if not path.is_file():
        st.warning("The public imitation is missing from the local data folder.")
        return None
    if kind == "sound":
        prompt = "a recording" if examples["sound_paired"][i] else "a written name"
        st.caption(
            f"[VocalSketch](https://zenodo.org/records/1251982) · Prompted by {prompt}. "
            "The model learned ten sound types from two other collections."
        )
        keep = np.isin(index["corpus"], ["vis", "fg"])
    else:
        st.caption(
            "[BirdVox-imitation](https://birdvoximitation.weebly.com/) · Oudyk et al. · "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
            "The search excludes the recording this person heard."
        )
        keep = index["group"] != examples["bird_group"][i]
    # Never alter the cached index shared by other sessions.
    subset = {k: v[keep] for k, v in index.items() if k != "weights"}
    subset["weights"] = examples[kind + "_weights"]
    return path.read_bytes(), subset, examples, examples["bird_group"][i] if kind == "bird" else None


def label_text(zh, label):
    return f"{zh} · {label}" if zh else str(label)


def practice_prompt():
    with (GLOBAL / "held_out_birds.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    by_name = {r["zh"]: r["label"] for r in rows}
    choices = [zh for zh in COMMON if zh in by_name]
    left, right = st.columns([3, 2])
    name = left.selectbox(
        "Listen, then imitate · 先听再模仿", choices, format_func=lambda zh: label_text(zh, by_name[zh])
    )
    clips = [r for r in rows if r["zh"] == name]
    which = right.selectbox(
        "Recording · 录音",
        list(range(len(clips))),
        format_func=lambda i: f"{i + 1} / {len(clips)} · {clips[i]['date']}",
    )
    record = clips[which]
    playback = SLIDING / "playback.csv"
    item = None
    if playback.exists():
        with playback.open(encoding="utf8") as f:
            item = next((r for r in csv.DictReader(f) if r["sound"] == record["sound"]), None)
    if item and (PROJECT_ROOT / item["full"]).is_file():
        start = float(item["excerpt_start"])
        st.caption(f"全长 {float(item['seconds']):.1f} 秒 · 参考片段从 {start:.1f} 秒开始")
        jump = start > 1 and st.checkbox("跳到参考片段", key="jump_" + record["sound"])
        st.audio(
            str(PROJECT_ROOT / item["full"]), format="audio/wav", start_time=int(start) if jump else 0
        )
    else:
        st.audio(str(PROJECT_ROOT / record["audio"]), format="audio/wav")
    st.caption(
        f"[{record['author']}]({record['source']}) · {record['region']} · "
        f"[License]({record['license']}) · This recording is excluded from search."
    )
    return record["label"], record["sound"]


def library(index, practice):
    labels = index["label"]
    regional = index["zh"] != ""
    names = dict(zip(labels, index["zh"]))
    sets = {
        "All species": set(labels.tolist()),
        "China selection · 中国鸟种": set(labels[regional].tolist()),
        "Common birds · 常见鸟": set(labels[np.isin(index["zh"], COMMON)].tolist()),
    }
    group = st.radio(
        "Search library",
        list(sets),
        index=2 if practice else 0,
        key=f"where_{practice}",
        horizontal=True,
        format_func=lambda key: f"{key} ({len(sets[key])})",
    )
    options = sorted(sets[group], key=lambda label: (names[label] == "", label))
    if practice:
        return options, *practice_prompt()
    selected = st.multiselect(
        "Limit to likely species (optional)",
        options,
        format_func=lambda label: label_text(names[label], label),
        placeholder=f"Search {len(options)} species",
    )
    return selected or options, None, None


def render_matcher():
    index = load("reference_index.npz")
    sounds = load("sound_model.npz")
    expanded = (GLOBAL / "transfer.npz").is_file()
    modes = ["Sound type", "Species", "Song examples"]
    if expanded:
        modes = ["Species", "Practice · 听声模仿", "Sound type", "Song examples"]
    st.markdown(
        """
        <div class="hero"><h1>Mockingbird</h1>
        <p>Heard a bird but missed the recording? Hum, whistle or say the rhythm you remember.</p></div>
    """,
        unsafe_allow_html=True,
    )
    if expanded:
        st.caption(
            "Our goal is worldwide identification from a human imitation. "
            "We learn common patterns in rhythm and pitch so new birds can be added from field recordings."
        )
    mode = st.radio("Search by", modes, horizontal=True)
    gallery = {"Sound type": "sounds", "Song examples": "songs"}.get(mode, "species")
    candidates, target, exclude, prompt = None, None, None, None
    practice = mode == "Practice · 听声模仿"
    global_search = expanded and gallery == "species"
    paths = (
        GLOBAL / "transfer.npz",
        SLIDING / "sequences.npz",
        SLIDING / "voice.npz",
        SLIDING / "background.npz",
    )
    sliding = global_search and all(p.is_file() for p in paths)
    if global_search:
        wide = load(GLOBAL / "transfer.npz")
        candidates, target, prompt = library(wide, practice)
        if not practice:
            st.caption("Experimental matches. To try 白头鹎, choose Practice · 听声模仿.")
        if sliding:
            style = st.radio("发声方式", list(STYLES), format_func=STYLES.get, horizontal=True)
            st.caption("随口用“滴、嘎、咕”模仿一句，保留长短、停顿和高低变化。气声多时可选“只比节奏”。")
    elif gallery == "sounds":
        st.caption(" · ".join(sounds["classes"]))
    else:
        labels = sorted(set(index["label"][index["gallery"] == gallery].tolist()))
        if gallery == "species":
            candidates = st.multiselect(
                "Limit to likely species (optional)",
                labels,
                placeholder=f"Search all {len(labels)} species",
            )
        else:
            st.caption(" · ".join(labels))
        st.caption("Experimental matches. The closest sound may belong to another species.")
    duration = 120 if sliding else 30
    mic = st.audio_input(f"Record a phrase · 最长 {duration} 秒", key=f"mic_{prompt}")
    upload = st.file_uploader(
        "Or choose an audio file", type=["wav", "ogg", "flac", "mp3"], key=f"upload_{prompt}"
    )
    clip = mic or upload
    if clip is None:
        if practice:
            return
        if global_search and not set(candidates).issuperset(load("public_examples.npz")["bird_label"]):
            return
        example = public_example(index, gallery)
        if example is None:
            return
        raw, index, sounds, exclude = example
        media_type = "audio/wav"
    else:
        raw, media_type = clip.getvalue(), clip.type
    try:
        with sf.SoundFile(BytesIO(raw)) as f:
            if f.frames > f.samplerate * duration:
                st.warning(f"Choose a clip of {duration} seconds or less.")
                return
            sr = f.samplerate
            audio = f.read(dtype="float32")
        st.audio(raw, format=media_type)
        with st.spinner("Comparing sounds…"):
            if sliding:
                seq = sequences(tuple(p.stat().st_mtime_ns for p in paths))
                matches = search_sequence(
                    audio, sr, wide, seq, encoder(), candidates, exclude, style=style
                )
            elif global_search:
                matches = transfer_matches(audio, sr, wide, encoder(), candidates, exclude)
            elif mode == "Sound type":
                guesses = classify_sound(audio, sr, sounds, encoder())
                matches = search(audio, sr, index, "sounds", limit=len(guesses), encoder=encoder())
                by_name = {m["label"]: m for m in matches}
                matches = [by_name[name] for name in guesses[:3]]
            else:
                matches = search(
                    audio,
                    sr,
                    index,
                    gallery,
                    limit=5,
                    candidates=candidates,
                    encoder=encoder() if mode == "Species" else None,
                )
    except (ValueError, sf.LibsndfileError) as exc:
        st.warning(str(exc))
        return
    st.subheader("Closest matches")
    if sliding:
        used = matches[0]["style"]
        st.caption(f"本次按「{STYLES[used]}」匹配 · 可切换发声方式，用同一段录音再比一次。")
    if target:
        order = [m["label"] for m in matches]
        if target in order:
            st.caption(f"The practice bird ranked {order.index(target) + 1} of {len(candidates)}.")
        else:
            st.caption("The practice bird was outside the first five matches.")
    for rank, match in enumerate(matches, 1):
        cols = st.columns([1, 1], vertical_alignment="center")
        with cols[0]:
            name = label_text(match.get("zh"), match["label"])
            st.markdown(f"**{rank}. {name}**")
            cue = "" if mode == "Sound type" else match["cue"] + " · "
            credit = f"[{match['author']}]({match['source']})"
            if match["license"]:
                link = "Dataset" if "zenodo.org" in match["license"] else "License"
                credit += f" · [{link}]({match['license']})"
            st.caption(cue + credit)
            if match.get("zh") == "白头鹤":
                st.caption("Only one recording. Other cranes may be audible.")
        with cols[1]:
            path = PROJECT_ROOT / match["audio"]
            if path.is_file():
                start = 0
                if "start" in match:
                    start = int(match["start"])
                    st.caption(
                        f"匹配片段 {match['start']:.1f}–{match['end']:.1f} 秒 · "
                        f"录音全长 {match['seconds']:.1f} 秒"
                    )
                fmt = "audio/ogg" if path.suffix.lower() == ".ogg" else "audio/wav"
                st.audio(str(path), format=fmt, start_time=start)
            else:
                st.caption("Preview unavailable locally.")
