"""Standalone non-neural experiment. Run with streamlit run program_app.py."""

import csv
from io import BytesIO
from itertools import islice
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from mockingbird.retrieval import resample
from mockingbird.rule_matcher import ROOT, INDEX, load_index, match
from mockingbird.transfer import COMMON

st.set_page_config(page_title="Mockingbird · 规则识别", layout="centered")


@st.cache_resource
def gallery(stamp):
    return load_index()


def listen():
    folder = ROOT / "data/04_sliding_search/v1/full"
    path = ROOT / "data/03_global_search/china_v1/model/held_out_birds.csv"
    if not (folder.is_dir() and path.exists()):
        return
    with path.open(encoding="utf-8") as f:
        examples = {r["zh"]: r for r in reversed(list(csv.DictReader(f))) if r["zh"] in COMMON}
    if not examples:
        return
    with st.expander("先听一段鸟叫"):
        name = st.selectbox("练习鸟种", [n for n in COMMON if n in examples])
        row = examples[name]
        audio = folder / (row["sound"] + ".wav")
        if audio.exists():
            st.audio(str(audio), format="audio/wav")
            st.caption(
                f"[{row['author']}]({row['source']}) · [许可]({row['license']}) · 练习录音已从参考库排除。"
            )
        else:
            st.info("本地没有这段练习录音。")


def main():
    st.title("Mockingbird · 规则识别")
    if not INDEX.exists():
        st.info("本地还没有参考库。请按 README 的步骤下载公开录音并生成索引。")
        return
    bank = gallery(INDEX.stat().st_mtime_ns)
    scopes = {
        "常见鸟": np.isin(bank["zh"], COMMON),
        "中国鸟种": bank["zh"] != "",
        "全部鸟种": np.ones(len(bank["zh"]), bool),
    }
    choices = {
        f"{k}（{len(set(bank['label'][v]))} 种）": set(bank["label"][v]) for k, v in scopes.items()
    }
    region = st.radio("搜索范围", list(choices), horizontal=True)
    listen()
    st.write("用任意字音、哼唱或口哨模仿一句，尽量保留停顿和音调起伏。")
    clip = st.audio_input("录制模仿声")
    if clip is None:
        clip = st.file_uploader("上传录音（最长 120 秒）", type=["wav", "ogg", "mp3", "flac"])
    if clip is None:
        return
    try:
        with sf.SoundFile(BytesIO(clip.getvalue())) as f:
            if f.frames > 120 * f.samplerate:
                st.warning("录音超过 120 秒，请截取想识别的片段。")
                return
            wave = resample(f.read(dtype="float32"), f.samplerate)
        hits = list(islice(match(wave, bank, choices[region]), 5))
    except (sf.LibsndfileError, ValueError) as exc:
        st.warning(f"无法识别这段录音。{exc}")
        return
    st.subheader("相似鸟声")
    st.caption("实验结果仅供试听。下方列出每段参考录音中，比对照声音更相似的特征。")
    for n, row in enumerate(hits, 1):
        with st.container():
            name = " · ".join(x for x in [row["zh"], row["label"]] if x)
            st.markdown(f"**{n}. {name}**")
            values = row["contributions"]
            cues = [k for k in sorted(values, key=values.get, reverse=True) if values[k] > 0]
            st.caption("、".join(cues) or "各项特征均未超过对照平均值。")
            path = ROOT / row["audio"]
            if path.is_file():
                st.audio(str(path), format="audio/ogg" if path.suffix == ".ogg" else "audio/wav")
            else:
                st.caption("本地缺少这段参考录音，请查看原始来源。")
            st.caption(f"[{row['author']}]({row['source']}) · [来源与许可]({row['license']})")


if __name__ == "__main__":
    main()
