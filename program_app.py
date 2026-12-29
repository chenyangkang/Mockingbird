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
from mockingbird import imitation, timbre
from mockingbird.retrieval import resample
from mockingbird.rule_matcher import ROOT, INDEX, load_index, match
from mockingbird.transfer import COMMON

st.set_page_config(page_title="Mockingbird · 规则识别", layout="centered")


@st.cache_resource
def gallery(index, stamp):
    if index == timbre.INDEX:
        return timbre.extend(load_index())
    return imitation.load() if index == imitation.INDEX else load_index()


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
    methods = {"模拟人怎样学鸟叫": imitation.INDEX, "直接比较四项声音特征": INDEX}
    if INDEX.is_file():
        methods["四项特征＋音色（实验）"] = timbre.INDEX
    available = [k for k, path in methods.items() if path.is_file()]
    if not available:
        st.info("本地还没有参考库。请按 README 的步骤下载公开录音并生成索引。")
        return
    method = st.selectbox("识别方法", available) if len(available) > 1 else available[0]
    index = methods[method]
    files = (index, INDEX) if index == timbre.INDEX else (index,)
    try:
        bank = gallery(index, tuple(p.stat().st_mtime_ns for p in files))
    except (OSError, ValueError) as exc:
        st.error(f"无法读取参考库。{exc}")
        return
    simulate = index == imitation.INDEX
    if simulate:
        st.caption("程序先把每句鸟叫简化成几种人可能模仿的节奏和音调，再和你的录音比较。")
    elif index == timbre.INDEX:
        st.caption("额外比较每一声的起音、粗糙程度和高低频分布。录一次就能切换方法比较。")
    else:
        st.caption("用整段录音比较停顿、节奏、重复速度和音高走向。")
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
    clip = st.audio_input("录制模仿声", key="imitation_clip")
    if clip is None:
        clip = st.file_uploader(
            "上传录音（最长 120 秒）", type=["wav", "ogg", "mp3", "flac"], key="imitation_upload"
        )
    if clip is None:
        return
    try:
        with sf.SoundFile(BytesIO(clip.getvalue())) as f:
            if f.frames > 120 * f.samplerate:
                st.warning("录音超过 120 秒，请截取想识别的片段。")
                return
            wave = resample(f.read(dtype="float32"), f.samplerate)
        search = imitation.rank if simulate else match
        hits = list(islice(search(wave, bank, choices[region]), 5))
    except (sf.LibsndfileError, ValueError) as exc:
        st.warning(f"无法识别这段录音。{exc}")
        return
    st.subheader("相似鸟声")
    st.caption("识别准确率仍然较低，请试听候选鸟声。")
    for n, row in enumerate(hits, 1):
        with st.container():
            name = " · ".join(x for x in [row["zh"], row["label"]] if x)
            st.markdown(f"**{n}. {name}**")
            if simulate:
                st.caption(
                    f"相似片段 {row['start']:.1f}–{row['end']:.1f} 秒 · 最接近的模拟方式为「{row['style']}」"
                )
            else:
                values = row["contributions"]
                cues = [k for k in sorted(values, key=values.get, reverse=True) if values[k] > 0]
                st.caption(
                    "与对照相比更相似的特征有" + "、".join(cues)
                    if cues
                    else "各项特征均未超过对照平均值。"
                )
            path = ROOT / row["audio"]
            if path.is_file():
                st.audio(
                    str(path),
                    format="audio/ogg" if path.suffix == ".ogg" else "audio/wav",
                    start_time=int(row.get("start", 0)),
                )
            else:
                st.caption("本地缺少这段参考录音，请查看原始来源。")
            st.caption(f"[{row['author']}]({row['source']}) · [来源与许可]({row['license']})")


if __name__ == "__main__":
    main()
