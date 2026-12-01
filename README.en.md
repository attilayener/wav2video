<div align="center">

**🌐 Language:**
[🇻🇳 Tiếng Việt](README.md) · [🇺🇸 English](README.en.md) · [🇨🇳 简体中文](README.zh.md) · [🇯🇵 日本語](README.ja.md) · [🇰🇷 한국어](README.ko.md)

# 🎬 wav2video
### The Code-Driven Documentary Film Studio (9:16 & 16:9)
**Pure-Python Documentary & Cinematic B-Roll Video Generator for Content Creators**

<p><b>Turn any topic, declarative script (<code>.json</code>), or full book (<code>.epub</code>/<code>.pdf</code>) into broadcast-ready documentary videos.<br/>
2-Step Outline-to-Expand Scripting · Smart Subject-Aware 9:16 Crop & 4K B-Roll QC · Offline F5-TTS Voice Clone · Studio -14 LUFS Audio · Auto &le; 20 MB Compression.</b></p>

---

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Video Engine](https://img.shields.io/badge/Video%20Engine-FFmpeg%209%3A16%20%26%2016%3A9-007808?style=for-the-badge&logo=ffmpeg&logoColor=white)](https://ffmpeg.org/)
[![Voice Clone](https://img.shields.io/badge/Voice%20Clone-F5--TTS-FF6F00?style=for-the-badge)](https://github.com/SWivid/F5-TTS)
[![Local RAG](https://img.shields.io/badge/Local%20RAG-multilingual--e5--small%20%2B%20FTS5-0F766E?style=for-the-badge)](https://huggingface.co/intfloat/multilingual-e5-small)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

</div>

---

## 🏛️ Philosophy: "Filmmaking in Code, Not a Tech Demo"

Most AI video tools output static slideshows with robotic voices and off-topic stock clips. **`wav2video`** is engineered like a real documentary post-production pipeline:

* 🎬 **Dynamic Speech-Cadence Pacing (2.5s–4s)**: Cuts align to true sentence-level TTS timestamps (`audio_sentence_timings.json`), with a 2-step **Outline → Expand + Word-count Guard** supporting **1 to 15 minute** documentaries.
* 🎯 **Smart Subject-Aware 9:16 Crop + Multi-Stage QC**: Tracks edge + temporal motion + local CLIP embeddings to keep the main subject centered when cropping `16:9` footage to `9:16`, while rejecting dark, static, blurry, letterboxed, watermarked, or duplicate (`dHash`) clips.
* 📱💻 **Dual Output (`--dual`) & Auto `<= 20 MB` Compression**: Generate both **Mobile (`9:16`)** and **Laptop/YouTube (`16:9`)** masters in one run, automatically compressed under 20 MB via 2-pass H.264 (`--max-mb`), and cleaned down to final videos + `broll_script.json` + `post_info.txt`.
* 🎚️ **Broadcast Audio (`-14 LUFS`)**: Studio EQ, automatic BGM ducking, and offline F5-TTS voice cloning (`--voice clone`) or Edge-TTS profiles.

---

## 🎥 Film Gallery

<div align="center">
  <img src="assets/demo/wav2video_launch_demo.gif" width="680" alt="wav2video Dual 9:16 + 16:9 Demo" />
  <br/>
  <sub><b>1 Command → Dual Mobile (9:16) + Laptop (16:9) Output · Auto ≤ 20 MB</b> (<a href="assets/demo/wav2video_launch_demo.mp4">Watch MP4 with audio</a>)</sub>
</div>

<br/>

<table>
<tr>
<td align="center" width="50%" valign="top">

### 🐭 Universe 25 Experiment
<img src="assets/demo/demo_universe_25.gif" width="260" alt="Demo Universe 25" />

</td>
<td align="center" width="50%" valign="top">

### 🌍 Origin of Life
<img src="assets/demo/demo_khoi_nguyen.gif" width="260" alt="Demo Origin of Life" />

</td>
</tr>
</table>

---

## 🚀 Quick Start

```bash
git clone https://github.com/dungna13/wav2video.git
cd wav2video
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env             # Add your GEMINI_API_KEY
```

### Run via CLI or Desktop GUI (`app.py`):
```bash
# Launch Desktop GUI
python app.py

# Produce BOTH Mobile (9:16) & Laptop (16:9) 5-min documentary, auto-compressed <= 20 MB
./run.sh --broll "Quetzalcoatlus and the Mastery of the Skies" --duration 5 --voice vanthanhthu --sub-style tiktok_white --dual

# Mobile-only 9:16 with custom max size (e.g., 20 MB)
./run.sh --broll "Turritopsis dohrnii immortal jellyfish" --duration 7 --sub-style tiktok_white --max-mb 20
```

### Output Files per Run:
* `final_master.mp4` (`9:16` mobile) & `final_master_16x9.mp4` (`16:9` laptop when `--dual` is enabled), compressed `<= 20 MB`.
* `broll_script.json` — editable full script.
* `post_info.txt` — ready-to-paste title, caption, hook, and hashtags.

---

## 🛠️ Tech Stack

| Component | Technology | Role |
|---|---|---|
| **Orchestrator** | Pure Python 3.10+ | Linear pipeline with input-hash checkpointing |
| **Video & Audio** | FFmpeg (`imageio_ffmpeg`) | Smart crop, Reinhard color harmonization, 2-pass compression, `-14 LUFS` mix |
| **AI Director** | Google Gemini Thinking | 2-step Outline → Expand conversational Micro-Q&A scripting |
| **Voice** | F5-TTS (Offline CPU) / Edge-TTS | Voice cloning & expressive narration profiles |
| **Semantic QC** | Local CLIP + dHash + Laplacian | Subject crop ranking & clean frame filtering |
| **Book RAG** | `multilingual-e5-small` + SQLite FTS5 | Hybrid retrieval & deterministic fact verification |

---

## ⭐ Star History

<a href="https://www.star-history.com/?type=date&repos=dungna13%2Fwav2video">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=dungna13/wav2video&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=dungna13/wav2video&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=dungna13/wav2video&type=date&legend=top-left" />
 </picture>
</a>

---

## 🤝 License

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.

