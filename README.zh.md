<div align="center">

**🌐 语言 / Language:**
[🇻🇳 Tiếng Việt](README.md) · [🇺🇸 English](README.en.md) · [🇨🇳 简体中文](README.zh.md) · [🇯🇵 日本語](README.ja.md) · [🇰🇷 한국어](README.ko.md)

# 🎬 wav2video
### 代码驱动的纪录片视频工作室 (9:16 & 16:9)
**面向内容创作者的纯 Python 纪录片与电影级 B-Roll 自动生成引擎**

<p><b>将任意主题、结构化脚本（<code>.json</code>）或整本电子书（<code>.epub</code>/<code>.pdf</code>）自动合成为电影级纪录片。<br/>
两步大纲扩写编剧 · 智能主体追踪 9:16 裁剪 · 本地 F5-TTS 语音克隆 · -14 LUFS 广电混音 · 自动压缩至 &le; 20 MB。</b></p>

</div>

---

## 🏛️ 核心特性

* 🎬 **真实语速节奏剪辑（2.5s–4s）**：基于 TTS 真实句级时间戳切分镜头，采用 **Outline → Expand 两步扩写 + 字数守卫**，稳定支持 **1–15 分钟**长视频。
* 🎯 **智能主体裁剪（Smart Crop 9:16）**：结合边缘密度、时序运动与本地 CLIP 语义评分，将 `16:9` 素材裁剪为 `9:16` 竖屏时自动锁定主体，避免裁到空天空或空地面；自动剔除黑屏、静止、模糊、黑边、水印及重复片段。
* 📱💻 **双端同步输出（`--dual`）与自动 `<= 20 MB` 压缩**：一次运行同时生成 **手机竖屏 (`9:16`)** 和 **电脑横屏 (`16:9`)** 成片，2-pass H.264 自动压缩至 20 MB 以内，并自动清理临时文件，仅保留成片、`broll_script.json` 和 `post_info.txt`。
* 🎚️ **广电级音频（`-14 LUFS`）**：支持离线 F5-TTS 声音克隆（`--voice clone`）与 Edge-TTS 风格配音，自动背景音乐闪避（Auto-Ducking）。

---

## 🚀 快速开始

```bash
git clone https://github.com/dungna13/wav2video.git
cd wav2video
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env             # 填入 GEMINI_API_KEY
```

### 命令行与桌面界面（`app.py`）：
```bash
# 启动图形界面
python app.py

# 一键同时生成 5 分钟 9:16 手机版 + 16:9 电脑版（自动压缩 <= 20 MB）
./run.sh --broll "Quetzalcoatlus and the Mastery of the Skies" --duration 5 --voice vanthanhthu --sub-style tiktok_white --dual
```

---

## 🛠️ 技术栈

| 模块 | 技术方案 | 作用 |
|---|---|---|
| **流程编排** | Python 3.10+ | 线性流水线与输入哈希断点校验 |
| **音视频引擎** | FFmpeg (`imageio_ffmpeg`) | 智能裁剪、Reinhard 色彩统一、2-pass 压缩、`-14 LUFS` 混音 |
| **AI 编剧** | Google Gemini Thinking | 两步大纲扩写与问答式通俗比喻叙事 |
| **语音合成** | F5-TTS (离线 CPU) / Edge-TTS | 本地语音克隆与多风格解说 |
| **视觉质检** | 本地 CLIP + dHash + Laplacian | 画面主体对齐与脏帧过滤 |
| **书籍 RAG** | `multilingual-e5-small` + SQLite FTS5 | 混合检索与事实核验 |

---

## 🤝 开源协议

基于 **MIT License** 开源，详见 [LICENSE](LICENSE)。
