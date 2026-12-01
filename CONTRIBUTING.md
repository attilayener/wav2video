# Contributing to `wav2video` / Đóng góp cho `wav2video`

Thank you for your interest in contributing to **wav2video**! Every improvement—from bug fixes and new voice/subtitle presets to documentation translations—is welcome.

---

## 🛠️ Local Setup / Cài đặt môi trường

```bash
git clone https://github.com/<your-username>/wav2video.git
cd wav2video
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Create a local `.env` if you run end-to-end LLM generation:
```bash
cp .env.example .env
```

---

## ✅ Running Tests / Chạy Unit Tests

Before opening a Pull Request, make sure the offline test suite passes:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

*(All unit tests use synthetic FFmpeg clips and mocked network/LLM calls, so they run 100% offline without API keys.)*

---

## 💡 Good First Contributions / Gợi ý đóng góp dễ bắt đầu

Pick any starter task below or open an issue to discuss your idea:

1. **Add Pexels / Pixabay CC0 Stock Video Provider** (`graph/broll_director.py`)
   - Add an optional clean CC0 footage fallback/provider alongside `yt-dlp` inside `fetch_broll_footage`.
2. **Add Custom Font & Color Picker to Desktop GUI** (`app.py`, `graph/broll_director.py`)
   - Expose subtitle font family and font size controls in `app.py` and pass them to `build_broll_ass_subtitles`.
3. **Add New Voice Profiles & Presets** (`graph/audio_sync.py`)
   - Add and benchmark new Edge-TTS / F5-TTS voice profiles in `VOICE_PROFILES` and update `app.py`.
4. **Expand Multilingual Documentation** (`README.*.md`)
   - Translate `README.en.md` into Spanish (`README.es.md`), French (`README.fr.md`), or German (`README.de.md`) and link it in the top language bar.
5. **Add `xfade` Optional Smooth Transition Flag** (`graph/broll_director.py`, `main.py`)
   - Add an optional `--transition xfade` flag in `assemble_broll_video` while keeping fast hard cuts as the default.
6. **Add Windows / macOS Docker Compose & One-Click Scripts** (`Dockerfile`, `run_app.sh`, `run_app.bat`)
   - Test and document volume mounts (`-v ./workspace:/app/workspace`) for Docker users.

---

## 📋 Pull Request Checklist

1. Keep changes focused and add/update unit tests in `tests/` for new logic.
2. Ensure `PYTHONPATH=. python -m unittest discover -s tests -v` passes.
3. **Never commit `.env`, API keys, copyrighted books, or large `.mp4`/`.wav` outputs.**

