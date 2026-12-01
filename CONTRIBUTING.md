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

- **Subtitle & Aspect Presets:** Add new ASS caption styles or platform presets in `graph/broll_director.py`.
- **Voice Profiles:** Add or tune Edge-TTS / F5-TTS voice profiles in `graph/audio_sync.py`.
- **Stock Providers:** Add clean CC0 footage providers alongside `yt-dlp` (e.g., Pexels / Pixabay / Wikimedia Commons).
- **Translations:** Translate `README.md` into additional languages (`README.es.md`, `README.fr.md`, etc.).
- **Packaging:** Improve `Dockerfile` / cross-platform setup scripts (`run.sh`, `run.bat`, `run.ps1`).

---

## 📋 Pull Request Checklist

1. Keep changes focused and add/update unit tests in `tests/` for new logic.
2. Ensure `PYTHONPATH=. python -m unittest discover -s tests -v` passes.
3. **Never commit `.env`, API keys, copyrighted books, or large `.mp4`/`.wav` outputs.**
