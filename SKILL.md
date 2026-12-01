---
name: wav2video
description: Generate documentary and cinematic B-roll videos (9:16 mobile, 16:9 laptop, or both) from a topic, JSON script, or book using wav2video. Use when the user asks to create, edit, or automate documentary/short-form videos with voiceover, subtitles, and B-roll.
---

# `wav2video` Agent Skill

Pure-Python documentary & B-Roll video studio (`9:16`, `16:9`, or `--dual`).

## Quick Commands

Run inside the `wav2video` repository root:

```bash
# 1. Generate BOTH Mobile (9:16) and Laptop (16:9) 5-min documentary, auto-compressed <= 20 MB
./run.sh --broll "<topic>" --duration 5 --voice vanthanhthu --sub-style tiktok_white --dual

# 2. Mobile-only 9:16 with custom max file size
./run.sh --broll "<topic>" --duration 3 --voice vanthanhthu --sub-style tiktok_white --max-mb 20

# 3. Use a custom/edited broll_script.json
./run.sh --broll "<topic>" --script-file path/to/broll_script.json --dual --sub-style tiktok_white

# 4. Launch Desktop GUI
python app.py
```

## Outputs

Each run writes clean outputs into `workspace/broll_<slug>_<timestamp>/`:
- `final_master.mp4` (`9:16` mobile, `<= 20 MB` by default)
- `final_master_16x9.mp4` (`16:9` laptop when `--dual` is passed, `<= 20 MB` by default)
- `broll_script.json` (editable section-by-section script & `broll_query_en`)
- `post_info.txt` (ready-to-post title, caption, hook, hashtags)

## Verification

Run the offline unit test suite before committing changes:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```
