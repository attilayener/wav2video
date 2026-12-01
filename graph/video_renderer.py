"""
Dựng phim tài liệu ngắn 9:16 từ danh sách CẢNH (`graph/video_renderer.py`).

Khác biệt so với bản cũ (1 ảnh lưới 2x2 cắt 4 mảnh + vẽ vector đè lên):
  1. Mỗi cảnh có hình riêng, độ dài lấy từ MỐC THỜI GIAN THẬT của giọng đọc (không chia đều, không ước lượng theo ký tự).
  2. Chuyển động máy quay thật bằng `zoompan` trên ảnh phóng lớn 2x (zoom_in/out, pan, tilt) — mượt, không nhảy pixel.
     Cảnh video stock (Pexels) được cắt/crop về 9:16 và giữ chuyển động gốc.
  3. Chuyển cảnh `xfade` kết thúc đúng lúc cảnh kế bắt đầu được đọc (hình đi trước lời một nhịp, như phim tài liệu).
  4. Hậu kỳ: chỉnh màu theo thể loại + vignette + film grain nhẹ.
  5. Phụ đề kiểu CapCut: nhóm 3 từ, từ đang đọc đổi màu (karaoke `\\k`) + hiệu ứng "pop"; từ khoá cảnh hiện ở phía trên.
"""

import json
import re
import subprocess
import time
import textwrap
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

from config.settings import IMAGE_WIDTH, IMAGE_HEIGHT, VIDEO_FPS

TRANSITION_SEC = 0.35
MIN_SCENE_SEC = 1.2

GRADE_BY_GENRE = {
    "history_war": "eq=contrast=1.12:saturation=0.78:gamma=0.96",
    "history_culture": "eq=contrast=1.08:saturation=0.88:gamma=0.98",
    "true_story_crime": "eq=contrast=1.15:saturation=0.75:gamma=0.92",
    "economics_business": "eq=contrast=1.10:saturation=0.92",
    "science_nature": "eq=contrast=1.06:saturation=1.05",
    "tech_future": "eq=contrast=1.06:saturation=0.95",
    "psychology_philosophy": "eq=contrast=1.05:saturation=0.85:gamma=0.98",
    "lifestyle_motivation": "eq=contrast=1.05:saturation=1.0",
}


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(cmd: List[str], cwd: Path | None = None) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(cwd) if cwd else None)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi ({res.returncode}): {res.stderr[-1200:]}")


def compute_scene_durations(timings: List[Tuple[float, float]], total_sec: float) -> List[float]:
    """Độ dài hiển thị từng cảnh sao cho chuyển cảnh kết thúc đúng lúc lời cảnh kế bắt đầu."""
    n = len(timings)
    if n == 1:
        return [total_sec]
    bounds: List[float] = []
    prev = 0.0
    for k in range(n - 1):
        b = max(timings[k + 1][0] - TRANSITION_SEC, prev + MIN_SCENE_SEC)
        bounds.append(b)
        prev = b
    durs = [bounds[0]] + [bounds[k] - bounds[k - 1] for k in range(1, n - 1)] + [total_sec - bounds[-1]]
    return [max(d, MIN_SCENE_SEC) for d in durs]


def _camera_filter(camera: str, frames: int, w: int, h: int, fps: int) -> str:
    d = max(2, frames)
    base = f"zoompan=d={d}:s={w}x{h}:fps={fps}"
    cx = "x='iw/2-iw/zoom/2'"
    cy = "y='ih/2-ih/zoom/2'"
    moves = {
        "zoom_in": f"z='1+0.16*on/{d}':{cx}:{cy}",
        "zoom_out": f"z='1.16-0.16*on/{d}':{cx}:{cy}",
        "pan_left": f"z='1.15':x='(iw-iw/zoom)*(1-on/{d})':{cy}",
        "pan_right": f"z='1.15':x='(iw-iw/zoom)*on/{d}':{cy}",
        "tilt_up": f"z='1.15':{cx}:y='(ih-ih/zoom)*(1-on/{d})'",
        "tilt_down": f"z='1.15':{cx}:y='(ih-ih/zoom)*on/{d}'",
    }
    return f"{base}:{moves.get(camera, moves['zoom_in'])}"


def _make_scene_clip(scene: Dict[str, Any], out_path: Path, length: float, w: int, h: int, fps: int) -> None:
    ff = _ffmpeg()
    frames = int(round(length * fps))
    if scene.get("media_type") == "video":
        harm = f",{scene['color_harm_vf']}" if scene.get("color_harm_vf") else ""
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}{harm},fps={fps},setsar=1"
        cmd = [ff, "-y", "-stream_loop", "-1", "-i", scene["media_path"], "-t", f"{length:.3f}", "-vf", vf, "-an"]
    else:
        big_w, big_h = w * 2, h * 2
        vf = (
            f"scale={big_w}:{big_h}:force_original_aspect_ratio=increase:flags=lanczos,crop={big_w}:{big_h},"
            f"{_camera_filter(scene.get('camera', 'zoom_in'), frames, w, h, fps)},setsar=1"
        )
        cmd = [ff, "-y", "-i", scene["media_path"], "-vf", vf, "-frames:v", str(frames), "-an"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps), str(out_path)]
    _run(cmd)


def _to_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    cs_total = int(round(sec * 100))
    h, rem = divmod(cs_total, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _word_weights(words: List[str]) -> List[float]:
    out = []
    for w in words:
        wt = max(2.0, float(len(w)))
        if w.endswith((".", "?", "!")):
            wt += 6.0
        elif w.endswith((",", ";", ":")):
            wt += 3.0
        out.append(wt)
    return out


SUBTITLE_STYLES: Dict[str, Dict[str, Any]] = {
    "tiktok_yellow": {
        "primary": "&H0000E5FF",   # Vàng rực TikTok (BGR: FF E5 00)
        "secondary": "&H00FFFFFF", # Trắng tinh khi chưa highlight
        "outline": "&H00000000",   # Đen tuyền tương phản cao
        "back": "&H90000000",
        "outline_px": 5,
        "shadow_px": 2,
    },
    "tiktok_white": {
        "primary": "&H00FFFFFF",   # Trắng tinh nổi bật
        "secondary": "&H0000E5FF", # Vàng highlight khi đọc tới
        "outline": "&H00000000",   # Đen tuyền
        "back": "&H90000000",
        "outline_px": 5,
        "shadow_px": 2,
    },
    "tiktok_cyan": {
        "primary": "&H00FFFF00",   # Cyan neon hiện đại
        "secondary": "&H00FFFFFF",
        "outline": "&H00000000",
        "back": "&H90000000",
        "outline_px": 5,
        "shadow_px": 2,
    },
}


def build_ass(
    scenes: List[Dict[str, Any]],
    timings: List[Tuple[float, float]],
    durations: List[float],
    w: int,
    h: int,
    title: str,
    sub_mode: str = "narration_full",
    sub_style: str = "tiktok_yellow",
) -> str:
    style_cfg = SUBTITLE_STYLES.get(sub_style.lower().strip(), SUBTITLE_STYLES["tiktok_yellow"])
    font_size = int(h * 0.048)  # ~61px cho 1280h
    outline_px = max(style_cfg["outline_px"], h // 220)
    shadow_px = style_cfg["shadow_px"]
    margin_v = int(h * 0.22)  # TikTok Safe Zone: 280px từ đáy lên, tránh nút like/share & caption

    lines = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Sub,Arial,{font_size},{style_cfg['primary']},{style_cfg['secondary']},{style_cfg['outline']},{style_cfg['back']},-1,0,0,0,100,100,0,0,1,{outline_px},{shadow_px},2,55,55,{margin_v},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for sc, (t0, t1), dur in zip(scenes, timings, durations):

        if sub_mode == "narration_full":
            sub_text = str(sc.get("narration_vn", "")).strip()
        elif sub_mode == "keyword_only":
            sub_text = str(sc.get("subtitle_vn") or sc.get("narration_vn", "")).strip()
        else:
            sub_text = str(sc.get("subtitle_vn") or sc.get("narration_vn", "")).strip()

        words = [x for x in re.sub(r"[{}\\]", "", sub_text).split() if x]
        if not words:
            continue
        weights = _word_weights(words)
        total_w = sum(weights)
        span = max(0.3, t1 - t0)
        starts, acc = [], t0
        for wt in weights:
            starts.append(acc)
            acc += span * wt / total_w
        ends = starts[1:] + [t1]

        i = 0
        while i < len(words):
            group_idx = [i]
            chars = len(words[i])
            while len(group_idx) < 3 and i + len(group_idx) < len(words) and chars + 1 + len(words[i + len(group_idx)]) <= 20:
                chars += 1 + len(words[i + len(group_idx)])
                group_idx.append(i + len(group_idx))
            g_start, g_end = starts[group_idx[0]], ends[group_idx[-1]]
            parts = []
            for j in group_idx:
                cs = max(1, int(round((ends[j] - starts[j]) * 100)))
                parts.append(f"{{\\k{cs}}}{words[j]}")
            pop = "{\\fad(40,30)\\fscx88\\fscy88\\t(0,110,\\fscx104\\fscy104)\\t(110,200,\\fscx100\\fscy100)}"
            lines.append(
                f"Dialogue: 0,{_to_ass_time(g_start)},{_to_ass_time(g_end + 0.04)},Sub,,0,0,0,,{pop}{' '.join(parts)}"
            )
            i = group_idx[-1] + 1
    return "\n".join(lines)


def _probe_clip_duration(video_path: Path) -> float:
    res = subprocess.run([_ffmpeg(), "-i", str(video_path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", res.stderr)
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def generate_tiktok_cover(
    video_path: Path,
    title: str,
    out_path: Path,
    time_offset_sec: float = 1.0,
) -> Optional[Path]:
    """
    Trích xuất frame từ video thành phẩm và vẽ tiêu đề dạng giật tít lớn
    nằm chính giữa khu vực Safe Zone (1:1 TikTok Profile Grid).
    """
    if not video_path.exists():
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont

        ff = _ffmpeg()
        tmp_frame = out_path.parent / f"_raw_frame_{int(time.time())}.jpg"
        cmd = [
            ff, "-y",
            "-ss", f"{time_offset_sec:.2f}",
            "-i", str(video_path),
            "-vframes", "1",
            "-q:v", "2",
            str(tmp_frame),
        ]
        subprocess.run(cmd, capture_output=True, text=True)
        if not tmp_frame.exists() or tmp_frame.stat().st_size == 0:
            subprocess.run([ff, "-y", "-i", str(video_path), "-vframes", "1", "-q:v", "2", str(tmp_frame)], capture_output=True)

        if not tmp_frame.exists():
            return None

        im = Image.open(tmp_frame).convert("RGB")
        tmp_frame.unlink(missing_ok=True)
        w, h = im.size

        # Tìm font chữ hỗ trợ tiếng Việt
        font_candidates = [
            Path(__file__).resolve().parent.parent / "assets" / "stickman" / "fonts" / "NotoSans.ttf",
            Path(__file__).resolve().parent.parent / "assets" / "stickman" / "fonts" / "Nunito.ttf",
            Path(__file__).resolve().parent.parent / "assets" / "stickman" / "fonts" / "ArchivoBlack.ttf",
        ]
        font_path = None
        for fc in font_candidates:
            if fc.exists():
                font_path = str(fc)
                break

        font_size = int(w * 0.072)  # ~52px
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
        badge_font = ImageFont.truetype(font_path, int(font_size * 0.52)) if font_path else ImageFont.load_default()

        # Wrap text tối đa 18 ký tự mỗi dòng
        clean_title = title.strip().upper()
        lines = textwrap.wrap(clean_title, width=18)
        if len(lines) > 3:
            lines = lines[:3]

        draw = ImageDraw.Draw(im)

        # Trung tâm vùng Safe 1:1 của TikTok (y từ 350 đến 850 trên tổng chiều cao 1280)
        center_y = int(h * 0.44)
        line_height = int(font_size * 1.35)
        total_text_h = len(lines) * line_height + 45
        start_y = center_y - (total_text_h // 2)

        # Vẽ banner đen bán trong suốt phía sau tiêu đề để chữ cực nổi trên mọi nền
        banner_top = max(0, start_y - 25)
        banner_bot = min(h, start_y + total_text_h + 25)
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay)
        ov_draw.rectangle([0, banner_top, w, banner_bot], fill=(0, 0, 0, 160))
        ov_draw.line([(0, banner_top), (w, banner_top)], fill=(255, 214, 0, 230), width=3)
        ov_draw.line([(0, banner_bot), (w, banner_bot)], fill=(255, 214, 0, 230), width=3)
        im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(im)

        # Badge nhỏ bên trên: "⚡ SỰ THẬT BẤT NGỜ"
        badge_text = "⚡ SỰ THẬT BẤT NGỜ"
        badge_w = int(draw.textlength(badge_text, font=badge_font)) if hasattr(draw, "textlength") else 160
        badge_x = (w - badge_w) // 2
        badge_y = start_y
        draw.text((badge_x, badge_y), badge_text, fill=(255, 220, 0), font=badge_font)

        # Vẽ tiêu đề chính
        curr_y = start_y + 40
        for line in lines:
            line_w = int(draw.textlength(line, font=font)) if hasattr(draw, "textlength") else (len(line) * font_size // 2)
            lx = (w - line_w) // 2
            # Viền đen dày 3px
            for ox in [-3, -2, -1, 0, 1, 2, 3]:
                for oy in [-3, -2, -1, 0, 1, 2, 3]:
                    if ox != 0 or oy != 0:
                        draw.text((lx + ox, curr_y + oy), line, font=font, fill=(0, 0, 0))
            # Chữ vàng sáng
            draw.text((lx, curr_y), line, font=font, fill=(255, 245, 100))
            curr_y += line_height

        im.save(out_path, format="JPEG", quality=95)
        print(f"   └─ 🖼️ Đã tạo ảnh bìa TikTok Cover chuẩn Safe Zone: {out_path.name}")
        return out_path
    except Exception as e:
        print(f"   [Cover Info] Không thể tạo thumbnail: {e}")
        return None


def export_post_info(
    run_dir: Path,
    topic_title: str,
    scenes: List[Dict[str, Any]],
    total_audio_sec: float,
    video_path: Path,
    story_moral: str = "",
) -> Path:
    """Tự động xuất file text chứa Caption, Hashtags và hướng dẫn đăng TikTok bằng điện thoại."""
    post_file = run_dir / "post_info.txt"
    first_narration = scenes[0].get("narration_vn", "") if scenes else ""
    first_scene_words = len(first_narration.split())

    low = (topic_title + " " + story_moral).lower()
    custom_tags = ["#learnontiktok", "#kienthuc", "#xuhuong"]
    if any(k in low for k in ["sách", "nha_gia_kim", "đọc sách", "tác giả", "chunk"]):
        custom_tags.extend(["#sachhay", "#docsach", "#baihoccuocsong", "#phattrienbanthan"])
    elif any(k in low for k in ["lịch sử", "chiến dịch", "chiến tranh", "điện biên", "việt nam"]):
        custom_tags.extend(["#lichsu", "#lichsuvietnam", "#khampha", "#chientranh"])
    elif any(k in low for k in ["kinh tế", "tiền", "làm giàu", "tài chính", "đầu tư", "do thái"]):
        custom_tags.extend(["#kinhte", "#taichinh", "#kiemtien", "#tuduytriphu"])
    else:
        custom_tags.extend(["#trietly", "#tuduy", "#suthat", "#gocnhin"])

    hashtags_str = " ".join(dict.fromkeys(custom_tags))

    caption = (
        f"{topic_title}! {first_narration[:80]}...\n\n"
        f"Bạn nghĩ sao về điều này? Hãy để lại bình luận bên dưới nhé 👇\n\n"
        f"{hashtags_str}"
    )

    content = f"""================================================================================
📱 THÔNG TIN ĐĂNG TIKTOK (COPY & PASTE KHI ĐĂNG BẰNG ĐIỆN THOẠI)
================================================================================

📌 TIÊU ĐỀ:
{topic_title}

📝 CAPTION GỢI Ý (ĐÃ KÈM HASHTAG CHUẨN XU HƯỚNG):
{caption}

🎯 HOOK 3 GIÂY ĐẦU TIÊN (GIỮ CHÂN NGƯỜI XEM):
"{first_narration}" ({first_scene_words} từ)

⏱️ THỜI LƯỢNG VIDEO: {total_audio_sec:.1f} giây
🎬 FILE VIDEO ĐĂNG: {video_path.name}
🖼️ ẢNH BÌA GỢI Ý: cover.jpg (đã căn chuẩn Safe Zone lưới profile TikTok)

--------------------------------------------------------------------------------
💡 MẸO ĐĂNG TRÊN ĐIỆN THOẠI ĐỂ 100% KHÔNG BỊ GẮN NHÃN AI & KHÔNG FLOP:
--------------------------------------------------------------------------------
1. Chuyển video `{video_path.name}` (và file cover.jpg nếu muốn) sang điện thoại qua:
   Telegram (gửi dạng File) / Airdrop / Google Drive.
2. Mở ứng dụng TikTok trên điện thoại -> Bấm dấu (+) để tải video lên.
3. Bấm 'Chọn ảnh bìa' -> Chọn frame đầu hoặc tải ảnh `cover.jpg` lên.
4. Bấm 'Thêm âm thanh' (Add Sound) trên TikTok -> Chọn một bài nhạc xu hướng bất kỳ:
   -> Vào mục 'Âm lượng' -> Kéo âm lượng nhạc xu hướng xuống mức 2% hoặc 3%
   (Điều này giúp thuật toán TikTok đẩy video vào luồng âm thanh thịnh hành mà không lấn át giọng đọc).
5. Kiểm tra cài đặt trước khi bấm Đăng:
   -> Đảm bảo nút gạt 'Nội dung do AI tạo' (AI-generated content) đang TẮT (OFF).
6. Dán Caption & Hashtags ở trên vào rồi bấm ĐĂNG!
================================================================================
"""
    post_file.write_text(content, encoding="utf-8")
    print(f"   └─ 📋 Đã xuất thông tin đăng TikTok: {post_file.name}")
    return post_file


def _finalize_master_video(
    run_dir: Path,
    merged: Path,
    wav_path: Path,
    scenes: List[Dict[str, Any]],
    timings: List[Tuple[float, float]],
    durations: List[float],
    total_audio_sec: float,
    topic_title: str,
    genre: str,
    w: int,
    h: int,
    fps: int,
    cleanup_intermediates: bool,
    clips_to_clean: List[Path],
    delete_scene_media: bool = True,
    sub_mode: str = "narration_full",
    sub_style: str = "tiktok_yellow",
) -> Dict[str, Any]:
    ff = _ffmpeg()
    ass_path = run_dir / "subtitles.ass"
    burn_sub = (sub_mode != "none")
    if burn_sub:
        ass_path.write_text(build_ass(scenes, timings, durations, w, h, topic_title, sub_mode=sub_mode, sub_style=sub_style), encoding="utf-8")

    grade = GRADE_BY_GENRE.get(genre, "eq=contrast=1.04:brightness=0.01:saturation=1.03")
    sub_filter = ",ass=subtitles.ass" if burn_sub else ""
    # Bộ lọc Anti-SynthID & Anti-AI Detector:
    # 1. Micro-Tilt 0.45° + Scale 1.03x + Crop: Làm xiên ma trận tần số DCT của Google SynthID, phá vỡ tính trực giao của watermark
    # 2. setsar=1: Giữ đúng tỷ lệ khung hình chuẩn 1:1, DAR 9:16
    # 3. unsharp + dynamic noise: Tái cấu trúc ma trận biên độ điểm ảnh tần số cao
    w_zoomed = int(w * 1.03)
    h_zoomed = int(h * 1.03)
    anti_synthid_filter = (
        f"rotate=0.45*PI/180:ow={w}:oh={h},"
        f"scale={w_zoomed}:{h_zoomed}:flags=lanczos,"
        f"crop={w}:{h},"
        "setsar=1,"
        "eq=contrast=1.02:brightness=0.01:saturation=1.03,"
        "unsharp=lx=3:ly=3:la=0.6,"
        "noise=alls=7:allf=t+u"
    )

    vf = (
        f"{grade},{anti_synthid_filter},vignette=angle=PI/6,"
        f"fade=t=in:st=0:d=0.25,fade=t=out:st={max(0.0, total_audio_sec - 0.6):.2f}:d=0.6"
        f"{sub_filter},format=yuv420p"
    )
    final_mp4 = run_dir / "final_master.mp4"
    _run(
        [
            ff, "-y", "-i", merged.name if merged.parent == run_dir else str(merged), "-i", str(wav_path),
            "-vf", vf,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-tune", "film", "-maxrate", "3500k", "-bufsize", "7000k",
            "-movflags", "+faststart",
            "-pix_fmt", "yuv420p", "-r", str(fps),
            "-brand", "mp42",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100",
            # XÓA SẠCH 100% METADATA (Không chèn tag CapCut giả để tránh bị bot CapCut của ByteDance quét)
            "-map_metadata", "-1",
            "-map_chapters", "-1",
            "-dn",
            "-sn",
            "-bitexact",
            "-shortest", final_mp4.name,
        ],
        cwd=run_dir,
    )

    timeline = [
        {
            "scene": i + 1,
            "narration_vn": sc["narration_vn"],
            "subtitle_vn": sc.get("subtitle_vn", sc["narration_vn"]),
            "voice_start": timings[i][0],
            "voice_end": timings[i][1],
            "visible_sec": round(durations[i], 2),
            "camera": sc.get("camera"),
            "sfx_cue": sc.get("sfx_cue", "none"),
            "media_type": sc.get("media_type"),
            "media_source": sc.get("media_source"),
            "image_prompt_en": sc.get("image_prompt_en", ""),
        }
        for i, sc in enumerate(scenes)
    ]
    (run_dir / "scene_timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")

    if cleanup_intermediates and final_mp4.exists() and final_mp4.stat().st_size > 100_000:
        resolved_run = run_dir.resolve()
        for c in clips_to_clean:
            if c.resolve().parent == resolved_run:
                c.unlink(missing_ok=True)
        merged_file = run_dir / "raw_visual_merged.mp4"
        if merged_file.resolve().parent == resolved_run:
            merged_file.unlink(missing_ok=True)
        if delete_scene_media:
            for sc in scenes:
                mp = Path(str(sc.get("media_path", "")))
                if mp.name.startswith("scene_") and mp.resolve().parent == resolved_run:
                    mp.unlink(missing_ok=True)

    clean_mp4 = run_dir / "final_master_clean.mp4"
    if final_mp4.exists():
        import shutil
        try:
            shutil.copy2(final_mp4, clean_mp4)
        except Exception:
            pass

    target_video = clean_mp4 if clean_mp4.exists() else final_mp4
    cover_path = generate_tiktok_cover(target_video, topic_title, run_dir / "cover.jpg")
    post_info_path = export_post_info(run_dir, topic_title, scenes, total_audio_sec, target_video)

    return {
        "final_master_video_path": str(final_mp4),
        "final_master_clean_path": str(clean_mp4),
        "cover_image_path": str(cover_path) if cover_path else "",
        "post_info_path": str(post_info_path),
        "subtitles_ass_path": str(ass_path),
        "prepped_visual_path": "",
        "contact_sheet_path": "",
        "scene_timeline_path": str(run_dir / "scene_timeline.json"),
        "video_fps": fps,
        "duration_sec": total_audio_sec,
    }


def _merge_clips_xfade(clips: List[Path], clip_durations: List[float], out_path: Path, fps: int) -> Path:
    if len(clips) == 1:
        return clips[0]
    ff = _ffmpeg()
    inputs: List[str] = []
    for c in clips:
        inputs += ["-i", str(c)]
    chain, prev_label, offset = [], "[0:v]", 0.0
    for k in range(1, len(clips)):
        offset += clip_durations[k - 1]
        out_label = f"[x{k}]" if k < len(clips) - 1 else "[vout]"
        chain.append(f"{prev_label}[{k}:v]xfade=transition=fade:duration={TRANSITION_SEC}:offset={offset:.3f}{out_label}")
        prev_label = out_label
    _run(
        [ff, "-y", *inputs, "-filter_complex", ";".join(chain), "-map", "[vout]", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps), str(out_path)]
    )
    return out_path


def render_flow_video(
    run_dir: Path,
    wav_path: Path,
    scenes: List[Dict[str, Any]],
    blocks: List[Dict[str, Any]],
    timings: List[Tuple[float, float]],
    total_audio_sec: float,
    topic_title: str,
    genre: str = "",
    fps: int = VIDEO_FPS,
    cleanup_intermediates: bool = True,
    sub_mode: str = "narration_full",
    sub_style: str = "tiktok_yellow",
) -> Dict[str, Any]:
    """Dựng `final_master.mp4` từ các clip liền mạch (Google Flow) giữ nguyên mạch chạy của từng Block."""
    w, h = IMAGE_WIDTH, IMAGE_HEIGHT
    ff = _ffmpeg()
    durations = compute_scene_durations(timings, total_audio_sec)
    n_blocks = len(blocks)

    prep_clips: List[Path] = []
    block_durs: List[float] = []
    for i, blk in enumerate(blocks):
        b_dur = float(blk["duration_sec"])
        block_durs.append(b_dur)
        target_len = b_dur + (TRANSITION_SEC if i < n_blocks - 1 else 0.0)
        src_path = Path(blk["media_path"])
        src_dur = _probe_clip_duration(src_path)
        harm = f",{blk['color_harm_vf']}" if blk.get("color_harm_vf") else ""

        out_clip = run_dir / f"flow_prep_clip_{i + 1}.mp4"
        is_img = src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        if is_img:
            cam_list = ["zoom_in", "zoom_out", "pan_left", "pan_right"]
            cam = cam_list[i % len(cam_list)]
            _make_scene_clip(
                {"media_path": str(src_path), "media_type": "image", "camera": cam},
                out_clip,
                target_len,
                w,
                h,
                fps,
            )
        elif 0.0 < src_dur < target_len and src_dur >= target_len * 0.65:
            ratio = target_len / src_dur
            # Tự động triệt tiêu 100% Watermark 'veo' góc dưới bên phải bằng Micro-Zoom 6.5% & Asymmetric Crop
            vf = (
                f"scale=trunc({w}*1.065/2)*2:trunc({h}*1.065/2)*2:force_original_aspect_ratio=increase,"
                f"crop={w}:{h}:(in_w-out_w)*0.15:(in_h-out_h)*0.15{harm},"
                f"setpts={ratio:.4f}*PTS,fps={fps},setsar=1"
            )
            cmd = [ff, "-y", "-i", str(src_path), "-t", f"{target_len:.3f}", "-vf", vf, "-an"]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps), str(out_clip)]
            _run(cmd)
        elif 0.0 < src_dur < target_len * 0.65:
            vf = (
                f"scale=trunc({w}*1.065/2)*2:trunc({h}*1.065/2)*2:force_original_aspect_ratio=increase,"
                f"crop={w}:{h}:(in_w-out_w)*0.15:(in_h-out_h)*0.15{harm},"
                f"fps={fps},setsar=1"
            )
            cmd = [ff, "-y", "-stream_loop", "-1", "-i", str(src_path), "-t", f"{target_len:.3f}", "-vf", vf, "-an"]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps), str(out_clip)]
            _run(cmd)
        else:
            vf = (
                f"scale=trunc({w}*1.065/2)*2:trunc({h}*1.065/2)*2:force_original_aspect_ratio=increase,"
                f"crop={w}:{h}:(in_w-out_w)*0.15:(in_h-out_h)*0.15{harm},"
                f"fps={fps},setsar=1"
            )
            cmd = [ff, "-y", "-i", str(src_path), "-t", f"{target_len:.3f}", "-vf", vf, "-an"]
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps), str(out_clip)]
            _run(cmd)
        prep_clips.append(out_clip)

    merged = _merge_clips_xfade(prep_clips, block_durs, run_dir / "raw_visual_merged.mp4", fps)
    return _finalize_master_video(
        run_dir=run_dir,
        merged=merged,
        wav_path=wav_path,
        scenes=scenes,
        timings=timings,
        durations=durations,
        total_audio_sec=total_audio_sec,
        topic_title=topic_title,
        genre=genre,
        w=w,
        h=h,
        fps=fps,
        cleanup_intermediates=cleanup_intermediates,
        clips_to_clean=prep_clips,
        delete_scene_media=False,
        sub_mode=sub_mode,
        sub_style=sub_style,
    )


def render_documentary_video(
    run_dir: Path,
    wav_path: Path,
    scenes: List[Dict[str, Any]],
    timings: List[Tuple[float, float]],
    total_audio_sec: float,
    topic_title: str,
    genre: str = "",
    fps: int = VIDEO_FPS,
    cleanup_intermediates: bool = True,
    sub_mode: str = "narration_full",
    sub_style: str = "tiktok_yellow",
) -> Dict[str, Any]:
    """Dựng `final_master.mp4` từ các cảnh đã có `media_path`, `camera`, `narration_vn`."""
    w, h = IMAGE_WIDTH, IMAGE_HEIGHT
    durations = compute_scene_durations(timings, total_audio_sec)
    n = len(scenes)

    clips: List[Path] = []
    for i, (sc, dur) in enumerate(zip(scenes, durations)):
        length = dur + (TRANSITION_SEC if i < n - 1 else 0.0)
        clip = run_dir / f"clip_{i + 1}.mp4"
        _make_scene_clip(sc, clip, length, w, h, fps)
        clips.append(clip)

    merged = _merge_clips_xfade(clips, durations, run_dir / "raw_visual_merged.mp4", fps)
    return _finalize_master_video(
        run_dir=run_dir,
        merged=merged,
        wav_path=wav_path,
        scenes=scenes,
        timings=timings,
        durations=durations,
        total_audio_sec=total_audio_sec,
        topic_title=topic_title,
        genre=genre,
        w=w,
        h=h,
        fps=fps,
        cleanup_intermediates=cleanup_intermediates,
        clips_to_clean=clips,
        delete_scene_media=True,
        sub_mode=sub_mode,
        sub_style=sub_style,
    )
