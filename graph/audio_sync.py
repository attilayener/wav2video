"""
Module Xử lý Giọng đọc Neural VITS Tiếng Việt (`facebook/mms-tts-vie` Local PyTorch + Studio Broadcast DSP + Ambient BGM):
1. Sử dụng trực tiếp mô hình **Meta VITS Neural Vietnamese TTS (`facebook/mms-tts-vie`)** chạy 100% miễn phí trên PyTorch Local
   (giọng Nam trầm ấm tự nhiên, KHÔNG dùng giọng chị Google `gTTS`, không phụ thuộc API trả phí).
2. Xử lý ngắt nghỉ hơi thở tự nhiên theo từng mệnh đề (Clause-level Prosody Pacing) + **Studio Broadcast Mastering**
   (Warm Chest EQ + Soft Knee Compression + Subtle Studio Reverb) + **Nhạc nền Điện ảnh Ambient tự động hạ âm lượng khi có tiếng nói (Auto-Ducking BGM)**.
3. Trích xuất Acoustic Features (`rms_envelope_per_frame`, `spectral_centroid_hz_per_frame`, `onset_peaks_sec`, `timeline_phases`) ở 30fps.
"""

import json
import os
import re
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal

from config.settings import OUTPUT_AUDIO_DIR, AUDIO_SAMPLE_RATE, VIDEO_FPS

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_VITS_MODEL = None
_VITS_TOKENIZER = None


def _get_local_vits_vietnamese_model():
    """Khởi tạo và cache mô hình Neural VITS Tiếng Việt `facebook/mms-tts-vie` trên RAM."""
    global _VITS_MODEL, _VITS_TOKENIZER
    if _VITS_MODEL is not None and _VITS_TOKENIZER is not None:
        return _VITS_MODEL, _VITS_TOKENIZER

    import torch
    from transformers import VitsModel, AutoTokenizer

    _VITS_TOKENIZER = AutoTokenizer.from_pretrained("facebook/mms-tts-vie")
    _VITS_MODEL = VitsModel.from_pretrained("facebook/mms-tts-vie")
    _VITS_MODEL.eval()
    # Tinh chỉnh tốc độ đọc và độ mượt thanh quản (Speaking Rate & Noise Scale) chuẩn Kể chuyện Điện ảnh
    _VITS_MODEL.speaking_rate = 0.96
    _VITS_MODEL.noise_scale = 0.36
    _VITS_MODEL.noise_scale_duration = 0.45
    return _VITS_MODEL, _VITS_TOKENIZER


def _resolve_bgm_file(music_mood: str = "") -> Optional[Path]:
    bgm_dir = Path(__file__).resolve().parent.parent / "assets" / "bgm"
    if not bgm_dir.exists():
        return None
    # Nếu có mood khớp tên file cụ thể hoặc gợi ý theo visual_mood
    if music_mood:
        mood_low = music_mood.lower()
        slug = re.sub(r"[^a-z0-9]+", "_", mood_low).strip("_")
        for candidate in (f"{slug}.mp3", f"{slug}.wav"):
            p = bgm_dir / candidate
            if p.exists():
                return p
        if any(k in mood_low for k in ("piano", "calm", "buồn", "triết", "lắng", "nhân sinh", "tâm lý", "êm", "swiss", "sepia")):
            p = bgm_dir / "cinematic_piano_ambient.mp3"
            if p.exists():
                return p
        if any(k in mood_low for k in ("phonk", "nhanh", "dồn dập", "công nghệ", "tài chính", "chiến", "glitch", "neon", "action", "cyberpunk")):
            p = bgm_dir / "tiktok_mystery_phonk.mp3"
            if p.exists():
                return p
    # Mặc định ưu tiên bản nhạc Dark Mystery Suspense đập bass kịch tính chuẩn phong cách review TikTok cuốn hút
    suspense_bgm = bgm_dir / "cinematic_mystery_suspense.mp3"
    if suspense_bgm.exists():
        return suspense_bgm
    default_bgm = bgm_dir / "cinematic_piano_ambient.mp3"
    return default_bgm if default_bgm.exists() else None


def _loop_audio_smooth(bgm_arr: np.ndarray, num_samples: int, sample_rate: int) -> np.ndarray:
    """Lặp nhạc nền mượt mà với cross-fade 1.5s tại các điểm nối, triệt tiêu tiếng click/pop."""
    if len(bgm_arr) >= num_samples:
        return bgm_arr[:num_samples]

    crossfade_len = min(int(1.5 * sample_rate), len(bgm_arr) // 4)
    out = np.zeros(num_samples, dtype=np.float32)
    pos = 0
    first = True

    while pos < num_samples:
        chunk = bgm_arr.copy()
        if first:
            take = min(len(chunk), num_samples - pos)
            out[pos : pos + take] = chunk[:take]
            pos += take
            first = False
        else:
            # Điểm nối: cross-fade giữa đuôi đoạn trước và đầu đoạn mới
            fade_in = np.linspace(0.0, 1.0, crossfade_len, dtype=np.float32)
            fade_out = np.linspace(1.0, 0.0, crossfade_len, dtype=np.float32)
            overlap_start = max(0, pos - crossfade_len)
            actual_cf = pos - overlap_start

            if actual_cf > 0:
                out[overlap_start:pos] = (
                    out[overlap_start:pos] * fade_out[:actual_cf]
                    + chunk[:actual_cf] * fade_in[:actual_cf]
                )

            rest_chunk = chunk[actual_cf:]
            take = min(len(rest_chunk), num_samples - pos)
            out[pos : pos + take] = rest_chunk[:take]
            pos += take

    return out[:num_samples]


def _smooth_attack_release(
    env: np.ndarray,
    sample_rate: int,
    attack_ms: float = 25.0,
    release_ms: float = 350.0,
) -> np.ndarray:
    """Làm mượt bao biên độ với attack nhanh (hạ nhạc kịp thời) và release chậm (nhả nhạc êm, không bị 'bơm')."""
    if len(env) == 0:
        return env
    hop = max(1, int(0.005 * sample_rate))
    blocks = env[: (len(env) // hop) * hop].reshape(-1, hop).mean(axis=1) if len(env) >= hop else env
    dt = hop / float(sample_rate)
    a_att = 1.0 - float(np.exp(-dt / max(1e-4, attack_ms / 1000.0)))
    a_rel = 1.0 - float(np.exp(-dt / max(1e-4, release_ms / 1000.0)))
    out_b = np.empty_like(blocks)
    cur = float(blocks[0])
    for i in range(len(blocks)):
        x = float(blocks[i])
        alpha = a_att if x > cur else a_rel
        cur = cur + alpha * (x - cur)
        out_b[i] = cur
    if len(blocks) == len(env):
        return out_b
    x_old = np.linspace(0.0, 1.0, len(out_b))
    x_new = np.linspace(0.0, 1.0, len(env))
    return np.interp(x_new, x_old, out_b).astype(np.float32)


def _generate_cinematic_ambient_bgm(
    num_samples: int,
    sample_rate: int,
    voice_env: np.ndarray,
    music_mood: str = "",
) -> np.ndarray:
    """
    Sử dụng file nhạc nền trong `assets/bgm/` (theo `music_mood` nếu có, mặc định `cinematic_piano_ambient.mp3`)
    và áp dụng Auto-Ducking tự động hạ âm lượng khi có giọng đọc vang lên.
    """
    import subprocess
    import imageio_ffmpeg

    bgm_path = _resolve_bgm_file(music_mood)
    pad = None

    if bgm_path is not None and bgm_path.exists():
        try:
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_bin, "-i", str(bgm_path),
                "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-"
            ]
            res = subprocess.run(cmd, capture_output=True, check=True)
            bgm_arr = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            if len(bgm_arr) > 1000:
                pad = _loop_audio_smooth(bgm_arr, num_samples, sample_rate)
        except Exception as e:
            print(f" [BGM Info] Không đọc được file nhạc ({e}) -> Dùng bộ hòa âm dự phòng.")

    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)

    if pad is None:
        # Bộ hòa âm ấm áp dự phòng
        chords = [
            (110.0, 164.81, 220.0, 261.63, 329.63),
            (87.31, 130.81, 174.61, 220.0, 261.63),
            (130.81, 196.00, 246.94, 293.66, 392.00),
            (98.00, 146.83, 196.00, 246.94, 329.63),
        ]
        pad = np.zeros(num_samples, dtype=np.float32)
        chord_dur = 6.0
        for idx, freqs in enumerate(chords):
            phase = (t % (chord_dur * len(chords))) / chord_dur
            weight = np.clip(1.0 - np.abs(phase - (idx + 0.5)), 0.0, 1.0)
            weight = 0.5 - 0.5 * np.cos(np.pi * weight)
            layer = np.zeros(num_samples, dtype=np.float32)
            for h_idx, f in enumerate(freqs):
                detune = 1.0 + 0.0015 * np.sin(2 * np.pi * (0.18 + 0.05 * h_idx) * t)
                amp = 0.35 / (1.0 + 0.45 * h_idx)
                layer += amp * np.sin(2 * np.pi * f * detune * t)
            pad += weight * layer

        sos_lp = signal.butter(3, 950.0 / (sample_rate * 0.5), btype="low", output="sos")
        pad = signal.sosfilt(sos_lp, pad).astype(np.float32)
        pad = pad / (np.max(np.abs(pad)) + 1e-6)

    # Auto-Ducking có attack nhanh (25ms) / release chậm (350ms) tránh tiếng nhạc bị 'bơm'
    smooth_env = _smooth_attack_release(voice_env, sample_rate, attack_ms=25.0, release_ms=350.0)
    ducking_gain = 0.95 - 0.27 * np.clip(smooth_env * 1.8, 0.0, 1.0)
    fade_in = np.minimum(1.0, t / 1.0)
    fade_out = np.minimum(1.0, (t[-1] - t) / 1.5) if len(t) > 1 else 1.0
    return (pad * ducking_gain * fade_in * fade_out).astype(np.float32)


def _apply_studio_broadcast_dsp(voice_wav: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Chuỗi xử lý giọng đọc sạch, giữ nguyên chất giọng tự nhiên của Neural TTS:
    1. High-pass 65Hz khử ù xì và tần số cực thấp.
    2. KHÔNG cộng dải tần thủ công để tránh hiện tượng lệch pha (Comb Filtering / rỗng tiếng).
    3. Chuẩn hóa đỉnh âm an toàn.
    """
    nyq = sample_rate * 0.5
    # High-pass nhẹ 65Hz loại bỏ rumble tần số siêu thấp
    sos_hp = signal.butter(2, 65.0 / nyq, btype="high", output="sos")
    y = signal.sosfilt(sos_hp, voice_wav).astype(np.float32)

    # Chuẩn hóa âm lượng sạch không clipping
    max_val = np.max(np.abs(y)) + 1e-6
    if max_val > 0.01:
        y = (y / max_val) * 0.96
    return y.astype(np.float32)


_DIGITS_VI = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _vn_below_1000(n: int, full: bool) -> str:
    h, rest = divmod(n, 100)
    t, u = divmod(rest, 10)
    words: List[str] = []
    if h or full:
        words += [_DIGITS_VI[h], "trăm"]
    if t > 1:
        words += [_DIGITS_VI[t], "mươi"]
        if u == 1:
            words.append("mốt")
        elif u == 5:
            words.append("lăm")
        elif u:
            words.append(_DIGITS_VI[u])
    elif t == 1:
        words.append("mười")
        if u == 5:
            words.append("lăm")
        elif u:
            words.append(_DIGITS_VI[u])
    else:
        if u:
            if h or full:
                words.append("linh")
            words.append(_DIGITS_VI[u])
    return " ".join(words)


def vn_number_to_words(n: int) -> str:
    """Đọc số nguyên không âm bằng chữ tiếng Việt (VITS không đọc được chữ số)."""
    if n == 0:
        return "không"
    units = ["", "nghìn", "triệu", "tỷ"]
    groups: List[int] = []
    while n > 0:
        n, g = divmod(n, 1000)
        groups.append(g)
    parts: List[str] = []
    for idx in range(len(groups) - 1, -1, -1):
        g = groups[idx]
        if g == 0:
            continue
        full = idx != len(groups) - 1
        parts.append(f"{_vn_below_1000(g, full)} {units[idx] if idx < len(units) else ''}".strip())
    return " ".join(parts)


_VI_PRONUNCIATION_MAP = {
    "NASA": "na xa",
    "UNESCO": "iu nét cô",
    "GPS": "gi pi ét",
    "DNA": "đi en ây",
    "CEO": "xi i ô",
    "GDP": "gi đi pi",
    "USB": "iu ét bi",
    "COVID": "cô vít",
    "VTV": "vê tê vê",
    "AI": "ây ai",
    "π": "pi",
}

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _roman_to_int(s: str) -> Optional[int]:
    if not s or not re.fullmatch(r"[IVXLCDM]+", s):
        return None
    total = 0
    prev = 0
    for ch in reversed(s):
        val = _ROMAN_VALUES[ch]
        total = total - val if val < prev else total + val
        prev = val
    return total if 1 <= total <= 3999 else None


def normalize_vi_text_for_tts(text: str) -> str:
    """Chuẩn hoá văn bản tiếng Việt cho TTS: từ điển phát âm, số thập phân, %, đơn vị, La Mã, ngày tháng, khoảng năm."""
    t = text

    # 1. Ký hiệu & từ điển phát âm tên riêng / viết tắt
    t = t.replace("π", " pi ")
    for abbr, spoken in _VI_PRONUNCIATION_MAP.items():
        if abbr == "π":
            continue
        t = re.sub(r"\b" + re.escape(abbr) + r"\b", spoken, t)

    # 2. Đơn vị đo lường phổ biến
    unit_rules = [
        (r"(\d+(?:[.,]\d+)?)\s*km/h\b", r"\1 ki lô mét trên giờ"),
        (r"(\d+(?:[.,]\d+)?)\s*m/s\b", r"\1 mét trên giây"),
        (r"(\d+(?:[.,]\d+)?)\s*°\s*C\b", r"\1 độ xê"),
        (r"(\d+(?:[.,]\d+)?)\s*°\s*F\b", r"\1 độ ép"),
        (r"(\d+(?:[.,]\d+)?)\s*km²\b", r"\1 ki lô mét vuông"),
        (r"(\d+(?:[.,]\d+)?)\s*m²\b", r"\1 mét vuông"),
        (r"(\d+(?:[.,]\d+)?)\s*kg\b", r"\1 ki lô gam"),
        (r"(\d+(?:[.,]\d+)?)\s*km\b", r"\1 ki lô mét"),
        (r"(\d+(?:[.,]\d+)?)\s*cm\b", r"\1 xen ti mét"),
        (r"(\d+(?:[.,]\d+)?)\s*mm\b", r"\1 mi li mét"),
        (r"(\d+(?:[.,]\d+)?)\s*%", r"\1 phần trăm"),
    ]
    for pat, repl in unit_rules:
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)

    # 3. Khoảng năm (ví dụ 1945–1975 hoặc 1945-1975) và ngày tháng (dd/mm/yyyy hoặc dd/mm)
    t = re.sub(r"\b(\d{3,4})\s*[-–—]\s*(\d{3,4})\b", r"\1 đến \2", t)
    t = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", r"ngày \1 tháng \2 năm \3", t)
    t = re.sub(r"\b(\d{1,2})/(\d{1,2})\b", r"ngày \1 tháng \2", t)

    # 4. Số La Mã đứng sau ngữ cảnh (thế kỷ, quý, chương, phần, tập, vua...) hoặc >= 2 ký tự viết hoa
    def _roman_ctx(m: "re.Match[str]") -> str:
        prefix, rom = m.group(1), m.group(2)
        val = _roman_to_int(rom)
        return f"{prefix} {val}" if val is not None else m.group(0)

    t = re.sub(
        r"\b(thế kỷ|quý|chương|phần|tập|đời|lần|hạng|khu)\s+([IVXLCDM]{1,6})\b",
        _roman_ctx,
        t,
        flags=re.IGNORECASE,
    )
    t = re.sub(r"\b([IVXLCDM]{2,6})\b", lambda m: str(_roman_to_int(m.group(1)) or m.group(1)), t)

    # 5. Số thập phân (3.14 hoặc 3,14) -> "3 phẩy 14" (giữ phân cách hàng nghìn 1.000.000)
    t = re.sub(r"(?<=\d),(?=\d)", " phẩy ", t)
    t = re.sub(r"\b(\d+)\.(\d{1,2}|\d{4,})\b", r"\1 phẩy \2", t)

    def _num(m: "re.Match[str]") -> str:
        raw = m.group(0).replace(".", "").replace(" ", "")
        try:
            return vn_number_to_words(int(raw))
        except ValueError:
            return m.group(0)

    t = re.sub(r"\d{1,3}(?:\.\d{3})+|\d+", _num, t)
    t = t.replace("&", " và ").replace("/", " trên ")
    t = re.sub(r"[\"“”()\[\]*#_~^<>|\\]", "", t)
    t = re.sub(r"[-–—]+", ", ", t)
    return re.sub(r"\s+", " ", t).strip()


def _vits_clause_audio(text: str, model, tokenizer, vits_sr: int, torch_mod) -> np.ndarray:
    """Sinh giọng cho 1 đoạn văn (nhiều mệnh đề), có ngắt nghỉ theo dấu câu. Không kèm đệm đầu/cuối."""
    parts = [p.strip() for p in re.split(r"([,.;:?!]+)", text) if p.strip()]
    chunks: List[np.ndarray] = []
    with torch_mod.no_grad():
        for part in parts:
            if re.match(r"^[,.;:?!]+$", part):
                pause_sec = 0.46 if any(ch in part for ch in ".?!") else 0.20
                chunks.append(np.zeros(int(pause_sec * vits_sr), dtype=np.float32))
                continue
            clause_clean = part.lower().strip()
            if not clause_clean:
                continue
            inputs = tokenizer(clause_clean, return_tensors="pt")
            if inputs["input_ids"].shape[1] == 0:
                continue
            out_wav = model(**inputs).waveform[0].cpu().numpy().astype(np.float32)

            non_silent = np.where(np.abs(out_wav) > 0.008)[0]
            if len(non_silent) > 10:
                s_idx = max(0, int(non_silent[0]) - int(0.015 * vits_sr))
                e_idx = min(len(out_wav), int(non_silent[-1]) + int(0.025 * vits_sr))
                out_wav = out_wav[s_idx:e_idx]

            fade_len = min(int(0.008 * vits_sr), len(out_wav) // 4)
            if fade_len > 2:
                out_wav[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                out_wav[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
            chunks.append(out_wav)
    return np.concatenate(chunks) if chunks else np.zeros(int(0.3 * vits_sr), dtype=np.float32)


def _synth_sfx(cue: str, sr: int) -> np.ndarray:
    """Sinh hiệu ứng âm thanh chuyển nhịp (`low_thud`, `subtle_whoosh`, `camera_click`, `wind_swell`, `deep_sub_drop`, `heartbeat_pulse`, `clock_tick_stop`)."""
    cue = (cue or "none").strip().lower()
    if cue == "low_thud":
        n = int(0.45 * sr)
        t = np.linspace(0.0, 0.45, n, endpoint=False, dtype=np.float32)
        freq = 68.0 - 32.0 * (t / 0.45)
        env = np.exp(-t * 8.5).astype(np.float32)
        return (np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * env * 0.42).astype(np.float32)
    if cue == "deep_sub_drop":
        n = int(0.65 * sr)
        t = np.linspace(0.0, 0.65, n, endpoint=False, dtype=np.float32)
        freq = 92.0 * np.exp(-t * 2.4) + 28.0
        env = np.exp(-t * 4.8).astype(np.float32)
        return (np.sin(2.0 * np.pi * np.cumsum(freq) / sr) * env * 0.46).astype(np.float32)
    if cue == "heartbeat_pulse":
        n = int(0.55 * sr)
        t = np.linspace(0.0, 0.55, n, endpoint=False, dtype=np.float32)
        lub = np.exp(-((t - 0.06) / 0.032) ** 2) * np.sin(2.0 * np.pi * 55.0 * t)
        dub = np.exp(-((t - 0.24) / 0.028) ** 2) * np.sin(2.0 * np.pi * 48.0 * t) * 0.78
        return ((lub + dub) * 0.44).astype(np.float32)
    if cue == "clock_tick_stop":
        n = int(0.32 * sr)
        t = np.linspace(0.0, 0.32, n, endpoint=False, dtype=np.float32)
        tick1 = np.exp(-t * 55.0) * np.sin(2.0 * np.pi * 1650.0 * t)
        t2 = np.maximum(0.0, t - 0.14)
        tick2 = np.where(t >= 0.14, np.exp(-t2 * 60.0) * np.sin(2.0 * np.pi * 1250.0 * t2) * 0.75, 0.0)
        return ((tick1 + tick2) * 0.26).astype(np.float32)
    if cue == "subtle_whoosh":
        n = int(0.36 * sr)
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        b, a = signal.butter(2, [300.0 / (sr / 2), min(0.95, 2200.0 / (sr / 2))], btype="band")
        filtered = signal.lfilter(b, a, noise).astype(np.float32)
        env = np.hanning(n).astype(np.float32)
        return (filtered * env * 0.18).astype(np.float32)
    if cue == "camera_click":
        n = int(0.09 * sr)
        t = np.linspace(0.0, 0.09, n, endpoint=False, dtype=np.float32)
        rng = np.random.default_rng(13)
        click = rng.normal(0.0, 1.0, n).astype(np.float32) * np.exp(-t * 65.0)
        return (click * 0.25).astype(np.float32)
    if cue == "wind_swell":
        n = int(0.68 * sr)
        rng = np.random.default_rng(21)
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        b, a = signal.butter(2, min(0.95, 750.0 / (sr / 2)), btype="low")
        filtered = signal.lfilter(b, a, noise).astype(np.float32)
        env = np.hanning(n).astype(np.float32)
        return (filtered * env * 0.22).astype(np.float32)
    return np.zeros(0, dtype=np.float32)


def _normalize_loudness_lufs(wav_path: Path, sample_rate: int, target_lufs: float = -14.0) -> bool:
    """Chuẩn hóa âm lượng đầu ra về chuẩn TikTok/Shorts (`-14 LUFS`, `-1.5 dBTP`) bằng FFmpeg `loudnorm:linear=true` tránh pumping/méo tiếng."""
    import subprocess
    import imageio_ffmpeg

    tmp_path = wav_path.with_suffix(".lufs_tmp.wav")
    try:
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ff,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-af",
            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:linear=true",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(tmp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if res.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 1000:
            tmp_path.replace(wav_path)
            return True
    except Exception:
        pass
    finally:
        tmp_path.unlink(missing_ok=True)
    return False


def _master_and_mix(
    raw_voice: np.ndarray,
    vits_sr: int,
    sample_rate: int,
    wav_path: Path,
    sfx_events: Optional[List[Tuple[float, str]]] = None,
    music_mood: str = "",
    engine_name: str = "Edge-TTS Studio",
    skip_dsp: bool = False,
) -> Path:
    # Luôn giữ sample rate nguyên bản của bộ sinh giọng (Edge-TTS 24kHz / VITS 24kHz)
    # Tuyệt đối KHÔNG dùng scipy.signal.resample (Fourier FFT) trên toàn bộ mảng audio dài hàng triệu samples vì sẽ làm méo tiếng / rè kim loại!
    eff_sr = vits_sr

    mastered_voice = raw_voice if skip_dsp else _apply_studio_broadcast_dsp(raw_voice, eff_sr)
    win_len = max(1, int(0.08 * eff_sr))
    voice_env = np.convolve(np.abs(mastered_voice), np.ones(win_len) / win_len, mode="same")
    bgm = _generate_cinematic_ambient_bgm(len(mastered_voice), eff_sr, voice_env, music_mood=music_mood)
    bgm_weight = 1.10
    final_mix = mastered_voice * 1.0 + bgm * bgm_weight
    if sfx_events:
        for t_sec, cue in sfx_events:
            sfx = _synth_sfx(cue, eff_sr)
            if len(sfx) > 0:
                idx = max(0, int(t_sec * eff_sr))
                end = min(len(final_mix), idx + len(sfx))
                if end > idx:
                    final_mix[idx:end] += sfx[: end - idx]
    final_mix = final_mix / (np.max(np.abs(final_mix)) + 1e-6) * 0.92
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(wav_path), eff_sr, (final_mix * 32767.0).astype(np.int16))
    if not skip_dsp:
        lufs_ok = _normalize_loudness_lufs(wav_path, eff_sr, target_lufs=-14.0)
        lufs_tag = " + -14 LUFS" if lufs_ok else ""
    else:
        lufs_tag = ""
    dsp_tag = "Nguyên bản" if skip_dsp else "Studio Clean"
    print(f"[TTS Studio Master] Đã sinh giọng đọc (`{engine_name}` @ {eff_sr}Hz + {dsp_tag} + BGM{lufs_tag}) -> {wav_path.name}")
    return wav_path


def _resolve_wav_path(output_filename: Any) -> Path:
    target = Path(output_filename)
    wav_path = target if (target.is_absolute() or len(target.parts) > 1) else OUTPUT_AUDIO_DIR / target.name
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    return wav_path


VOICE_PROFILES = {
    # ── NHÓM 1: CÁC PHONG CÁCH TIKTOK TRENDY HIỆN ĐẠI (MỚI) ───────────────
    "review_phim": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+0Hz",
        "default_speed": 1.40,
        "scene_gap": 0.05,
        "desc": "Nữ Review Phim: Tốc độ cao 1.40x, dứt khoát, ngắt nhịp punchy cực cuốn",
    },
    "vanthanhthu": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "+0Hz",
        "default_speed": 1.34,
        "scene_gap": 0.06,
        "desc": "Nam Khoa Học Vũ Trụ / vanthanhthu09 (chuẩn video tham chiếu: Nam thanh niên miền Bắc, dứt khoát, nhanh 1.34x) ⭐",
    },
    "khoa_hoc": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "+0Hz",
        "default_speed": 1.34,
        "scene_gap": 0.06,
        "desc": "Nam Khoa Học Vũ Trụ / vanthanhthu09",
    },
    "review": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+4Hz",
        "default_speed": 1.42,
        "scene_gap": 0.05,
        "desc": "Nữ Review Phim / Drama (tốc độ cao 1.42x)",
    },
    "gen_z": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+9Hz",
        "default_speed": 1.38,
        "scene_gap": 0.07,
        "desc": "Nữ Gen Z: Tươi sáng, năng động, bắt trend TikTok, cao độ +9Hz",
    },
    "genz": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+9Hz",
        "default_speed": 1.38,
        "scene_gap": 0.07,
        "desc": "Nữ Gen Z bắt trend TikTok",
    },
    "giat_gan": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "-6Hz",
        "default_speed": 1.36,
        "scene_gap": 0.08,
        "desc": "Nam Kể Chuyện Giật Gân: Trầm bí ẩn, dồn nhịp kịch tính, tài liệu bí ẩn",
    },
    "bi_an": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "-6Hz",
        "default_speed": 1.36,
        "scene_gap": 0.08,
        "desc": "Nam Kể Chuyện Giật Gân / Bí Ẩn",
    },
    "nam_review": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "+5Hz",
        "default_speed": 1.40,
        "scene_gap": 0.06,
        "desc": "Nam Review Hiện Đại: Nhanh, hiện đại, dứt khoát (tài chính/công nghệ)",
    },
    "clone": {
        "voice": "clone",
        "pitch": "+0Hz",
        "default_speed": 0.68,
        "scene_gap": 0.12,
        "desc": "Voice Clone Offline Tiếng Việt (F5-TTS từ workspace/voice-preview.mp3)",
    },

    # ── NHÓM 2: CÁC PHONG CÁCH TRUYỀN THỐNG ──────────────────────────────
    "hoai_my": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+0Hz",
        "default_speed": 1.35,
        "scene_gap": 0.10,
        "desc": "Nữ Hoài My truyền cảm, cuốn hút chuẩn TikTok",
    },
    "nu": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+0Hz",
        "default_speed": 1.35,
        "scene_gap": 0.10,
        "desc": "Nữ Hoài My truyền cảm",
    },
    "nu_nhe_nhang": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "-5Hz",
        "default_speed": 1.25,
        "scene_gap": 0.14,
        "desc": "Nữ nhẹ nhàng, sâu lắng, chill",
    },
    "nu_tre": {
        "voice": "vi-VN-HoaiMyNeural",
        "pitch": "+8Hz",
        "default_speed": 1.35,
        "scene_gap": 0.10,
        "desc": "Nữ trẻ trung, sôi động",
    },
    "nam_tram": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "-10Hz",
        "default_speed": 1.30,
        "scene_gap": 0.12,
        "desc": "Nam trầm ấm điện ảnh (dày dặn, uy quyền, phim tài liệu/bí ẩn)",
    },
    "tram": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "-10Hz",
        "default_speed": 1.30,
        "scene_gap": 0.12,
        "desc": "Nam trầm ấm điện ảnh",
    },
    "nam_tre": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "+6Hz",
        "default_speed": 1.35,
        "scene_gap": 0.10,
        "desc": "Nam trẻ trung, dứt khoát, hiện đại",
    },
    "nam_minh": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "+0Hz",
        "default_speed": 1.30,
        "scene_gap": 0.12,
        "desc": "Nam Minh nguyên bản",
    },
    "nam": {
        "voice": "vi-VN-NamMinhNeural",
        "pitch": "-8Hz",
        "default_speed": 1.30,
        "scene_gap": 0.12,
        "desc": "Nam trầm tự nhiên",
    },
}


def list_available_voices() -> Dict[str, Dict[str, Any]]:
    """Trả về danh sách các profile giọng đọc chuẩn TikTok có sẵn."""
    return {k: dict(v) for k, v in VOICE_PROFILES.items()}


def print_voices_table() -> None:
    """In bảng tra cứu giọng đọc thân thiện ra terminal."""
    print("=" * 84)
    print("🎙️ DANH SÁCH GIỌNG ĐỌC & PHONG CÁCH TIKTOK TRENDY MỚI (EDGE-TTS / STUDIO)")
    print("=" * 84)
    print("🔥 PHONG CÁCH MỚI (REVIEW PHIM / GEN Z / GIẬT GÂN):")
    print("-" * 84)
    print(f"{'MÃ GIỌNG (--voice)':<18} | {'TỐC ĐỘ':<7} | {'PITCH':<7} | {'MÔ TẢ PHONG CÁCH'}")
    print("-" * 84)
    new_styles = ["vanthanhthu", "clone", "review_phim", "gen_z", "giat_gan", "nam_review"]
    for code in new_styles:
        info = VOICE_PROFILES[code]
        spd = f"{info['default_speed']:.2f}x"
        print(f"{code:<18} | {spd:<7} | {info['pitch']:<7} | {info['desc']}")

    print("\n🏛️ PHONG CÁCH TRUYỀN THỐNG / KỂ CHUYỆN ĐIỆN ẢNH:")
    print("-" * 84)
    for code in ["hoai_my", "nam_tram", "nu_nhe_nhang", "nam_tre"]:
        info = VOICE_PROFILES[code]
        spd = f"{info['default_speed']:.2f}x"
        is_default = " ⭐ (Mặc định)" if code == "hoai_my" else ""
        print(f"{code:<18} | {spd:<7} | {info['pitch']:<7} | {info['desc']}{is_default}")
    print("-" * 84)
    print("💡 GỢI Ý CHẠY PHONG CÁCH MỚI:")
    print("   python main.py --voice review_phim \"Chủ đề...\"  (🔥 Nữ Review Phim / Drama cực dồn dập)")
    print("   python main.py --voice gen_z       \"Chủ đề...\"  (✨ Nữ Gen Z tươi tắn bắt trend)")
    print("   python main.py --voice giat_gan    \"Chủ đề...\"  (⚡ Nam kể chuyện kịch tính, giật tít)")
    print("   python main.py --voice nam_review  \"Chủ đề...\"  (🚀 Nam review tài chính, công nghệ)")
    print("=" * 84)


def _generate_edge_tts_audio(
    text: str,
    voice: str = "vi-VN-NamMinhNeural",
    rate_percent: int = 15,
    pitch_str: str = "+0Hz",
) -> Optional[np.ndarray]:
    """
    Sinh audio tiếng Việt bằng Edge-TTS chất lượng cao.
    Phòng vệ đa tầng:
    - Làm sạch ký tự lạ và chuẩn hóa từ ngữ an toàn.
    - Retry 3 lần với backoff chống ngắt kết nối WebSocket giữa chừng trên video dài.
    - Dự phòng sang gTTS tự nhiên (dùng FFmpeg atempo giữ nguyên cao độ, KHÔNG đổi pitch asetrate).
    """
    import asyncio
    import edge_tts
    import tempfile
    import os
    import re
    import time
    import subprocess
    import imageio_ffmpeg
    from scipy.io import wavfile

    # 1. Chuẩn hóa & thay thế từ an toàn
    t = text.strip()
    t = re.sub(r'[\"“”()\[\]*#_~^<>|]', '', t)
    t = t.replace('tích cóp', 'tích góp')
    if not t:
        return None

    rate_str = f"+{rate_percent}%" if rate_percent >= 0 else f"{rate_percent}%"
    tmp_mp3 = None

    # 2. Thử Edge-TTS với retry 4 lần liên tiếp để đảm bảo 100% giữ đúng giọng duy nhất
    for attempt in range(4):
        kwargs = {"rate": rate_str}
        if pitch_str and pitch_str != "+0Hz":
            kwargs["pitch"] = pitch_str
        try:
            com = edge_tts.Communicate(t, voice, **kwargs)
            chunks = []

            async def _collect():
                async for chunk in com.stream():
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])

            asyncio.run(_collect())
            if chunks:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f_mp3:
                    for c in chunks:
                        f_mp3.write(c)
                    tmp_mp3 = f_mp3.name
                break
        except Exception:
            time.sleep(0.5 * (attempt + 1))

    # 3. Nếu mạng chập chờn, chỉ dùng gTTS nếu voice yêu cầu là giọng nữ; tuyệt đối KHÔNG đổi giới tính giọng đọc
    is_male_voice = "nam" in voice.lower() or "minh" in voice.lower()
    if not tmp_mp3 and not is_male_voice:
        try:
            from gtts import gTTS
            tts = gTTS(t, lang="vi")
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f_mp3:
                tmp_mp3 = f_mp3.name
            tts.save(tmp_mp3)

            atempo_val = max(0.8, min(1.6, 1.0 + rate_percent / 100.0))
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_wav:
                tmp_wav = f_wav.name
            ff = imageio_ffmpeg.get_ffmpeg_exe()

            # Dùng atempo chuẩn giữ nguyên cao độ giọng nói (pitch), loại bỏ hoàn toàn asetrate
            filter_chain = f"atempo={atempo_val:.2f},equalizer=f=180:t=q:w=1:g=2,equalizer=f=3200:t=q:w=1:g=1.5"
            subprocess.run(
                [ff, "-y", "-i", tmp_mp3, "-filter_complex", filter_chain, "-ar", "24000", "-ac", "1", tmp_wav],
                check=True,
                capture_output=True,
            )
            sr, data = wavfile.read(tmp_wav)
            if os.path.exists(tmp_mp3):
                os.remove(tmp_mp3)
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)
            if data.dtype == np.int16:
                return (data.astype(np.float32) / 32768.0).astype(np.float32)
            elif data.dtype == np.int32:
                return (data.astype(np.float32) / 2147483648.0).astype(np.float32)
            return data.astype(np.float32)
        except Exception as e_gtts:
            print(f"[TTS Fallback Warning] {e_gtts}")

    if not tmp_mp3:
        return None

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f_wav:
            tmp_wav = f_wav.name

        ff = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ff, "-y", "-i", tmp_mp3, "-ar", "24000", "-ac", "1", tmp_wav],
            check=True,
            capture_output=True,
        )

        sr, data = wavfile.read(tmp_wav)
        if os.path.exists(tmp_mp3):
            os.remove(tmp_mp3)
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)

        if data.dtype == np.int16:
            data = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            data = data.astype(np.float32) / 2147483648.0
        return data.astype(np.float32)
    except Exception:
        return None


def synthesize_scene_voiceover(
    scene_texts: List[str],
    output_filename: Any = "voiceover_studio.wav",
    sample_rate: int = AUDIO_SAMPLE_RATE,
    scene_gap_sec: float = 0.12,
    sfx_cues: Optional[List[str]] = None,
    music_mood: str = "",
    voice_name: str = "vanthanhthu",
    speed_rate: float = 1.35,
    **kwargs: Any,
) -> Tuple[Path, List[Tuple[float, float]]]:
    """
    Sinh giọng đọc THEO TỪNG CẢNH và trả về mốc thời gian thật (start_sec, end_sec) của lời mỗi cảnh trong file wav.
    - Tự động tối ưu tốc độ đọc tự nhiên (1.12x - 1.20x) khi số phân đoạn nhiều (video dài 3-5 phút).
    - Retry đa tầng và fallback từng câu, tuyệt đối không vứt bỏ toàn bộ audio sang VITS nếu chỉ 1 câu lỗi mạng.
    """
    import time
    if "voice" in kwargs and kwargs["voice"]:
        voice_name = str(kwargs["voice"])
    wav_path = _resolve_wav_path(output_filename)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    import torch

    v_key = voice_name.lower().strip()
    profile = VOICE_PROFILES.get(v_key, VOICE_PROFILES["vanthanhthu"])
    edge_voice = profile["voice"]
    pitch_str = profile["pitch"]

    # Đối với video dài (nhiều hơn 6 phân đoạn, tức >= 1.5 - 5 phút):
    # Nếu người dùng không chỉ định speed cụ thể (dùng mặc định 1.35x), tự động điều chỉnh về 1.15x để giọng đĩnh đạc, rõ chữ, không bị nuốt âm
    is_long_form = len(scene_texts) >= 6
    if is_long_form and abs(speed_rate - 1.35) < 0.01:
        eff_speed = 1.15
    elif abs(speed_rate - 1.35) < 0.01 and "default_speed" in profile:
        eff_speed = profile["default_speed"]
    else:
        eff_speed = speed_rate

    eff_gap = profile.get("scene_gap", scene_gap_sec)
    is_clone = v_key in ("clone", "f5tts", "offline_clone")
    if is_clone:
        eff_speed = 0.68
    use_edge = not is_clone and v_key not in ("mms", "vits", "local")
    rate_percent = int((eff_speed - 1.0) * 100) if eff_speed > 0 else 0

    lead = 0.15
    timings: List[Tuple[float, float]] = []
    sentence_timings: List[Dict[str, Any]] = []
    sfx_events: List[Tuple[float, str]] = []
    chunks: List[np.ndarray] = []
    working_sr = 24000

    def _append_proportional_sentences(sec_idx: int, txt: str, st: float, dur_s: float) -> None:
        sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+", txt) if s.strip()]
        if len(sents) <= 1:
            sentence_timings.append({
                "section_index": sec_idx,
                "start": round(st, 3),
                "end": round(st + dur_s, 3),
                "text": txt,
            })
            return
        wcs = [max(1, len(s.split())) for s in sents]
        tot = float(sum(wcs))
        cur_s = st
        for s_txt, wc in zip(sents, wcs):
            s_d = dur_s * (wc / tot)
            sentence_timings.append({
                "section_index": sec_idx,
                "start": round(cur_s, 3),
                "end": round(cur_s + s_d, 3),
                "text": s_txt,
            })
            cur_s += s_d

    clone_done = False
    if is_clone:
        try:
            from graph.voice_clone_vietnamese import clone_vietnamese_speech
            cursor = lead
            chunks.append(np.zeros(int(lead * working_sr), dtype=np.float32))
            for i, text in enumerate(scene_texts):
                norm_text = normalize_vi_text_for_tts(text)
                tmp_wav = wav_path.parent / f"_tmp_clone_sec_{i:02d}.wav"
                sent_rels: List[Dict[str, Any]] = []
                print(f"🎙️ [Voice Clone Vi] Đang sinh giọng phân đoạn {i+1}/{len(scene_texts)}: \"{norm_text[:40]}...\"")
                clone_vietnamese_speech(
                    norm_text,
                    tmp_wav,
                    speed=eff_speed,
                    sentence_timings_out=sent_rels,
                )
                sr, audio = wavfile.read(str(tmp_wav))
                if audio.ndim > 1:
                    audio = audio[:, 0]
                if audio.dtype == np.int16:
                    audio = audio.astype(np.float32) / 32768.0
                elif audio.dtype == np.int32:
                    audio = audio.astype(np.float32) / 2147483648.0
                if sr != working_sr:
                    audio = signal.resample(audio, int(len(audio) * working_sr / sr)).astype(np.float32)
                dur = len(audio) / float(working_sr)
                timings.append((round(cursor, 3), round(cursor + dur, 3)))
                if sent_rels:
                    for s_item in sent_rels:
                        sentence_timings.append({
                            "section_index": i + 1,
                            "start": round(cursor + float(s_item["start"]), 3),
                            "end": round(cursor + float(s_item["end"]), 3),
                            "text": str(s_item.get("text", "")),
                        })
                else:
                    _append_proportional_sentences(i + 1, norm_text, cursor, dur)
                if sfx_cues and i < len(sfx_cues):
                    cue = str(sfx_cues[i] or "none").strip().lower()
                    if cue != "none":
                        sfx_events.append((max(0.0, cursor - 0.08), cue))
                chunks.append(audio)
                chunks.append(np.zeros(int(eff_gap * working_sr), dtype=np.float32))
                cursor += dur + eff_gap
                if tmp_wav.exists():
                    try:
                        tmp_wav.unlink()
                    except Exception:
                        pass
            clone_done = True
        except Exception as e_clone:
            print(f"⚠️ [Voice Clone Fallback] Lỗi khi sinh giọng clone ({e_clone}) -> Chuyển sang Edge-TTS!")
            use_edge = True
            timings = []
            sentence_timings = []
            chunks = []

    if not clone_done and use_edge:
        cursor = lead
        chunks.append(np.zeros(int(lead * working_sr), dtype=np.float32))
        all_ok = True
        for i, text in enumerate(scene_texts):
            norm_text = normalize_vi_text_for_tts(text)
            audio = _generate_edge_tts_audio(
                norm_text,
                voice=edge_voice,
                rate_percent=rate_percent,
                pitch_str=pitch_str,
            )
            # Thêm khoảng nghỉ nhẹ 0.15s tránh spam kết nối WebSocket
            time.sleep(0.15)

            if audio is None or len(audio) == 0:
                # Nếu vẫn không được, tạo khoảng lặng nhẹ để không làm gãy toàn bộ video
                audio = np.zeros(int(1.2 * working_sr), dtype=np.float32)

            dur = len(audio) / float(working_sr)
            timings.append((round(cursor, 3), round(cursor + dur, 3)))
            _append_proportional_sentences(i + 1, norm_text, cursor, dur)
            if sfx_cues and i < len(sfx_cues):
                cue = str(sfx_cues[i] or "none").strip().lower()
                if cue != "none":
                    sfx_events.append((max(0.0, cursor - 0.08), cue))
            chunks.append(audio)
            chunks.append(np.zeros(int(eff_gap * working_sr), dtype=np.float32))
            cursor += dur + eff_gap

    if not clone_done and not use_edge:
        model, tokenizer = _get_local_vits_vietnamese_model()
        vits_sr = int(model.config.sampling_rate)
        working_sr = vits_sr
        chunks = [np.zeros(int(lead * vits_sr), dtype=np.float32)]
        cursor = lead
        timings = []
        sentence_timings = []
        sfx_events = []
        for i, text in enumerate(scene_texts):
            norm_vits = normalize_vi_text_for_tts(text)
            audio = _vits_clause_audio(norm_vits, model, tokenizer, vits_sr, torch)
            dur = len(audio) / float(vits_sr)
            timings.append((round(cursor, 3), round(cursor + dur, 3)))
            _append_proportional_sentences(i + 1, norm_vits, cursor, dur)
            if sfx_cues and i < len(sfx_cues):
                cue = str(sfx_cues[i] or "none").strip().lower()
                if cue != "none":
                    sfx_events.append((max(0.0, cursor - 0.08), cue))
            chunks.append(audio)
            chunks.append(np.zeros(int(scene_gap_sec * vits_sr), dtype=np.float32))
            cursor += dur + scene_gap_sec

    chunks.append(np.zeros(int(0.35 * working_sr), dtype=np.float32))
    engine_label = "F5-TTS Voice Clone" if clone_done else (f"Edge-TTS {edge_voice}" if use_edge else "facebook/mms-tts-vie")
    _master_and_mix(
        np.concatenate(chunks),
        working_sr,
        sample_rate,
        wav_path,
        sfx_events=sfx_events,
        music_mood=music_mood,
        engine_name=engine_label,
        skip_dsp=clone_done,
    )
    try:
        sent_ckpt = wav_path.parent / "audio_sentence_timings.json"
        sent_ckpt.write_text(
            json.dumps(sentence_timings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return wav_path, timings


def synthesize_voiceover_waveform(
    full_voiceover_text: str,
    output_filename: Any = "voiceover_studio.wav",
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> Path:
    """Sinh giọng đọc Neural VITS Tiếng Việt cho 1 đoạn văn liền (giữ cho tương thích ngược)."""
    wav_path = _resolve_wav_path(output_filename)
    try:
        import torch

        model, tokenizer = _get_local_vits_vietnamese_model()
        vits_sr = int(model.config.sampling_rate)
        text = normalize_vi_text_for_tts(full_voiceover_text)
        raw = np.concatenate(
            [
                np.zeros(int(0.20 * vits_sr), dtype=np.float32),
                _vits_clause_audio(text, model, tokenizer, vits_sr, torch),
                np.zeros(int(0.45 * vits_sr), dtype=np.float32),
            ]
        )
        return _master_and_mix(raw, vits_sr, sample_rate, wav_path)
    except Exception as e:
        print(f" [TTS Warning] Lỗi VITS Neural ({e}) -> Chuyển sang bộ tổng hợp dự phòng.")

    dur = 10.0
    t = np.linspace(0, dur, int(dur * sample_rate), endpoint=False, dtype=np.float32)
    wave = 0.5 * np.sin(2 * np.pi * 130.0 * t)
    wavfile.write(str(wav_path), sample_rate, (wave * 32767).astype(np.int16))
    return wav_path


def extract_waveform_sync_features(
    wav_path: Path,
    scene_narration: str,
    outro_reflection: str,
    closing_prayer: str,
    fps: int = VIDEO_FPS,
) -> Dict[str, Any]:
    """
    Đọc file dạng sóng `.wav` và dùng `scipy.signal` trích xuất bộ Feature đồng bộ chính xác với từng khung hình Video.
    """
    sr, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        data = data[:, 0]
    waveform = data.astype(np.float32) / 32768.0
    total_samples = len(waveform)
    duration_sec = round(total_samples / float(sr), 2)
    total_frames = max(1, int(np.ceil(duration_sec * fps)))
    samples_per_frame = max(1, int(sr / fps))

    rms_per_frame: List[float] = []
    centroid_per_frame: List[float] = []
    window = np.hanning(samples_per_frame)
    freqs = np.fft.rfftfreq(samples_per_frame, d=1.0 / sr)

    for f_idx in range(total_frames):
        start = f_idx * samples_per_frame
        end = min(total_samples, start + samples_per_frame)
        frame_slice = waveform[start:end]
        if len(frame_slice) < samples_per_frame:
            frame_slice = np.pad(frame_slice, (0, samples_per_frame - len(frame_slice)))

        rms = float(np.sqrt(np.mean(frame_slice ** 2)))
        rms_per_frame.append(rms)

        mag = np.abs(np.fft.rfft(frame_slice * window))
        mag_sum = float(np.sum(mag))
        centroid = float(np.sum(freqs * mag) / mag_sum) if mag_sum > 1e-6 else 0.0
        centroid_per_frame.append(round(centroid, 1))

    max_rms = max(rms_per_frame) if rms_per_frame and max(rms_per_frame) > 0 else 1.0
    norm_rms = [round(r / max_rms, 3) for r in rms_per_frame]

    peaks, _ = signal.find_peaks(norm_rms, height=0.22, distance=max(1, int(fps * 0.14)))
    onset_timestamps_sec = [round(int(p) / float(fps), 2) for p in peaks]

    len_s1 = max(1, len(scene_narration.split()))
    len_s2 = max(1, len(outro_reflection.split()))
    len_s3 = max(1, len(closing_prayer.split()))
    total_w = float(len_s1 + len_s2 + len_s3)

    t1_end = round(duration_sec * (len_s1 / total_w), 2)
    t2_end = round(duration_sec * ((len_s1 + len_s2) / total_w), 2)

    timeline_phases = {
        "phase_1_main_scene_narration": {
            "start_sec": 0.0,
            "end_sec": t1_end,
            "start_frame": 0,
            "end_frame": int(t1_end * fps),
            "text": scene_narration,
        },
        "phase_2_outro_moral_lesson": {
            "start_sec": t1_end,
            "end_sec": t2_end,
            "start_frame": int(t1_end * fps),
            "end_frame": int(t2_end * fps),
            "text": outro_reflection,
        },
        "phase_3_closing_prayer": {
            "start_sec": t2_end,
            "end_sec": duration_sec,
            "start_frame": int(t2_end * fps),
            "end_frame": total_frames,
            "text": closing_prayer,
        },
    }

    sample_indices = np.linspace(0, total_frames - 1, min(10, total_frames), dtype=int)
    frame_sync_preview = [
        {
            "frame_idx": int(i),
            "time_sec": round(int(i) / float(fps), 2),
            "rms_energy": norm_rms[int(i)],
            "spectral_centroid_hz": centroid_per_frame[int(i)],
            "mouth_open_ratio": round(min(1.0, norm_rms[int(i)] * 1.15), 2),
        }
        for i in sample_indices
    ]

    return {
        "sample_rate_hz": sr,
        "video_fps": fps,
        "duration_sec": duration_sec,
        "total_video_frames": total_frames,
        "rms_envelope_per_frame": norm_rms,
        "syllable_onset_count": len(onset_timestamps_sec),
        "onset_peaks_sec": onset_timestamps_sec[:15],
        "timeline_phases": timeline_phases,
        "frame_sync_preview": frame_sync_preview,
    }
