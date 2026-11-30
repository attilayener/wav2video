# Kiến Trúc Tổng Thể & Chi Tiết Thuật Toán — `wav2video`

> **Mục đích tài liệu:** Tổng hợp toàn bộ kiến trúc phần mềm, các thuật toán đang vận hành trong mã nguồn thực tế, đánh giá các điểm nghẽn hiện tại và đề xuất lộ trình phát triển **tự sinh video (Local/API Video Generation) không cần Google Flow thủ công và không cần tải video từ website ngoài (YouTube/Pexels/Pixabay)**.

---

## 1. Tổng Quan Kiến Trúc Hệ Thống

`wav2video` hiện vận hành theo **kiến trúc 2 đường ống (Dual-Pipeline Architecture)** dùng chung tầng Audio Mastering, Rendering và Assets:

```mermaid
flowchart TD
    UI["Desktop GUI / CLI\n(app.py · main.py · run.sh / run.bat)"] --> Router{"Chế độ chạy"}

    Router -->|"--broll (Mặc định App)"| P1["Pipeline 1: Pure-Python Long-Form B-Roll\n(graph/broll_director.py)"]
    Router -->|"Topic ngắn / --book / --daily"| P2["Pipeline 2: LangGraph StateGraph\n(graph/workflow.py + graph/nodes/*)"]

    subgraph P1_Detail["Pipeline 1: Phim Tài Liệu Dài 1–10 Phút (Zero Graph Lib)"]
        P1 --> S1["1. Định tuyến Đạo diễn & Biên kịch\nclassify_topic_and_expert + select_visual_ui_model"]
        S1 --> S2["2. Tổng hợp Giọng nói & Hòa âm\nsynthesize_broll_narration()"]
        S2 --> S3["3. Săn & Kiểm duyệt Tư liệu\nfetch_broll_footage() + _is_title_topic_relevant()"]
        S3 --> S4["4. Cắt ghép & Kiểm duyệt Frame\nassemble_broll_video() + _is_cut_usable()"]
        S4 --> S5["5. Xuất Master 1080p\nrender_final_master_video()"]
    end

    subgraph P2_Detail["Pipeline 2: Video Ngắn / Book RAG (LangGraph)"]
        P2 --> N1["Node 1: filter_context_node\nBook RAG Hybrid (BM25 + E5)"]
        N1 --> N15["Node 1.5: intent_router_node\n(NO_HUMAN_BROLL / HUMAN_NO_LIPSYNC)"]
        N15 --> N2["Node 2: prompt_architect_node\n13 Narrative Models + 14 Experts"]
        N2 --> N3["Node 3: prompt_scorer_node\nDeterministic + Local Groundedness + LLM Critic"]
        N3 -->|"S_rag thấp (< 3 lần)"| N1
        N3 -->|"Đạt ngưỡng"| N4["Node 4: media_generator_node\nVisualFeatureScorer (CLIP) + ContinuityHarmonizer"]
        N4 --> N5["Node 5: visual_judge_node\nKiểm định lệch A/V & xuất báo cáo"]
    end

    subgraph Shared["Tầng Lõi Dùng Chung"]
        TTS["Audio Engine (graph/audio_sync.py)\n• F5-TTS Clone (graph/voice_clone_vietnamese.py)\n• Edge-TTS / gTTS / Local VITS\n• Auto-Ducking BGM + -14 LUFS"]
        VID["Video Engine (graph/video_renderer.py)\n• FFmpeg 9:16 / 16:9, Zoom/Pan, Xfade, .ASS"]
    end

    S2 --> TTS
    N4 --> TTS
    S5 --> VID
    N4 --> VID
```

### Bảng ánh xạ Module chính
| Tầng | File mã nguồn | Vai trò cốt lõi |
|---|---|---|
| **Giao diện & CLI** | `app.py`, `main.py` | Tkinter Desktop App (lưu `.env`, `app_config.json`, progress bar `%`), điều phối tham số CLI |
| **Định tuyến Đạo diễn** | `prompts/narrative_models.py`, `prompts/architect_prompt.py`, `prompts/deterministic_validator.py` | 13 mô hình tự sự, 14 lăng kính chuyên gia, 7 trường phái thị giác (`VISUAL_UI_MODELS`), 10 quy tắc chống kết cụt |
| **Luồng B-Roll dài** | `graph/broll_director.py` | Tuyến tính thuần Python (1–10 phút), lọc tiêu đề YouTube, cắt nhịp 3–5s, lọc khung hình sạch |
| **Luồng Book RAG** | `graph/book_rag.py`, `graph/workflow.py`, `graph/nodes/*` | Nạp `.epub/.pdf/.docx/.txt` vào SQLite FTS5 + vector embeddings, hàng đợi đăng hằng ngày |
| **Âm thanh & Voice** | `graph/audio_sync.py`, `graph/voice_clone_vietnamese.py` | F5-TTS Offline Voice Clone, Edge-TTS, gTTS, VITS, chuẩn hóa số tiếng Việt, Auto-Ducking, `-14 LUFS` |
| **Thị giác & Render** | `graph/visual_scorer.py`, `graph/video_renderer.py`, `graph/asset_fetcher.py` | CLIP 0-token, Reinhard color harmonization, FFmpeg `zoompan`/`xfade`/`lutrgb`/`.ass` |

---

## 2. Chi Tiết Các Thuật Toán Sử Dụng Trong Hệ Thống

### 2.1. Thuật toán Định tuyến Đạo diễn & Chống Kết "Cụt"
* **Phân loại chủ đề (`classify_topic_and_expert` — `prompts/narrative_models.py`):**
  - Kết hợp heuristic từ khóa + cấu trúc yêu cầu để chọn **1 trong 13 Mô hình Tự sự** (`abt`, `in_medias_res`, `freytag_3_act`, `pixar_story_spine`, `scqa`, `visual_math_essay`, `hook_retain_payoff`, `myth_vs_reality`, `open_loops`, `rule_of_three`, `pas`, `bab`, `aida`) và **1 trong 14 Chuyên gia Lĩnh vực** (`historian`, `mathematician`, `philosopher`...).
* **Định tuyến Trường phái Thị giác (`select_visual_ui_model` — `prompts/architect_prompt.py`):**
  - Ánh xạ `(topic, narrative_model, expert_id)` sang **1 trong 7 phong cách thị giác**: `manim_dark_mode`, `frameless_glassmorphism`, `editorial_mixed_media`, `neo_brutalism_wireframe`, `swiss_minimal_typography`, `cyberpunk_terminal_hud`, `vintage_archival_sepia`.
  - Kết hợp với `ANTI_ABRUPT_ENDING_RULES` (Peak–End Rule, Zeigarnik Closed Loop, Bookend Callback, Catharsis & Denouement) ép phân đoạn cuối phải đóng vòng lặp câu hỏi đã mở ở Hook.

### 2.2. Thuật toán Book RAG Hybrid Search & Groundedness 0-Token (`graph/book_rag.py`)
1. **Phân đoạn thông minh (`chunk_book_paragraphs`):**
   - Tách sách theo ranh giới chương/mục (`_SECTION_RE`), gom thành từng chunk ~800–1200 từ với cơ chế gối đầu (overlap 1–2 đoạn cuối) để không đứt mạch ngữ nghĩa.
2. **Truy xuất Lai (`retrieve_chunks`):**
   - **Lexical Score (`lex_s`)**: SQLite FTS5 `bm25(chunks_fts)` kết hợp khớp token đã chuẩn hóa tiếng Việt (`_lexical_scores`).
   - **Dense Vector Cosine (`d_raw`)**: Nhúng câu truy vấn & chunk bằng `intfloat/multilingual-e5-small` (chuẩn hóa L2, lưu `float32` BLOB trong SQLite), chuẩn hóa Min-Max thành `d_norm`.
   - **Công thức tổng hợp xếp hạng:**
     $$\text{hybrid} = 0.62 \times d_{\text{norm}} + 0.38 \times \text{lex}_s$$
     $$S_{\text{rag}} = \text{clip}(0.72 \times d_{\text{raw}} + 0.28 \times \text{lex}_s,\ 0,\ 1)$$
3. **Chấm Groundedness cục bộ 0-Token (`compute_groundedness_local`):**
   - Chia `source_text` thành các cửa sổ trượt 65 từ (bước nhảy 40 từ), tính ma trận tương đồng cosine giữa từng `narration_vn` và các cửa sổ văn bản gốc:
     $$\text{sem}_{\text{norm}} = \text{clip}\left(\frac{\max(\text{sim}) - 0.71}{0.17},\ 0,\ 1\right)$$
     $$\text{score}_{\text{scene}} = 0.72 \times \text{sem}_{\text{norm}} + 0.28 \times \text{token\_overlap}$$
   - Cảnh có $\text{score}_{\text{scene}} < 0.50$ bị đánh dấu yếu; nếu tổng điểm thấp, kích hoạt vòng lặp `QueryRewriter` (`retry_rag < 3`).

### 2.3. Thuật toán Tổng hợp Giọng nói & Hòa âm Studio (`graph/voice_clone_vietnamese.py`, `graph/audio_sync.py`)
1. **Chuẩn hóa văn bản TTS (`normalize_vi_text_for_tts`, `vn_number_to_words`):**
   - Chuyển toàn bộ chữ số sang cách đọc tiếng Việt tự nhiên (ví dụ `1974` $\rightarrow$ *"một nghìn chín trăm bảy mươi tư"*) trước khi đưa vào bộ đọc.
2. **Offline Voice Clone F5-TTS (`clone_vietnamese_speech`):**
   - Dùng kiến trúc `DiT` (`dim=1024, depth=22, heads=16, text_dim=512, conv_layers=4`) + vocoder `Vocos` 24kHz.
   - **Thuật toán tách câu đơn (`re.split(r"(?<=[.?!])\s+", clean_text)`):** Thay vì đưa đoạn dài vào `infer_batch_process` (gây nén tốc độ và vọt cao độ $F_0$ lên ~285 Hz), hệ thống tách từng câu đơn gọi `infer_process` ở `speed=0.68`, `nfe_step=16`, rồi nối bằng khoảng lặng `0.25s` $\rightarrow$ giữ $F_0$ ổn định ~264–266 Hz (~175 từ/phút).
3. **Fallback đa tầng:**
   - Edge-TTS (retry 4 lần + backoff) $\rightarrow$ gTTS + FFmpeg `atempo` (chỉ áp dụng cho giọng nữ để giữ giới tính) $\rightarrow$ Local VITS (`facebook/mms-tts-vie`).
4. **Thuật toán Hòa âm BGM & Auto-Ducking (`_loop_audio_smooth`, `_generate_cinematic_ambient_bgm`, `_master_and_mix`):**
   - **Nối vòng nhạc nền mượt:** Dùng trọng số cosine/linear cross-fade `1.5s` tại điểm lặp để triệt tiêu tiếng click/pop.
   - **Auto-Ducking theo bao biên độ giọng nói:**
     - Tính bao biên độ `voice_env` bằng bộ lọc trung bình trượt (moving average) cửa sổ `80ms`.
     - Tính hệ số giảm âm lượng:
       $$\text{ducking\_gain} = 0.65 - 0.25 \times \text{clip}(\text{voice\_env} \times 2.5,\ 0,\ 1)$$
     - Kết hợp fade-in `1.0s`, fade-out `1.5s`, trộn `mastered_voice * 1.0 + bgm * bgm_weight` (thêm SFX cues nếu có), scale đỉnh về `0.89` (với clone nguyên bản) hoặc chuẩn hóa EBU R128 **`-14 LUFS`** qua bộ lọc `loudnorm` của FFmpeg.

### 2.4. Thuật toán Lọc Tư liệu, Đánh giá Thị giác & Cắt ghép B-Roll
1. **Kiểm duyệt Tiêu đề 2 lớp (`_extract_core_topic_keywords` & `_is_title_topic_relevant` trong `graph/broll_director.py`):**
   - Lớp 1 (`_is_title_junk`): Loại bỏ từ khóa rác (`mv`, `karaoke`, `lyrics`, `gameplay`, `vlog`, `tiktok`, `mukbang`...).
   - Lớp 2: Trích tập từ khóa cốt lõi từ chủ đề gốc (loại trừ `_GENERIC_QUERY_WORDS` như `4k`, `documentary`, `abstract`, `dark`, `grid`, `coordinate`...), bắt buộc tiêu đề video YouTube phải khớp tối thiểu 1 từ khóa cốt lõi theo ranh giới từ (`\b<kw>\b`) để tránh khớp nhầm từ con (ví dụ `"pi"` không khớp `"pig"` hay `"pangolin"`).
2. **Kiểm duyệt Khung hình Sạch (`_is_cut_usable` trong `graph/broll_director.py`):**
   - Trích 1 frame grayscale tại giây `0.5s` của từng đoạn cắt bằng FFmpeg:
     - Loại nếu độ sáng trung bình `< min_brightness` (`28.0`) $\rightarrow$ chặn cảnh đen/tối.
     - Loại nếu mật độ pixel trắng (`> 235`) ở 25% vùng đáy khung hình `> max_sub_density` (`0.035`) $\rightarrow$ chặn cảnh bị dính phụ đề gốc / ticker chữ từ YouTube.
3. **Cắt ghép tuần tự (`assemble_broll_video`):**
   - Lấy mẫu so le theo bước nhảy `stride = 6.5s` xoay vòng giữa các video nguồn, thử tối đa 5 vị trí nhảy `+4.5s` nếu đoạn cắt bị loại, chuẩn hóa `scale` + `crop` (9:16 hoặc 16:9), `30 fps`, ghép bằng FFmpeg `concat` demuxer.
4. **Đánh giá Thị giác & Đồng bộ Màu (`graph/visual_scorer.py` — đang dùng ở Pipeline 2):**
   - **`VisualFeatureScorer`**: Đo độ nét qua phương sai Laplacian (`_laplacian_var`), phát hiện frame tĩnh/tối, tính histogram RGB 32-bin và dùng **CLIP ViT-B/32** (0-token trên CPU) tính độ khớp ngữ nghĩa $S_{\text{clip}}$ với `image_prompt_en` + phát hiện dính người (`_HUMAN_PROMPTS` vs `_NON_HUMAN_PROMPTS`).
   - **`ContinuityHarmonizer`**: Tính độ liên tục màu giữa 2 cảnh kề nhau:
     $$S_{\text{cont}} = 0.6 \times \text{corr}(\text{hist}_A, \text{hist}_B) + 0.4 \times \cos(\bar{\mathbf{c}}_A, \bar{\mathbf{c}}_B)$$
     Nếu $S_{\text{cont}} < 0.75$, áp dụng **Reinhard Linear Color Transfer** (`blend = 0.65`, `gain = clip(r_s / s_s, 0.60, 1.65)`) để xuất ảnh hiệu chỉnh hoặc gắn filter `lutrgb` cho FFmpeg lúc render.

---

## 3. Đánh Giá Khoảng Trống Hiện Tại

1. **Vẫn phụ thuộc nguồn ngoài để có hình ảnh động:**
   - Pipeline 1 (`broll_director.py`) hiện phụ thuộc **yt-dlp (YouTube)**; nếu chủ đề quá trừu tượng hoặc ít video sạch không bản quyền/không chữ, fallback hiện tại (`_generate_fallback_topic_broll`) chỉ tải ảnh tĩnh từ Pollinations AI rồi `zoompan` 6.5s — vẫn cần mạng tới website Pollinations và chỉ là ảnh 2D zoom nhẹ, chưa phải **video chuyển động thực thụ**.
   - Pipeline 2 (`flow_bundler.py`) phụ thuộc thao tác copy-paste thủ công lên web **Google Flow**.
2. **Chưa đối chiếu ngữ nghĩa từng đoạn cắt B-Roll với từng đoạn thoại (`sections`):**
   - Trong `broll_director.py`, `assemble_broll_video` cắt B-Roll theo `stride = 6.5s` tuần tự chứ chưa dùng `VisualFeatureScorer` (CLIP) để gán đúng đoạn clip khớp với `visual_mood` của từng `section_index`.
3. **Chưa tối ưu tốc độ F5-TTS trên CPU:**
   - Sinh 10 phân đoạn F5-TTS trên CPU mất khá nhiều thời gian (~20–45 phút) do chạy tuần tự từng câu và dùng `nfe_step=16` trên CPU.

---

## 4. Các Hướng Phát Triển Tiếp Theo (Trọng Tâm: Tự Sinh Video Không Dùng Flow & Không Tải Từ Website)

Để giải quyết đúng yêu cầu **"không muốn dùng Google Flow thủ công trên web, nhưng vẫn tự động generate ra được video ngay trong máy mà không cần tải video từ YouTube/Pexels/Pixabay về"**, có **3 hướng kiến trúc** khả thi theo phần cứng máy:

### Hướng A: Procedural Motion Graphics & Programmatic Video Engine (Chạy 100% Local trên CPU, 0đ, Không cần GPU)
* **Ý tưởng cốt lõi:** Thay vì đi tìm video quay sẵn trên mạng, hệ thống **tự code ra video bằng đồ họa lập trình** khớp tuyệt đối 100% với kịch bản — cực kỳ phù hợp với các chủ đề bạn đang làm (*Số Pi, Toán học, Khoa học, Vũ trụ, Kinh tế, Lịch sử*).
* **Công nghệ đề xuất:**
  1. **Manim Community Edition (`manim`)** hoặc **Skia / Cairo / Pillow + NumPy + FFmpeg**:
     - LLM sinh kịch bản kèm cấu trúc tham số đồ họa (hoặc mã Manim an toàn trong sandbox) cho từng `section`: vẽ hình tròn chia cung số Pi, đồ thị hàm số, bản đồ vector, timeline sự kiện lịch sử, các hạt nguyên tử va chạm, chữ số phát sáng trên nền `#0D0F12`.
     - Render trực tiếp ra `.mp4` 1080×1920 30fps/60fps ngay trên CPU trong vài chục giây — **không dính chữ YouTube, không bản quyền, không cần internet để tải video**.
  2. **2.5D Ken Burns + Parallax Depth + Animated Overlays (FFmpeg + Depth Anything V2 local):**
     - Nếu cần cảnh chân thực (di tích, lăng mộ, nhân vật), có thể sinh ảnh local (SDXL/Flux) hoặc lấy ảnh sạch rồi dùng model ước lượng chiều sâu nhẹ tạo hiệu ứng camera 3D Parallax + hạt bụi ánh sáng (`overlay`) thành video chuyển động thực thụ.

### Hướng B: Local AI Video Generation API (100% Offline, Không Web, Không Flow — Yêu cầu máy có GPU VRAM ≥ 8–16 GB)
* **Ý tưởng cốt lõi:** Chạy một backend sinh video mã nguồn mở ngay trên máy dưới dạng local service (`127.0.0.1`), `wav2video` gọi API nội bộ tự động cho từng phân đoạn `visual_mood`.
* **Công nghệ đề xuất:**
  - **ComfyUI Headless Server (`http://127.0.0.1:8188/prompt`)** kết hợp các model sinh video nhẹ/nhanh hiện nay:
    - **LTX-Video (Lightricks)** hoặc **Wan2.1 (1.3B / T2V & I2V)** hoặc **CogVideoX-2B / AnimateDiff-Lightning**:
      - `Wan2.1-T2V-1.3B` hoặc `LTX-Video` có thể chạy trên GPU 8–12GB VRAM, tự sinh từng clip 3–5 giây từ `visual_mood` bằng tiếng Anh mà không cần mở trình duyệt Google Flow.
  - **Kiến trúc tích hợp vào `wav2video`:**
    - Tạo module mới `graph/local_video_gen.py` thay cho `yt-dlp` trong `fetch_broll_footage()`: nhận danh sách `sections`, gửi batch workflow JSON vào ComfyUI API cục bộ, chờ nhận các file `clip_01.mp4 ... clip_N.mp4`, đưa thẳng vào `assemble_broll_video()`.

### Hướng C: Direct Video-Gen API (Không cần GPU trên máy, Không cần mở web Flow, Không tải B-roll YouTube)
* **Ý tưởng cốt lõi:** Nếu máy chỉ có CPU (như máy hiện tại không có CUDA) nhưng muốn video AI điện ảnh hoàn toàn tự động mà không phải thao tác tay trên trang web Google Flow, thay thế luồng copy-paste Flow bằng **gọi thẳng Video Generation API**:
  - **Google Veo API** (qua `google-genai` SDK chính thức với chính `GEMINI_API_KEY` nếu tài khoản có bật billing/Veo access) hoặc các endpoint **Fal.ai / Replicate / Kling API** (chạy `LTX-Video` / `Wan2.1` / `Kling` qua API theo giây với chi phí rất thấp).
  - Giao diện `app.py` chỉ cần thêm 1 lựa chọn nguồn hình:
    `Tự sinh AI Video (Local ComfyUI)` | `Tự sinh AI Video (API)` | `Đồ họa Manim (CPU)` | `Tải B-Roll YouTube`.

---

### Các Cải Tiến Thuật Toán Bổ Sung (Dễ làm ngay để nâng chất lượng)
1. **Gắn `VisualFeatureScorer` (CLIP) vào `broll_director.py`:** Chấm điểm các đoạn cắt B-Roll với `visual_mood` của từng `section_index` để hình và lời khớp nhau từng cảnh, đồng thời áp dụng `ContinuityHarmonizer` đồng bộ màu giữa các cảnh cắt.
2. **Tăng tốc F5-TTS trên CPU / Hỗ trợ ONNX & Quantization:** Giảm `nfe_step` linh hoạt hoặc cache các đoạn mở/kết lặp lại, hỗ trợ tự nhận diện GPU nếu chạy trên máy có CUDA.
3. **Xuất gói phụ trợ mà vẫn giữ video sạch:** Khi `sub_style="none"`, tự động xuất kèm file `subtitles.srt`, `caption.txt` và `cover_9x16.jpg` trong thư mục run để người dùng đăng ngay lên TikTok/Shorts mà không làm bẩn khung hình video gốc.

