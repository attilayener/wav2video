# Kiến Trúc Tổng Thể & Chi Tiết Thuật Toán — `wav2video`

> **Mục đích tài liệu:** Mô tả đầy đủ kiến trúc phần mềm, các thuật toán đang vận hành thực tế trong codebase (cập nhật sau đợt nâng cấp toàn diện), cùng các khoảng trống còn lại và hướng phát triển **tự sinh video không dùng Google Flow thủ công và không phụ thuộc tải video từ website ngoài** — phục vụ đánh giá kỹ thuật.

---

## 1. Tổng Quan Kiến Trúc Hệ Thống

`wav2video` vận hành theo **kiến trúc 2 đường ống (Dual-Pipeline Architecture)** dùng chung tầng Audio Mastering, Visual Quality/Continuity, FFmpeg Rendering và Assets:

```mermaid
flowchart TD
    UI["Desktop GUI / CLI\n(app.py · main.py · run.sh / run.bat)"] --> Router{"Chế độ chạy"}

    Router -->|"--broll (Mặc định App)"| P1["Pipeline 1: Pure-Python Long-Form B-Roll\n(graph/broll_director.py)"]
    Router -->|"Topic ngắn / --book / --daily"| P2["Pipeline 2: LangGraph StateGraph\n(graph/workflow.py + graph/nodes/*)"]

    subgraph P1_Detail["Pipeline 1: Phim Tài Liệu Dài 1–10 Phút (Stage Checkpointed)"]
        P1 --> S1["1. Định tuyến Đạo diễn & Biên kịch\nclassify_topic_and_expert + select_visual_ui_model\n(Checkpoint: broll_script.json)"]
        S1 --> S2["2. Tổng hợp Giọng nói & Hòa âm\nsynthesize_broll_narration()\n(Checkpoint: voiceover_studio.wav + audio_timings.json)"]
        S2 --> S3["3. Săn, Lọc Thumbnail CLIP & Cache Tư liệu\nfetch_broll_footage() + footage_cache/"]
        S3 --> S4["4. Cắt theo Nhịp Thoại, CLIP, dHash, QC 3-Frame & Màu\nassemble_broll_video() -> raw_visual_merged.mp4"]
        S4 --> S5["5. Xuất Master 1080p & Manifest Provenance\nrender_final_master_video() -> broll_manifest.json"]
    end

    subgraph P2_Detail["Pipeline 2: Video Ngắn / Book RAG (LangGraph)"]
        P2 --> N1["Node 1: filter_context_node\nBook RAG Hybrid (BM25 + E5 + Optional Reranker)"]
        N1 --> N15["Node 1.5: intent_router_node\n(NO_HUMAN_BROLL / HUMAN_NO_LIPSYNC)"]
        N15 --> N2["Node 2: prompt_architect_node\n13 Narrative Models + 14 Experts"]
        N2 --> N3["Node 3: prompt_scorer_node\nDeterministic Fact-Check + Groundedness + LLM Critic"]
        N3 -->|"S_rag thấp (< 3 lần)"| N1
        N3 -->|"Đạt ngưỡng"| N4["Node 4: media_generator_node\nVisualFeatureScorer (CLIP) + ContinuityHarmonizer"]
        N4 --> N5["Node 5: visual_judge_node\nKiểm định lệch A/V & xuất báo cáo"]
    end

    subgraph Shared["Tầng Lõi Dùng Chung"]
        TTS["Audio Engine (graph/audio_sync.py)\n• F5-TTS Clone (CUDA/CPU + tts_cache + draft/final)\n• Edge-TTS / gTTS / Local VITS\n• Attack/Release Ducking + -14 LUFS"]
        VIS["Visual Engine (graph/visual_scorer.py)\n• CLIP ViT-B/32 (0-token)\n• Laplacian + Reinhard lutrgb"]
        VID["Video Engine (graph/video_renderer.py)\n• FFmpeg 9:16 / 16:9, Zoom/Pan, Xfade, .ASS"]
    end

    S2 --> TTS
    N4 --> TTS
    S3 --> VIS
    S4 --> VIS
    N4 --> VIS
    S5 --> VID
    N4 --> VID
```

### Bảng ánh xạ Module chính
| Tầng | File mã nguồn | Vai trò cốt lõi |
|---|---|---|
| **Giao diện & CLI** | `app.py`, `main.py`, `app_config.json` | Tkinter Desktop App (thread/subprocess, nút Hủy, live log, progress bar `%`), API key tách biệt trong `.env` |
| **Định tuyến Đạo diễn** | `prompts/narrative_models.py`, `prompts/architect_prompt.py`, `prompts/deterministic_validator.py` | 13 mô hình tự sự, 14 chuyên gia, 7 trường phái thị giác (`VISUAL_UI_MODELS`), 10 quy tắc chống kết cụt |
| **Luồng B-Roll dài** | `graph/broll_director.py` | Pipeline tuyến tính có checkpoint theo stage, tìm/cache B-Roll, cắt theo nhịp câu, CLIP + dHash + ContinuityHarmonizer |
| **Luồng Book RAG** | `graph/book_rag.py`, `graph/workflow.py`, `graph/nodes/*` | Nạp `.epub/.pdf/.docx/.txt` vào SQLite FTS5 + vector E5, optional Cross-Encoder reranker, deterministic fact-check |
| **Âm thanh & Voice** | `graph/audio_sync.py`, `graph/voice_clone_vietnamese.py` | F5-TTS (CUDA/CPU, câu cache, `draft`), từ điển phát âm, chuẩn hóa số/đơn vị/La Mã/ngày, attack/release ducking, `-14 LUFS` |
| **Thị giác & Render** | `graph/visual_scorer.py`, `graph/video_renderer.py`, `graph/asset_fetcher.py` | CLIP ViT-B/32 0-token, Laplacian, Reinhard color transfer, FFmpeg `zoompan`/`xfade`/`lutrgb`/`.ass` |
| **Kiểm thử** | `tests/test_core_algorithms.py`, `tests/test_visual_phase2.py` | Unit tests cho hàm thuần (`vn_number_to_words`, regex chuẩn hóa, dHash, fact-check, attack/release, relevance filter) và E2E |

---

## 2. Chi Tiết Các Thuật Toán Đang Vận Hành

### 2.1. Định tuyến Đạo diễn, Trường phái Thị giác & Chống Kết "Cụt"
* **`classify_topic_and_expert()` (`prompts/narrative_models.py`):** Chọn **1/13 Mô hình Tự sự** (`abt`, `in_medias_res`, `freytag_3_act`, `pixar_story_spine`, `scqa`, `visual_math_essay`, `hook_retain_payoff`, `myth_vs_reality`, `open_loops`, `rule_of_three`, `pas`, `bab`, `aida`) và **1/14 Chuyên gia Lĩnh vực**.
* **`select_visual_ui_model()` (`prompts/architect_prompt.py`):** Ánh xạ chủ đề sang **1/7 Trường phái Thị giác** (`manim_dark_mode`, `frameless_glassmorphism`, `editorial_mixed_media`, `neo_brutalism_wireframe`, `swiss_minimal_typography`, `cyberpunk_terminal_hud`, `vintage_archival_sepia`) để dẫn hướng từ khóa B-Roll (`broll_query_en` theo từng section và `broll_search_queries` tổng).
* **`ANTI_ABRUPT_ENDING_RULES`:** Ép phân đoạn cuối tuân thủ Peak–End Rule, Zeigarnik Closed Loop (đóng dứt khoát câu hỏi đã mở ở Hook), Bookend Callback và Catharsis/Denouement.

### 2.2. Book RAG Hybrid Search, Reranker & Kiểm Định Dữ Liệu 0-Token (`graph/book_rag.py`)
1. **Phân đoạn thông minh (`chunk_book_paragraphs`):** Tách theo ranh giới chương/mục (`_SECTION_RE`), gom ~800–1200 từ có overlap 1–2 đoạn cuối.
2. **Truy xuất Lai (`retrieve_chunks`):**
   - **Lexical (`lex_s`)**: SQLite FTS5 `bm25(chunks_fts)` + khớp token chuẩn hóa tiếng Việt.
   - **Dense Cosine (`d_raw`)**: Vector `intfloat/multilingual-e5-small` (chuẩn hóa L2, `float32` BLOB), chuẩn hóa Min-Max thành `d_norm`.
   - **Tổng hợp (tham số hóa qua env để hiệu chỉnh):**
     $$\text{hybrid} = W_{\text{dense}} \cdot d_{\text{norm}} + W_{\text{lex}} \cdot \text{lex}_s \quad (\text{mặc định } 0.62 / 0.38)$$
   - **Cross-Encoder Reranker (tùy chọn `RAG_USE_RERANKER=true`):** `_rerank_chunks_cross_encoder()` dùng `BAAI/bge-reranker-v2-m3` sắp xếp lại top pool khi sách dài.
3. **Kiểm tra Xác định Dữ Liệu (`verify_deterministic_facts`) & Groundedness (`compute_groundedness_local`):**
   - Trích số liệu/năm/thập phân ($\ge 2$ chữ số) và tên riêng viết hoa giữa câu trong `narration_vn`, đối chiếu trực tiếp với `source_text` (0-token).
   - Tính điểm bám sát tổng hợp:
     $$\text{sem}_{\text{norm}} = \text{clip}\left(\frac{\max(\text{sim}) - 0.71}{0.17},\ 0,\ 1\right)$$
     $$\text{score}_{\text{scene}} = 0.62 \cdot \text{sem}_{\text{norm}} + 0.23 \cdot \text{overlap} + 0.15 \cdot \text{fact\_score}$$
   - Nếu có số liệu/năm bịa đặt không có trong nguồn (`missing_numbers`), phạt cứng $\text{score}_{\text{scene}} \le 0.45$ và gắn vào `weak_scenes` (kích hoạt `QueryRewriter` loop).

### 2.3. Tổng Hợp Giọng Nói & Hòa Âm Studio (`graph/voice_clone_vietnamese.py`, `graph/audio_sync.py`)
1. **Từ điển Phát âm & Chuẩn hóa Mở Rộng (`normalize_vi_text_for_tts`):**
   - Từ điển `_VI_PRONUNCIATION_MAP`: `NASA` $\rightarrow$ `na xa`, `π` $\rightarrow$ `pi`, `GPS` $\rightarrow$ `gi pi ét`, `DNA` $\rightarrow$ `đi en ây`, `AI` $\rightarrow$ `ây ai`, `CEO` $\rightarrow$ `xi i ô`, `UNESCO` $\rightarrow$ `iu nét cô`, `GDP`, `USB`, `COVID`, `VTV`.
   - Chuẩn hóa đơn vị (`km/h`, `m/s`, `°C`, `°F`, `km²`, `m²`, `kg`, `km`, `cm`, `mm`, `%`), khoảng năm (`1945–1975` $\rightarrow$ *"đến"*), ngày tháng (`25/11/2026`), số La Mã theo ngữ cảnh & viết hoa (`thế kỷ XIV` $\rightarrow$ *"mười bốn"*), số thập phân (`3.14` $\rightarrow$ *"ba phẩy mười bốn"*).
2. **Offline Voice Clone F5-TTS (`clone_vietnamese_speech`):**
   - Tự động nhận `cuda` nếu có, fallback `cpu`.
   - Tách câu đơn theo `[.?!]` gọi `infer_process` ở `speed=0.68`, khoảng nghỉ `0.25s` giữ $F_0$ ổn định ~264–266 Hz.
   - Cache từng câu theo SHA-1 (`sent|ref|speed|nfe`) tại `workspace/tts_cache/`; hỗ trợ `draft=True` (`nfe_step=8`) vs bản cuối (`nfe_step >= 16`).
3. **Chọn BGM theo Mood & Auto-Ducking Attack/Release (`_resolve_bgm_file`, `_smooth_attack_release`):**
   - Ánh xạ từ khóa `visual_mood` / `music_mood` chọn nhạc nền phù hợp (`cinematic_piano_ambient.mp3`, `tiktok_mystery_phonk.mp3`, `cinematic_mystery_suspense.mp3`).
   - Nối vòng mượt `_loop_audio_smooth` (crossfade `1.5s`).
   - Làm mượt bao biên độ theo block `5ms` với **attack nhanh `25ms`** / **release chậm `350ms`**:
     $$\alpha = 1 - e^{-\Delta t / \tau},\quad \tau \in \{\tau_{\text{attack}}, \tau_{\text{release}}\}$$
     $$\text{ducking\_gain} = 0.95 - 0.27 \cdot \text{clip}(\text{smooth\_env} \times 1.8,\ 0,\ 1)$$
   - Master peak scaling `0.89` (clone) hoặc chuẩn hóa EBU R128 **`-14 LUFS`** (`loudnorm`).

### 2.4. Săn Nguồn, Kiểm Duyệt Đa Tầng & Dựng B-Roll (`graph/broll_director.py`, `graph/visual_scorer.py`)
1. **Tìm kiếm & Lọc trước khi tải (`fetch_broll_footage`):**
   - Kiểm tra phiên bản `yt-dlp` (`_check_ytdlp_version`), cảnh báo khi lỗi thời.
   - Ưu tiên `broll_query_en` từng section + `broll_search_queries`.
   - Kiểm duyệt tiêu đề 2 lớp (`_extract_core_topic_keywords` + `_is_title_topic_relevant` khớp `\b...\b`), lọc thời lượng (`25–1800s`).
   - Kiểm tra thumbnail bằng CLIP (`thumb_clip >= 0.16`) trước khi tải video; ưu tiên `license` **Creative Commons**; chỉ tải đoạn cần dùng (`--download-sections *00:08-01:30`).
   - Cache theo `video_id` tại `workspace/footage_cache/`.
   - Fallback cục bộ từ `assets/default_scenes/` trước (không phụ thuộc cứng Pollinations).
2. **Lập lịch cắt theo nhịp thoại (`_plan_speech_cadence_shots`):**
   - Chia từng `section` theo ranh giới câu (dựa vào tỷ lệ số từ trên `timings` thực tế của TTS) thành các slot `3.0–5.5s`.
3. **Kiểm duyệt 3-frame, CLIP matching, dHash & Đồng bộ màu (`_inspect_cut_quality`, `assemble_broll_video`):**
   - Với mỗi slot, sinh tối đa 3 ứng viên, trích 3 frame (đầu/giữa/cuối) kiểm tra: tối đen (`< 18.0`), đứng hình (`diff < 1.0`), nhảy cảnh giữa chừng (`diff > 58.0`), mờ Laplacian (`< 14.0`), `letterbox` viền đen, chữ/watermark (`top 15%`, `bot 25%`, `4 góc 15%x15%`), lọc dính người (`NO_HUMAN_BROLL` qua `_HUMAN_PROMPTS`), chống trùng lặp **64-bit dHash** (`Hamming <= 6`), và chấm điểm **CLIP** theo `broll_query_en`/`visual_mood` để chọn ứng viên điểm cao nhất.
   - Chạy **Reinhard `lutrgb` ContinuityHarmonizer** khi độ liên tục màu `compute_pair_continuity < 0.75`.
4. **Checkpoint theo Stage có Hash đầu vào & Logging có cấu trúc (`run_broll_pipeline`):**
   - Tính SHA-1 đầu vào (`topic`, `duration_mins`, `script_file`, `voice`, `speed`, `ref_audio`, `aspect_ratio`, `sub_style`, `footage`) lưu vào `checkpoint_meta.json`; tự động hủy các checkpoint cũ (`broll_script.json`, `voiceover_studio.wav`, `audio_timings.json`, `audio_sentence_timings.json`, `raw_visual_merged.mp4`) nếu đầu vào thay đổi.
   - Ghi `stage_timings_sec`, `footage_provenance`, `footage_failed_sources` (`footage_failed_sources.json`), `cut_stats` (`rejected` theo lý do, `relaxed_recovered`, `cuts_provenance` kèm mốc giây nguồn) vào `broll_manifest.json`.
5. **Timestamp cấp câu thật từ TTS & Cache Embedding CLIP:**
   - `clone_vietnamese_speech` và `synthesize_scene_voiceover` ghi `audio_sentence_timings.json` (tổng dồn từng câu kèm khoảng nghỉ) để `_plan_speech_cadence_shots` đổi cảnh đúng ranh giới câu thật.
   - `VisualFeatureScorer` cache embedding văn bản và khung hình CLIP vào bộ nhớ + đĩa (`workspace/clip_cache/*.npy`) để tăng tốc trên CPU.
6. **Cấu hình QC tập trung & Tải nguồn ổn định:**
   - `BROLL_QC_CONFIG` gom toàn bộ ngưỡng `strict` / `relaxed` kèm công tắc `enable_progressive_relaxation` (nới ngưỡng dần khi cả 3 ứng viên của một slot đều bị loại trước khi fallback).
   - `fetch_broll_footage` tải với retry/backoff (tối đa 3 lần), giới hạn song song (`max_workers=2`) và ghi lại nguồn tải lỗi vào `footage_failed_sources.json`.

---

## 3. Quyết Định Thiết Kế & Điểm Còn Mở

**Quyết định thiết kế: nguồn hình là video web (`yt-dlp`), các hướng sinh video tự động để ngỏ.**

Hệ thống hiện tại sử dụng video B-Roll thực tế tìm và tải có chọn lọc từ web qua `yt-dlp` (lọc tiêu đề, thời lượng, thumbnail CLIP, tải theo đoạn `--download-sections` và cache theo `video_id`), kết hợp fallback Ken Burns cục bộ khi không có mạng hoặc thiếu nguồn. Các hướng tự sinh video hoàn toàn (procedural motion graphics hay video-gen AI) được để ngỏ cho nhu cầu mở rộng sau này nếu cần.

Điểm hiệu chỉnh còn lại:
- **Hiệu chỉnh ngưỡng thực nghiệm trên tập dữ liệu gán nhãn (`book_rag.py`):** Các hằng số trong `book_rag.py` (`0.71`, `0.17`, `0.62/0.38`, `0.50`) đã được tách thành biến cấu hình, có thể gán nhãn tay ~50–100 câu đúng/sai thực tế để tối ưu ROC/F1 theo từng bộ sách.
