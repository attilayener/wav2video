import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from graph.audio_sync import (
    _generate_cinematic_ambient_bgm,
    _master_and_mix,
    _roman_to_int,
    _smooth_attack_release,
    normalize_vi_text_for_tts,
    vn_number_to_words,
)
from graph.book_rag import verify_deterministic_facts
from graph.broll_director import (
    _compute_dhash,
    _hamming_distance,
    _is_title_topic_relevant,
    _parse_scdet_times,
    _plan_speech_cadence_shots,
    _shot_indexed_start,
    _single_shot_intervals,
    _stride_candidate_start,
)


class TestCoreAlgorithms(unittest.TestCase):
    def test_vn_number_to_words(self) -> None:
        self.assertEqual(vn_number_to_words(0), "không")
        self.assertEqual(vn_number_to_words(15), "mười lăm")
        self.assertEqual(vn_number_to_words(105), "một trăm linh năm")
        self.assertEqual(vn_number_to_words(1974), "một nghìn chín trăm bảy mươi bốn")

    def test_normalize_vi_text_for_tts(self) -> None:
        out_pi = normalize_vi_text_for_tts("Số π xấp xỉ 3.14 và NASA đo đạt 30% ở 25°C, tốc độ 120 km/h.")
        self.assertIn("pi", out_pi)
        self.assertIn("ba phẩy mười bốn", out_pi)
        self.assertIn("na xa", out_pi)
        self.assertIn("ba mươi phần trăm", out_pi)
        self.assertIn("hai mươi lăm độ xê", out_pi)
        self.assertIn("ki lô mét trên giờ", out_pi)

        out_dates = normalize_vi_text_for_tts("Giai đoạn 1945–1975 từ 25/11/2026 ở thế kỷ XIV.")
        self.assertIn("đến", out_dates)
        self.assertIn("ngày hai mươi lăm tháng mười một năm", out_dates)
        self.assertIn("mười bốn", out_dates)

    def test_roman_to_int(self) -> None:
        self.assertEqual(_roman_to_int("XIV"), 14)
        self.assertEqual(_roman_to_int("IV"), 4)
        self.assertIsNone(_roman_to_int("ABC"))

    def test_smooth_attack_release(self) -> None:
        sr = 1000
        env = np.zeros(1000, dtype=np.float32)
        env[200:400] = 1.0
        sm = _smooth_attack_release(env, sr, attack_ms=20.0, release_ms=300.0)
        self.assertEqual(len(sm), len(env))
        # Attack nhanh (đạt > 0.7 sau 50ms) và release chậm (vẫn > 0.2 sau 150ms tắt tiếng)
        self.assertGreater(float(sm[250]), 0.7)
        self.assertGreater(float(sm[550]), 0.2)

    def test_broll_title_relevance(self) -> None:
        self.assertFalse(
            _is_title_topic_relevant(
                "Coordinate Systems: Latitude and Longitude",
                "abstract dark grid coordinate system visualization",
                "bí mật số pi",
            )
        )
        self.assertFalse(
            _is_title_topic_relevant(
                "Pangolin 4K Wildlife Documentary",
                "number pi mathematics 4k",
                "bí mật số pi",
            )
        )
        self.assertTrue(
            _is_title_topic_relevant(
                "Visualizing Why Pi Is Irrational",
                "number pi mathematics 4k",
                "bí mật số pi",
            )
        )

    def test_scdet_metadata_parsing_and_interval_index(self) -> None:
        metadata = """frame:0    pts:0       pts_time:0
lavfi.scd.mafd=0.000
lavfi.scd.score=0.000
frame:10   pts:20480   pts_time:2
lavfi.scd.time=2.000000
frame:27   pts:55296   pts_time:5.4
lavfi.scd.time=5.400000
lavfi.scd.time=5.400000
"""
        self.assertEqual(_parse_scdet_times(metadata), [2.0, 5.4])
        with patch("graph.broll_director._scdet_boundaries", return_value=[5.4, 2.0]):
            intervals = _single_shot_intervals(Path("source.mp4"), 8.0)
        self.assertEqual(intervals, [(0.0, 2.0), (2.0, 5.4), (5.4, 8.0)])

    def test_no_scdet_boundaries_falls_back_to_stride_sampling(self) -> None:
        with patch("graph.broll_director._scdet_boundaries", return_value=[]):
            self.assertEqual(_single_shot_intervals(Path("source.mp4"), 8.0), [])
        # The legacy offset must stay byte-for-byte available as the fallback.
        self.assertAlmostEqual(_stride_candidate_start(60.0, 4.0, 2, 1), max(2.0, (13.0 + 11.3) % 55.0))

    def test_shot_indexed_start_stays_inside_unbroken_shots(self) -> None:
        intervals = [(0.0, 1.0), (2.0, 6.0), (6.0, 12.0)]
        for shot_index in range(6):
            for cand_idx in range(3):
                start = _shot_indexed_start(intervals, 3.0, shot_index, cand_idx)
                self.assertIsNotNone(start)
                assert start is not None
                # The picked window [start, start + 3] must fit inside one of
                # the long shots with a 0.5s edge margin, never cross a cut.
                inside = any(
                    lo + 0.5 <= start and start + 3.0 <= hi - 0.5
                    for lo, hi in intervals
                    if hi - lo >= 4.0
                )
                self.assertTrue(inside, f"start={start} crossed a scene boundary")
        self.assertEqual(_shot_indexed_start(intervals, 6.0, 0, 0), None)
        self.assertEqual(_shot_indexed_start([], 3.0, 0, 0), None)

    def test_dhash_deduplication(self) -> None:
        img1 = Image.new("RGB", (64, 64), (120, 120, 120))
        img2 = Image.new("RGB", (64, 64), (121, 121, 121))
        for x in range(32):
            for y in range(64):
                img1.putpixel((x, y), (20, 20, 20))
                img2.putpixel((x, y), (22, 22, 22))
        h1 = _compute_dhash(img1)
        h2 = _compute_dhash(img2)
        self.assertLessEqual(_hamming_distance(h1, h2), 2)

    def test_speech_cadence_shots(self) -> None:
        sections = [
            {"section_index": 1, "visual_mood": "circle pi"},
            {"section_index": 2, "visual_mood": "galaxy"},
        ]
        timings = [(0.15, 8.55), (8.65, 13.05)]
        shots = _plan_speech_cadence_shots(sections, timings, 13.2)
        self.assertGreaterEqual(len(shots), 3)
        self.assertEqual(shots[0]["section_index"], 1)
        self.assertEqual(shots[-1]["section_index"], 2)

    def test_deterministic_fact_verification(self) -> None:
        src = "Năm 1761, nhà toán học Johann Lambert chứng minh Pi là số vô tỷ."
        ok = verify_deterministic_facts("Năm 1761, Johann Lambert đã chứng minh điều này.", src)
        self.assertEqual(ok["fact_score"], 1.0)
        self.assertEqual(ok["missing_numbers"], [])

        hallucinated = verify_deterministic_facts("Năm 1999, tại Paris, ông chứng minh điều này.", src)
        self.assertLess(hallucinated["fact_score"], 1.0)
        self.assertIn("1999", hallucinated["missing_numbers"])


    def test_bgm_and_master_mix_not_none(self) -> None:
        import tempfile
        from pathlib import Path
        sr = 24000
        voice = np.zeros(sr * 2, dtype=np.float32)
        env = np.zeros(sr * 2, dtype=np.float32)
        bgm = _generate_cinematic_ambient_bgm(len(voice), sr, env, music_mood="cinematic_mystery_suspense")
        self.assertIsNotNone(bgm)
        self.assertEqual(len(bgm), len(voice))
        with tempfile.TemporaryDirectory() as td:
            out = _master_and_mix(voice, sr, sr, Path(td) / "mix.wav", skip_dsp=True)
            self.assertTrue(out.exists())

    def test_checkpoint_input_hash_invalidation(self) -> None:
        import tempfile
        from pathlib import Path
        from graph.broll_director import _compute_pipeline_input_hash, _validate_and_update_checkpoint_meta

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            ckpt = run_dir / "broll_script.json"
            ckpt.write_text('{"title": "old"}', encoding="utf-8")

            h1, p1 = _compute_pipeline_input_hash(
                topic="Chủ đề A", duration_mins=3.0, footage=None, audio=None,
                voice="clone", speed=1.15, aspect_ratio="9:16", sub_style="none", script_file=None,
            )
            self.assertTrue(_validate_and_update_checkpoint_meta(run_dir, h1, p1))
            self.assertTrue(ckpt.exists())

            # Cùng tham số -> giữ checkpoint
            self.assertTrue(_validate_and_update_checkpoint_meta(run_dir, h1, p1))
            self.assertTrue(ckpt.exists())

            # Đổi chủ đề -> tự động xóa checkpoint cũ
            h2, p2 = _compute_pipeline_input_hash(
                topic="Chủ đề B", duration_mins=3.0, footage=None, audio=None,
                voice="clone", speed=1.15, aspect_ratio="9:16", sub_style="none", script_file=None,
            )
            self.assertNotEqual(h1, h2)
            self.assertFalse(_validate_and_update_checkpoint_meta(run_dir, h2, p2))
            self.assertFalse(ckpt.exists())

    def test_true_sentence_timings_shot_planning(self) -> None:
        sections = [{"section_index": 1, "narration": "A. B.", "broll_query_en": "ocean"}]
        timings = [(0.0, 6.0)]
        sent_timings = [
            {"section_index": 1, "start": 0.0, "end": 1.5, "text": "A."},
            {"section_index": 1, "start": 1.5, "end": 6.0, "text": "B."},
        ]
        shots = _plan_speech_cadence_shots(sections, timings, 6.0, sentence_timings=sent_timings)
        self.assertEqual(len(shots), 3)
        self.assertAlmostEqual(shots[0]["duration"], 1.5, places=2)
        self.assertAlmostEqual(shots[1]["duration"] + shots[2]["duration"], 4.5, places=2)

    def test_clip_embedding_cache_disk_hit(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from PIL import Image
        import graph.visual_scorer as vs

        with tempfile.TemporaryDirectory() as td:
            scorer = vs.VisualFeatureScorer(use_clip=True, cache_dir=Path(td))
            fake_img_feat = torch.ones((1, 4), dtype=torch.float32)
            fake_txt_feat = torch.ones((1, 4), dtype=torch.float32) * 0.25
            im = Image.new("RGB", (64, 64), (120, 120, 120))

            with patch.object(vs, "_get_clip_bundle", return_value=(object(), object(), "cpu")), \
                 patch.object(vs, "_clip_encode_frames", return_value=fake_img_feat) as m_img, \
                 patch.object(vs, "_clip_encode_texts", return_value=fake_txt_feat) as m_txt:
                s1, _, _ = scorer._clip_scores([im], "mountain aerial", False, cache_key="vid1_2.0")
                self.assertIsNotNone(s1)
                self.assertEqual(m_img.call_count, 1)
                self.assertEqual(m_txt.call_count, 1)

                # Lần 2 từ scorer mới (memory rỗng) phải đọc từ disk cache, không gọi encoder lại
                scorer2 = vs.VisualFeatureScorer(use_clip=True, cache_dir=Path(td))
                s2, _, _ = scorer2._clip_scores([im], "mountain aerial", False, cache_key="vid1_2.0")
                self.assertEqual(s1, s2)
                self.assertEqual(m_img.call_count, 1)
                self.assertEqual(m_txt.call_count, 1)

    def test_inspect_cut_quality_synthetic_clips(self) -> None:
        import subprocess
        import tempfile
        from pathlib import Path
        from graph.broll_director import BROLL_QC_CONFIG, _get_ffmpeg_bin, _inspect_cut_quality

        ff = _get_ffmpeg_bin()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # 1. Dark clip
            dark_mp4 = d / "dark.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i", "color=c=black:s=160x160:d=1.2:r=10", "-pix_fmt", "yuv420p", str(dark_mp4)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            self.assertEqual(_inspect_cut_quality(dark_mp4)["reason"], "dark")

            # 2. Static bright clip (no motion)
            static_mp4 = d / "static.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i", "color=c=#808080:s=160x160:d=1.2:r=10", "-pix_fmt", "yuv420p", str(static_mp4)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            self.assertEqual(_inspect_cut_quality(static_mp4)["reason"], "static")

            # 3. Clean moving textured clip (moving gradient / noise)
            clean_mp4 = d / "clean.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i", "testsrc2=s=160x160:d=1.5:r=10", "-pix_fmt", "yuv420p", str(clean_mp4)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            res_clean = _inspect_cut_quality(clean_mp4)
            self.assertTrue(res_clean["usable"], f"Expected clean clip usable, got: {res_clean}")

            # 4. Letterbox clip (black top/bottom bars, bright moving center)
            lb_mp4 = d / "letterbox.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i",
                 "testsrc2=s=160x80:d=1.2:r=10,pad=160:160:0:40:black",
                 "-pix_fmt", "yuv420p", str(lb_mp4)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            self.assertEqual(_inspect_cut_quality(lb_mp4)["reason"], "letterbox")

            # 5. Progressive relaxation config check (borderline soft clip)
            dim_mp4 = d / "dim.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i",
                 "testsrc2=s=160x160:d=1.2:r=10,gblur=sigma=1.6",
                 "-pix_fmt", "yuv420p", str(dim_mp4)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            self.assertEqual(_inspect_cut_quality(dim_mp4)["reason"], "blurry")
            rel = BROLL_QC_CONFIG["relaxed"]
            res_rel = _inspect_cut_quality(
                dim_mp4,
                min_brightness=float(rel["min_brightness"]),
                min_laplacian_var=float(rel["min_laplacian_var"]),
                max_text_density=float(rel["max_text_density"]),
                max_scene_diff=float(rel["max_scene_diff"]),
                min_static_diff=float(rel["min_static_diff"]),
            )
            self.assertTrue(res_rel["usable"], f"Expected relaxed QC to recover borderline clip, got: {res_rel}")

    def test_fetch_broll_footage_mocked_ytdlp_retry_and_failed_log(self) -> None:
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock, patch
        from graph.broll_director import fetch_broll_footage

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_dir.mkdir(parents=True, exist_ok=True)
            cache_dir = Path(td) / "footage_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)

            # Fake yt-dlp: search returns 1 candidate, download fails 3 times
            def fake_run(cmd, *args, **kwargs):
                m = MagicMock()
                if "--flat-playlist" in cmd:
                    m.returncode = 0
                    m.stdout = "vid123\tMountain aerial 4k\t45\tNatGeo\tCreative Commons\t\n"
                    m.stderr = ""
                else:
                    m.returncode = 1
                    m.stdout = ""
                    m.stderr = "HTTP Error 429: Too Many Requests"
                return m

            with patch("graph.broll_director.WORKSPACE_DIR", Path(td)), \
                 patch("graph.broll_director._get_ytdlp_cmd", return_value=["yt-dlp"]), \
                 patch("graph.broll_director._check_ytdlp_version", return_value=None), \
                 patch("graph.broll_director._generate_fallback_topic_broll", return_value=[run_dir / "fallback.mp4"]), \
                 patch("graph.broll_director.time.sleep", return_value=None), \
                 patch("subprocess.run", side_effect=fake_run):
                files = fetch_broll_footage(["mountain aerial"], run_dir, topic="mountain")
                self.assertEqual(len(files), 1)

            fail_log = run_dir / "footage_failed_sources.json"
            self.assertTrue(fail_log.exists())
            fails = json.loads(fail_log.read_text(encoding="utf-8"))
            self.assertEqual(fails[0]["id"], "vid123")
            self.assertEqual(fails[0]["attempts"], 3)
            self.assertIn("429", fails[0]["error"])

    def test_generate_broll_script_outline_expand_and_word_guard(self) -> None:
        from unittest.mock import patch
        import graph.broll_director as bd

        outline_resp = {
            "title": "Quetzalcoatlus Bí Ẩn",
            "broll_search_queries": ["quetzalcoatlus 3d documentary"],
            "acts": [
                {"act_index": 1, "act_title": "Hook", "act_goal": "Mở nghịch lý", "num_sections": 2, "target_words": 200},
                {"act_index": 2, "act_title": "Twist", "act_goal": "Xương rỗng", "num_sections": 2, "target_words": 250},
                {"act_index": 3, "act_title": "Outro", "act_goal": "Kết", "num_sections": 2, "target_words": 300},
            ],
        }
        # Mỗi hồi chỉ trả 30 từ -> tổng 90 từ (< 85% của 750 từ) -> bắt buộc kích hoạt Word-count Guard
        short_act = lambda label: {
            "sections": [
                {"title": label, "narration_vn": ("từ " * 30).strip(), "visual_mood": "3d", "broll_query_en": "quetzalcoatlus"}
            ]
        }
        guard_resp = {
            "sections": [
                {"title": "Mở rộng 1", "narration_vn": ("mở " * 60).strip(), "visual_mood": "3d", "broll_query_en": "quetzalcoatlus flight"},
                {"title": "Mở rộng 2", "narration_vn": ("rộng " * 60).strip(), "visual_mood": "3d", "broll_query_en": "quetzalcoatlus fossil"},
            ]
        }
        calls = [outline_resp, short_act("Hồi 1"), short_act("Hồi 2"), short_act("Hồi 3"), guard_resp]
        with patch.object(bd, "call_gemini_thinking_structured", side_effect=calls) as m_llm:
            res = bd.generate_broll_script("Quetzalcoatlus", duration_mins=5.0, voice="clone")
            self.assertEqual(m_llm.call_count, 5)
            self.assertEqual(res["target_word_count"], 800)
            self.assertEqual(len(res["sections"]), 5)
            # Word-count Guard phải chèn trước đoạn kết ("Hồi 3")
            self.assertEqual(res["sections"][-1]["title"], "Hồi 3")

    def test_build_broll_ass_subtitles_16x9_and_sentence_timings(self) -> None:
        from graph.broll_director import build_broll_ass_subtitles

        ass = build_broll_ass_subtitles(
            sections=[{"narration_vn": "Fallback text"}],
            timings=[(0.0, 5.0)],
            target_w=1920,
            target_h=1080,
            title="Test 16:9",
            sub_style="tiktok_white",
            sentence_timings=[
                {"start": 0.2, "end": 1.8, "text": "nó tuyệt đối không thể bay được"},
                {"start": 2.0, "end": 4.1, "text": "nhưng xương của nó mỏng hơn vỏ lon"},
            ],
        )
        self.assertIn("&H00FFFFFF", ass)
        self.assertIn(",48,1", ass)  # margin_v = int(1080 * 0.045) = 48
        self.assertIn("Dialogue: 0,0:00:00.20,0:00:01.80", ass)
        self.assertIn("nó tuyệt đối không thể bay được", ass)

    def test_build_broll_ass_subtitles_custom_font_and_size(self) -> None:
        from graph.broll_director import build_broll_ass_subtitles

        ass = build_broll_ass_subtitles(
            sections=[{"narration_vn": "Fallback text"}],
            timings=[(0.0, 5.0)],
            target_w=1080,
            target_h=1920,
            title="Test 9:16",
            sub_style="tiktok_yellow",
            sentence_timings=[{"start": 0.2, "end": 1.8, "text": "xin chào thế giới"}],
            font_name="DejaVu Sans",
            font_size=64,
        )
        self.assertIn("Style: Default,DejaVu Sans,64,", ass)
        self.assertIn("xin chào thế giới", ass)

    def test_build_broll_ass_subtitles_default_font_and_auto_size(self) -> None:
        from graph.broll_director import build_broll_ass_subtitles

        ass_916 = build_broll_ass_subtitles(
            sections=[{"narration_vn": "Fallback text"}],
            timings=[(0.0, 5.0)],
            target_w=1080,
            target_h=1920,
            title="Test 9:16",
            sub_style="tiktok_yellow",
        )
        self.assertIn("Style: Default,Arial,92,", ass_916)  # int(1920 * 0.048) = 92

        ass_169 = build_broll_ass_subtitles(
            sections=[{"narration_vn": "Fallback text"}],
            timings=[(0.0, 5.0)],
            target_w=1920,
            target_h=1080,
            title="Test 16:9",
            sub_style="tiktok_white",
        )
        self.assertIn("Style: Default,Arial,47,", ass_169)  # int(1080 * 0.044) = 47

    def test_build_broll_ass_subtitles_font_size_clamped(self) -> None:
        from graph.broll_director import build_broll_ass_subtitles

        kwargs = dict(
            sections=[{"narration_vn": "Fallback text"}],
            timings=[(0.0, 5.0)],
            target_w=1080,
            target_h=1920,
            title="Clamp",
            sub_style="tiktok_yellow",
        )
        self.assertIn("Style: Default,Arial,200,", build_broll_ass_subtitles(font_size=999, **kwargs))
        self.assertIn("Style: Default,Arial,8,", build_broll_ass_subtitles(font_size=2, **kwargs))

    def test_font_name_from_ttf_reads_real_dejavu_font(self) -> None:
        import unittest
        from pathlib import Path

        from graph.broll_director import font_name_from_ttf

        dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if not dejavu.is_file():
            raise unittest.SkipTest("DejaVuSans.ttf not installed on this machine")
        self.assertEqual(font_name_from_ttf(str(dejavu)), "DejaVu Sans")

    def test_build_broll_ass_subtitles_accepts_ttf_path(self) -> None:
        import unittest
        from pathlib import Path

        from graph.broll_director import build_broll_ass_subtitles

        dejavu = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        if not dejavu.is_file():
            raise unittest.SkipTest("DejaVuSans.ttf not installed on this machine")
        ass = build_broll_ass_subtitles(
            sections=[{"narration_vn": "Fallback text"}],
            timings=[(0.0, 5.0)],
            target_w=1080,
            target_h=1920,
            title="TTF path",
            sub_style="tiktok_yellow",
            font_name=str(dejavu),
            font_size=64,
        )
        self.assertIn("Style: Default,DejaVu Sans,64,", ass)

    def test_font_name_from_ttf_rejects_non_font(self) -> None:
        import tempfile
        from pathlib import Path

        from graph.broll_director import font_name_from_ttf

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "not_a_font.ttf"
            bad.write_text("this is not a font file", encoding="utf-8")
            with self.assertRaises(ValueError):
                font_name_from_ttf(str(bad))

    def test_main_parse_args_sub_font_flags(self) -> None:
        from main import _parse_args

        opts = _parse_args(["--broll", "topic", "--sub-font", "DejaVu Sans", "--sub-font-size", "64"])
        self.assertEqual(opts["sub_font"], "DejaVu Sans")
        self.assertEqual(opts["sub_font_size"], 64)

        opts = _parse_args(["--broll", "topic"])
        self.assertEqual(opts["sub_font"], "")
        self.assertEqual(opts["sub_font_size"], 0)

        opts = _parse_args(["--broll", "topic", "--sub-font-size", "abc"])
        self.assertEqual(opts["sub_font_size"], 0)

    def test_app_build_cli_command_sub_font_flags(self) -> None:
        import app as app_module

        base = {
            "topic": "Test",
            "duration_mins": 3.0,
            "voice": "vanthanhthu",
            "aspect": "9:16",
            "sub_style": "tiktok_yellow",
            "max_mb": 20.0,
            "footage": "",
            "script_file": "",
        }
        cmd = app_module.build_cli_command({**base, "sub_font": "DejaVu Sans", "sub_font_size": 64})
        self.assertIn("--sub-font", cmd)
        self.assertEqual(cmd[cmd.index("--sub-font") + 1], "DejaVu Sans")
        self.assertIn("--sub-font-size", cmd)
        self.assertEqual(cmd[cmd.index("--sub-font-size") + 1], "64")

        cmd_default = app_module.build_cli_command({**base, "sub_font": "", "sub_font_size": 0})
        self.assertNotIn("--sub-font", cmd_default)
        self.assertNotIn("--sub-font-size", cmd_default)

    def test_app_config_defaults_include_sub_font(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import app as app_module

        with tempfile.TemporaryDirectory() as td:
            with patch.object(app_module, "CONFIG_PATH", Path(td) / "no_such_config.json"):
                cfg = app_module.load_app_config()
        self.assertEqual(cfg["sub_font"], "")
        self.assertEqual(cfg["sub_font_size"], 0)

    def test_gui_app_builds_with_font_controls(self) -> None:
        import sys
        from unittest.mock import MagicMock

        import app as app_module

        fake_tk = MagicMock()
        fake_ttk = MagicMock()
        fake_filedialog = MagicMock()
        fake_messagebox = MagicMock()
        fake_scrolledtext = MagicMock()
        # `from tkinter import ttk` resolves via attribute access on the
        # parent module, so the submodules must hang off fake_tk too.
        fake_tk.ttk = fake_ttk
        fake_tk.filedialog = fake_filedialog
        fake_tk.messagebox = fake_messagebox
        fake_tk.scrolledtext = fake_scrolledtext
        modules = {
            "tkinter": fake_tk,
            "tkinter.filedialog": fake_filedialog,
            "tkinter.messagebox": fake_messagebox,
            "tkinter.scrolledtext": fake_scrolledtext,
            "tkinter.ttk": fake_ttk,
        }
        with unittest.mock.patch.dict(sys.modules, modules):
            app_module.run_gui_app()

        self.assertTrue(fake_tk.Tk.called)
        button_texts = [str(c.kwargs.get("text", "")) for c in fake_ttk.Button.call_args_list]
        self.assertIn("Chọn .ttf...", button_texts)
        size_values = [c.kwargs.get("values") for c in fake_ttk.Combobox.call_args_list]
        self.assertTrue(any(v and "Tự động" in v for v in size_values))
        self.assertTrue(fake_tk.Tk.return_value.mainloop.called)

    def test_dual_aspect_ratio_pipeline_both_outputs(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import graph.broll_director as bd

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "dual_run"
            fake_script = {
                "title": "Dual Test",
                "broll_search_queries": ["ocean 4k"],
                "sections": [{"section_index": 1, "title": "S1", "narration_vn": "Xin chào.", "broll_query_en": "ocean"}],
            }
            fake_wav = run_dir / "voiceover_studio.wav"
            run_dir.mkdir(parents=True, exist_ok=True)
            fake_wav.write_bytes(b"RIFF" + b"\x00" * 12000)

            assembled_calls = []
            rendered_calls = []

            def fake_assemble(**kwargs):
                assembled_calls.append((kwargs["aspect_ratio"], kwargs["merged_filename"], kwargs["cuts_dirname"]))
                p = run_dir / kwargs["merged_filename"]
                p.write_bytes(b"\x00" * 1024)
                return p

            def fake_render(**kwargs):
                rendered_calls.append((kwargs["aspect_ratio"], kwargs["output_filename"], kwargs["ass_filename"]))
                p = run_dir / kwargs["output_filename"]
                p.write_bytes(b"\x00" * 1024)
                return p

            with patch.object(bd, "generate_broll_script", return_value=fake_script) as m_scr, \
                 patch.object(bd, "synthesize_broll_narration", return_value=(fake_wav, [(0.0, 2.0)], 2.0)) as m_tts, \
                 patch.object(bd, "fetch_broll_footage", return_value=[run_dir / "src.mp4"]) as m_ft, \
                 patch.object(bd, "assemble_broll_video", side_effect=fake_assemble), \
                 patch.object(bd, "render_final_master_video", side_effect=fake_render):
                manifest = bd.run_broll_pipeline(
                    topic="Dual Test",
                    duration_mins=1.0,
                    aspect_ratio="both",
                    sub_style="tiktok_white",
                    output_dir=str(run_dir),
                )

            self.assertEqual(m_scr.call_count, 1)
            self.assertEqual(m_tts.call_count, 1)
            self.assertEqual(m_ft.call_count, 1)
            self.assertEqual(assembled_calls, [
                ("9:16", "raw_visual_merged.mp4", "cuts"),
                ("16:9", "raw_visual_merged_16x9.mp4", "cuts_16x9"),
            ])
            self.assertEqual(rendered_calls, [
                ("9:16", "final_master.mp4", "subtitles.ass"),
                ("16:9", "final_master_16x9.mp4", "subtitles_16x9.ass"),
            ])
            self.assertIn("9:16", manifest["outputs_by_ratio"])
            self.assertIn("16:9", manifest["outputs_by_ratio"])

    def test_smart_crop_tracks_offcenter_subject(self) -> None:
        import subprocess
        import tempfile
        from pathlib import Path
        from graph.broll_director import _find_smart_crop_x_ratio, _get_ffmpeg_bin

        ff = _get_ffmpeg_bin()
        with tempfile.TemporaryDirectory() as td:
            # Video 16:9 (320x180) nền tối trống bên trái/giữa, chủ thể chuyển động sáng nằm hẳn bên phải (x > 220)
            src = Path(td) / "right_subject.mp4"
            subprocess.run(
                [ff, "-y", "-f", "lavfi", "-i",
                 "color=c=#181818:s=320x180:d=1.5:r=10,geq=lum='if(gt(X,220)*gt(Y,40)*lt(Y,140),160+60*sin(X/2+T*10),20)'",
                 "-pix_fmt", "yuv420p", str(src)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )
            rx = _find_smart_crop_x_ratio(src, 0.0, 1.5, 1080, 1920, scorer=None)
            self.assertGreaterEqual(rx, 0.75)

    def test_compress_video_to_target_mb_skips_if_already_small(self) -> None:
        import tempfile
        from pathlib import Path
        from graph.broll_director import compress_video_to_target_mb

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "small.mp4"
            p.write_bytes(b"\x00" * 50_000)
            out = compress_video_to_target_mb(p, target_mb=20.0)
            self.assertEqual(out, p)
            self.assertEqual(p.stat().st_size, 50_000)


if __name__ == "__main__":
    unittest.main()
