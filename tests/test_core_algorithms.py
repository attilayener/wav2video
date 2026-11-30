import unittest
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
    _plan_speech_cadence_shots,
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


if __name__ == "__main__":
    unittest.main()
