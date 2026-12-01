<div align="center">

**🌐 言語 / Language:**
[🇻🇳 Tiếng Việt](README.md) · [🇺🇸 English](README.en.md) · [🇨🇳 简体中文](README.zh.md) · [🇯🇵 日本語](README.ja.md) · [🇰🇷 한국어](README.ko.md)

# 🎬 wav2video
### コード駆動型ドキュメンタリー映像スタジオ (9:16 & 16:9)
**クリエイター向けの純Python製ドキュメンタリー＆シネマティック B-Roll 自動生成エンジン**

<p><b>テーマ・JSONスクリプト・書籍（<code>.epub</code>/<code>.pdf</code>）から高品質なドキュメンタリー動画を自動制作。<br/>
2段階アウトライン展開脚本 · 被写体追従 9:16 スマートクロップ · オフライン F5-TTS ボイスクローン · -14 LUFS ミキシング · 20 MB 以下自動圧縮。</b></p>

</div>

---

## 🏛️ 主な特徴

* 🎬 **発話リズム同期カット（2.5〜4秒）**：TTS の文単位タイムスタンプに合わせてシーンを切り替え、**Outline → Expand + 文字数ガード**により **1〜15分** の長尺動画も安定生成。
* 🎯 **被写体追従 9:16 スマートクロップ**：エッジ密度・動き・ローカル CLIP スコアを組み合わせ、横長（`16:9`）素材から縦長（`9:16`）へ切り出す際も被写体を中央にキープ。暗い・静止・ピンボケ・黒帯・透かし・重複カットを自動除外。
* 📱💻 **スマホ＆PC 同時出力（`--dual`）＆ 20 MB 以下自動圧縮**：1回の実行で **スマホ縦型（`9:16`）** と **PC横型（`16:9`）** の両方を生成し、2-pass H.264 で 20 MB 以下に自動圧縮。中間ファイルを自動削除し、完成動画・`broll_script.json`・`post_info.txt` のみを残します。
* 🎚️ **放送基準オーディオ（`-14 LUFS`）**：オフライン F5-TTS クローン（`--voice clone`）および Edge-TTS スタイルに対応し、BGM オートダッキングを搭載。

---

## 🚀 クイックスタート

```bash
git clone https://github.com/dungna13/wav2video.git
cd wav2video
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env             # GEMINI_API_KEY を設定
```

### CLI または GUI（`app.py`）で実行：
```bash
# デスクトップ GUI を起動
python app.py

# スマホ版 (9:16) と PC版 (16:9) を同時に生成（20 MB 以下に自動圧縮）
./run.sh --broll "Quetzalcoatlus and the Mastery of the Skies" --duration 5 --voice vanthanhthu --sub-style tiktok_white --dual
```

---

## 🤝 ライセンス

**MIT License** の下で公開されています（[LICENSE](LICENSE)）。
