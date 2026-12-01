<div align="center">

**🌐 언어 / Language:**
[🇻🇳 Tiếng Việt](README.md) · [🇺🇸 English](README.en.md) · [🇨🇳 简体中文](README.zh.md) · [🇯🇵 日本語](README.ja.md) · [🇰🇷 한국어](README.ko.md)

# 🎬 wav2video
### 코드 기반 다큐멘터리 영상 스튜디오 (9:16 & 16:9)
**콘텐츠 크리에이터를 위한 순수 Python 다큐멘터리 & 시네마틱 B-Roll 자동 제작 엔진**

<p><b>주제, JSON 스크립트 또는 책(<code>.epub</code>/<code>.pdf</code>) 한 권만으로 완성형 다큐멘터리 영상을 제작합니다.<br/>
2단계 아웃라인 확장 대본 · 피사체 추적 9:16 스마트 크롭 · 오프라인 F5-TTS 보이스 클론 · -14 LUFS 사운드 믹싱 · 20 MB 이하 자동 압축.</b></p>

</div>

---

## 🏛️ 핵심 기능

* 🎬 **문장 단위 TTS 타이밍 컷 편집 (2.5~4초)**: 실제 문장 경계에 맞춰 컷을 전환하며, **Outline → Expand + 분량 가드**로 **1~15분** 길이의 영상을 안정적으로 생성합니다.
* 🎯 **피사체 추적 9:16 스마트 크롭**: 엣지·모션·로컬 CLIP 점수를 결합해 `16:9` 가로 영상을 `9:16` 세로로 자를 때 피사체가 잘리지 않도록 자동 추적하고, 어둡거나 흔들리거나 자막/워터마크/중복이 있는 컷을 걸러냅니다.
* 📱💻 **모바일 & 노트북 동시 출력 (`--dual`) 및 `<= 20 MB` 자동 압축**: 한 번의 실행으로 **모바일 (`9:16`)** 과 **노트북/유튜브 (`16:9`)** 버전을 모두 생성하고 2-pass H.264로 20 MB 이하로 압축합니다. 임시 파일은 자동 정리되고 최종 영상, `broll_script.json`, `post_info.txt`만 남습니다.
* 🎚️ **방송 표준 오디오 (`-14 LUFS`)**: 오프라인 F5-TTS 보이스 클론(`--voice clone`) 및 Edge-TTS 보이스 프로필과 자동 BGM 덕킹을 지원합니다.

---

## 🚀 빠른 시작

```bash
git clone https://github.com/dungna13/wav2video.git
cd wav2video
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env             # GEMINI_API_KEY 입력
```

### CLI 또는 데스크톱 GUI (`app.py`) 실행:
```bash
# GUI 실행
python app.py

# 5분 분량 모바일(9:16) + 노트북(16:9) 동시 생성 (<= 20 MB 자동 압축)
./run.sh --broll "Quetzalcoatlus and the Mastery of the Skies" --duration 5 --voice vanthanhthu --sub-style tiktok_white --dual
```

---

## 🤝 라이선스

**MIT License**에 따라 배포됩니다 ([LICENSE](LICENSE)).
