# local-pronunce

Local English pronunciation validator. **100% offline, open source, MIT-licensed.**

Record yourself reading a phrase or a single word, and the app returns:

- a **0-100 score** (word accuracy + phoneme edit distance),
- **per-word IPA** (expected vs detected),
- a list of **notes** (`omitiste: ʃ`, `añadiste: ə`, `sustituciones: æ → ɛ` ...),
- an **audio guide** (espeak-ng TTS) of the reference pronunciation,
- the **transcript** of what Whisper heard you say.

> Works with a single word too: `hello`, `world`, `squirrel`, `anesthesia`, etc.

---

## Architecture

```
┌──────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Mic (web)   │───▶│  preprocess.py   │───▶│  backends/*     │──▶ phonemes
└──────────────┘    │  denoise+VAD     │    │  Allosaurus     │    (IPA stream)
                    └──────────────────┘    │  OR wav2vec2    │
┌──────────────┐    ┌──────────────────┐    └─────────────────┘
│  target text │───▶│  expected.py     │───▶ CMUDict → espeak-ng ──▶ expected phonemes
└──────────────┘    └──────────────────┘                              (per word)
                              │
                              ▼
                       aligner.py + scorer.py
                              │
                              ▼
                       FastAPI  ──▶  web UI  (HTML/JS)
```

| Component | Open-source package |
|---|---|
| ASR (transcript + word timestamps) | `faster-whisper` (Whisper `base.en`/`small.en`) |
| Phoneme recognition CPU | `allosaurus` (universal IPA model) |
| Phoneme recognition GPU | `facebook/wav2vec2-lv-60-espeak-cv-ft` (HF transformers) |
| Expected phonemes | `cmudict` (134k words) + `espeak-ng` (fallback) |
| Reference TTS | `espeak-ng -v en-us` |
| Score | `difflib` + edit distance |
| UI | FastAPI + vanilla HTML/JS |

## Backends

| Backend | Hardware | Install | Notes |
|---|---|---|---|
| `allosaurus` | CPU only | `-r requirements-cpu.txt` | Lightweight (~250MB). Use the `eng2102` model for English. |
| `wav2vec2` | GPU (NVIDIA) or CPU | `-r requirements-gpu.txt` | **Recommended on GPU.** State-of-the-art for English. |

The same codebase runs both. Just switch the dropdown in the UI. The web app
auto-recommends `wav2vec2` when CUDA is available, and `allosaurus` otherwise.

### Which laptop should I use?

- **RTX 5060 (8GB VRAM):** Install GPU requirements and use `wav2vec2`. The
  facebook/wav2vec2-lv-60-espeak-cv-ft model fits in ~600MB VRAM and runs
  in <100ms per second of audio.
- **Intel Ultra 7 (no GPU):** Install CPU requirements and use `allosaurus`
  with the English-only `eng2102` model. Set the env var or run the helper
  to download it.

## Quality tuning

### Allosaurus

The default config (`lang_id='eng'`, `emit=1.0`, model `latest`) already
uses the English phone inventory. For best English accuracy, download and
use the **English-only** `eng2102` model:

```bash
python scripts/download_allosaurus.py eng2102
export PRONUNCE_ALLOSAURUS_MODEL=eng2102
bash scripts/run_web.sh
```

Models available (per [Allosaurus v1.0 README](https://github.com/xinjli/allosaurus#model)):

| Model | Lang | Auto-download | Notes |
|---|---|---|---|
| `latest` (alias for `uni2005`) | universal | yes | Default. 230-phone IPA inventory. |
| `eng2102` | English | **no** — must run `download_allosaurus.py eng2102` | English-only, much more accurate for English. |

Note on the `emit` parameter (counter-intuitive from Allosaurus docs):
- `emit = 1.0` — default, emits the most phones
- `emit > 1.0` — emits even more phones
- `emit < 1.0` — emits fewer phones

### wav2vec2

```bash
# Force CPU (otherwise auto-detects CUDA)
export PRONUNCE_WAV2VEC2_DEVICE=cpu

# Use a larger model (more accurate but slower)
export PRONUNCE_WAV2VEC2_MODEL=facebook/wav2vec2-xlsr-53-espeak-cv-ft
```

## Quick start

### 1. System dependencies

```bash
sudo apt-get update
sudo apt-get install -y espeak-ng ffmpeg python3-pip
```

### 2. Python environment

```bash
cd local-pronunce
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Then **choose one** of the two backends:

**Laptop sin GPU (CPU, Allosaurus):**
```bash
pip install -r requirements-cpu.txt
```

**Laptop con RTX 5060 (GPU, wav2vec2):**
```bash
pip install -r requirements-gpu.txt
```

### 3. Download CMUDict (optional but recommended)

```bash
python3 scripts/download_models.py
```

You can skip this step — the app will fall back to espeak-ng for any word.

### 4. Run

```bash
bash scripts/run_web.sh
# abre http://localhost:8000
```

## Configuration (env vars)

| Var | Default | Notes |
|---|---|---|
| `PRONUNCE_HOST` | `127.0.0.1` | Bind address |
| `PRONUNCE_PORT` | `8000` | Port |
| `PRONUNCE_WHISPER_MODEL` | `base.en` | Use `small.en` for higher accuracy, `tiny.en` for speed |
| `PRONUNCE_WHISPER_DEVICE` | `auto` | `cpu` or `cuda` |
| `PRONUNCE_WHISPER_COMPUTE` | `auto` | `int8`, `float16`, `float32` |
| `PRONUNCE_WAV2VEC2_MODEL` | `facebook/wav2vec2-lv-60-espeak-cv-ft` | any espeak-cv-ft variant |
| `PRONUNCE_ESPEAK_VOICE` | `en-us` | `en-us`, `en-gb`, `en`, etc. |
| `PRONUNCE_DATA_DIR` | `data` | where CMUDict and preprocessed audio live |

## API

- `GET /` — UI
- `GET /api/backends` — list installed backends + CUDA/espeak status
- `GET /api/reference?text=...&voice=en-us` — WAV audio of the reference pronunciation
- `POST /api/practice` — multipart: `audio` (wav/webm/ogg), `text`, `backend`, `denoise`

Example with curl (using a pre-recorded WAV):

```bash
curl -F "audio=@sample.wav" \
     -F "text=She sells seashells by the seashore" \
     -F "backend=allosaurus" \
     http://localhost:8000/api/practice | jq
```

## Tests

```bash
bash scripts/run_tests.sh
```

Tests cover: ARPAbet→IPA conversion, expected-phoneme lookup, alignment+scoring, audio preprocessing, FastAPI smoke tests.

## Project layout

```
local-pronunce/
├── app/
│   ├── config.py            # settings + backend availability
│   ├── asr.py               # faster-whisper wrapper
│   ├── preprocess.py        # denoise, VAD, resample
│   ├── guide.py             # espeak-ng TTS + IPA phrase
│   ├── aligner.py           # expected ↔ detected mapping
│   ├── scorer.py            # 0-100 score + notes
│   ├── pipeline.py          # end-to-end orchestrator
│   ├── phonemes/
│   │   ├── ipa.py           # ARPAbet↔IPA, splitting, normalization
│   │   └── expected.py      # CMUDict + espeak-ng fallback
│   └── backends/
│       ├── base.py          # PhonemeBackend interface
│       ├── allosaurus_b.py  # CPU backend
│       ├── wav2vec2_b.py    # GPU/CPU backend
│       └── factory.py
├── web/
│   ├── main.py              # FastAPI app
│   ├── templates/index.html
│   └── static/{app.js,style.css}
├── data/                    # cmudict.dict (downloaded)
├── scripts/
│   ├── download_models.py
│   ├── run_web.sh
│   └── run_tests.sh
├── tests/
├── requirements.txt
├── requirements-cpu.txt
├── requirements-gpu.txt
└── pyproject.toml
```

## License

MIT. Dependencies: Whisper (MIT), Allosaurus (Apache-2.0), wav2vec2 (CC-BY-4.0 via Facebook AI), espeak-ng (GPL-3 — runtime only, not linked), CMUDict (free for non-commercial; see `https://github.com/cmusphinx/cmudict`).

## Tips

- **First run downloads Whisper weights (~150MB for `base.en`)** — keep it cached.
- **CMUDict boosts accuracy dramatically** for the ~134k most common English words. Without it, espeak-ng is used everywhere and is slightly less accurate.
- For best results: speak in a quiet room, keep the mic 10-20cm away, and don't speak too fast.
- Compare the two backends with the same audio: Allosaurus is faster on CPU, wav2vec2 is more accurate on GPU.
