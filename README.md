# Kazakh Code-Switching ASR Benchmark

![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)
![Systems benchmarked: 6](https://img.shields.io/badge/systems-6-brightgreen.svg)
![Clips: 31](https://img.shields.io/badge/clips-31-informational.svg)
![Metrics: WER · CER · BERTScore](https://img.shields.io/badge/metrics-WER%20%C2%B7%20CER%20%C2%B7%20BERTScore-orange.svg)

A benchmark for evaluating commercial and open ASR services (OpenAI Whisper,
Google Speech-to-Text, Yandex SpeechKit, Hugging Face models, …) on **natural
Kazakh speech that code-switches with Russian** — the everyday Kazakh-Russian
mixing found in stand-up, interviews, and vlogs, not scripted read speech.

## Why this benchmark exists

Kazakh-Russian code-switching is essentially off the industry radar for speech:

- The closest methodological analogue, Perle AI's *"Benchmarking Commercial ASR
  Systems on Code-Switching Speech: Arabic, Persian, German"*, covers five
  providers across four language pairs — but **not** Kazakh-Russian.
- Gladia's 2026 industry survey of code-switching ASR does not mention the
  Kazakh-Russian pair at all.
- Existing Kazakh-Russian NLP resources (KazMMLU, Qorǵau, KazSAn-DRA, the
  kino.kz review corpus, MT corpora) are **text-only** — none target speech/ASR.
- Published Kazakh ASR baselines are read/clean-speech: base Whisper WER >40%
  (FLEURS) / >55% (KSC) without fine-tuning; a fine-tuned Whisper reaches
  WER 14.5% / CER 3.39%; wav2vec2.0 reaches WER 8.7% / CER 2.8%.

This benchmark measures how those systems hold up on **spontaneous,
code-switched** Kazakh — the setting where they are actually used and where they
are expected to struggle most.

## What's in the dataset

| | |
|---|---|
| Clips | 31 |
| Total audio | ~3.7 min (clips ≤ 20 s) |
| Sources | 2 YouTube channels (Qazaq StandUp; Dinara Satzhan), CC BY |
| Reference layers | 2 per clip (verbatim + normalized) |

Each clip in [`metadata.csv`](metadata.csv) carries **two independent reference
transcripts** and a set of binary phenomenon flags:

| Flag | Clips | Meaning |
|---|---:|---|
| `has_contraction` | 20 | word forms reshaped by fast/connected speech |
| `has_barbarisms` | 11 | Russian lexical insertion where a native Kazakh word exists |
| `has_propers` | 5 | proper nouns present |
| `has_dialect_slang` | 0 | dialectal / slang lexis (none in the current set) |

The full annotation scheme — the verbatim vs normalized distinction, the
`[false_start]` / `[unclear]` tags, and the normalization rules — is documented
in [`annotation_methodology.md`](annotation_methodology.md). Read it before
interpreting the numbers; the two-layer design is the core idea.

### Why two reference layers

A gap between ASR output and a single reference can come from two very different
places: a genuine recognition error, or a system's tendency to auto-normalize
morphology (e.g. restoring a contracted form). Scoring against **both** the
verbatim layer (what was literally said) and the normalized layer (dictionary
word forms) — and reporting the better of the two as `wer_best` — separates
these. See methodology §6.

## Metrics

`evaluate.py` computes, per `(clip, service)`:

- **WER** vs verbatim, vs normalized, and `wer_best = min(...)`
- **CER** vs verbatim, vs normalized, and `cer_best` — reported because for an
  agglutinative language one wrong suffix inflates WER far more than CER
- **BERTScore F1** (optional, `--bertscore`) vs the normalized layer — a
  semantic metric that does not punish correct-but-differently-spelled output.
  Perle AI show WER overstates the quality gap ~3× versus semantic scoring.

Aggregates are reported both **macro** (mean of per-clip rates) and **micro**
(pooled edits ÷ pooled reference length), overall and **per phenomenon flag**,
so you can read e.g. WER on barbarism-bearing clips separately.

## Results

![Leaderboard: WER and CER per system](results/leaderboard.png)

Full 31-clip set (Google Colab, T4 GPU for the local models; commercial services
via API). Metrics are the `*_best` variant (better of the two reference layers),
with number normalization applied (`--normalize-numbers`); lower is better.
Regenerate the chart with `python scripts/plot_results.py`.

| Model | Type | WER | CER |
|---|---|---:|---:|
| `shyngys879/kazakh-whisper-large-v3-turbo` | fine-tuned (Kazakh), open | **11.9%** | **3.8%** |
| Saidzoda STT 1.5B Central Asia (`saidzoda-stt-1.5b-ca`) | regional commercial STT | 13.9% | 6.2% |
| Yandex SpeechKit (`kk-KZ`) | commercial STT | 17.1% | 6.5% |
| `gemini-2.5-flash` | commercial multimodal LLM | 29.5% | 12.5% |
| `openai/whisper-large-v3` | base, zero-shot | 42.5% | 13.0% |
| Google Cloud Speech-to-Text (`kk-KZ`) | commercial STT | 64.9% | 38.1% |

*(WER/CER are macro `wer_best`/`cer_best`; micro values are 12.1% / 4.0%,
14.0% / 6.1%, 16.6% / 6.3%, 28.2% / 11.8%, 41.9% / 12.9%, and 66.5% / 40.0%
respectively.)*

The top three are **statistically indistinguishable** on 31 clips (paired
bootstrap, see [`STATISTICAL-ANALYSIS.md`](STATISTICAL-ANALYSIS.md)); every gap
below them is significant.

### By phenomenon

Breaking WER down over the annotation flags is the whole point of the benchmark —
it shows *where* recognition degrades. WER (macro `wer_best`) per subset:

| Subset | n | Fine-tuned Kazakh | Saidzoda | Yandex | Gemini 2.5 Flash | Base Whisper | Google STT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All** | 31 | **11.9%** | **13.9%** | **17.1%** | **29.5%** | **42.5%** | **64.9%** |
| with Russian barbarisms | 11 | 18.2% | 17.8% | 17.7% | 37.5% | 47.5% | 71.2% |
| without barbarisms | 20 | 8.4% | 11.7% | 16.8% | 25.0% | 39.8% | 61.4% |
| with contractions | 20 | 13.8% | 14.1% | 15.9% | 31.7% | 44.1% | 70.0% |
| without contractions | 11 | 8.5% | 13.5% | 19.4% | 25.3% | 39.8% | 55.5% |
| with proper nouns* | 5 | 9.2% | 11.4% | 24.1% | 26.6% | 48.9% | 64.5% |

\* small subset (n=5) — directional only.

Takeaways:

- **Commercial services span the entire quality range.** The single biggest
  finding: commercial STT products sit at opposite ends. The regional Saidzoda
  model (13.9% WER) and Yandex SpeechKit (17.1%) are close to the dedicated
  fine-tune and genuinely usable, while Google Cloud STT is last at 64.9% / 38.1%,
  worse than zero-shot Whisper. "Commercial STT" says nothing about Kazakh
  quality; the specific vendor is everything.
- **Barbarisms raise error for every system; only Yandex shrugs them off.**
  Russian insertions push WER up across the board — Gemini 25.0% → 37.5%, base
  Whisper 39.8% → 47.5%, Google 61.4% → 71.2%, Saidzoda 11.7% → 17.8%, and even
  the otherwise-dominant fine-tuned model 8.4% → 18.2% (×2.2 — its single biggest
  weakness). Yandex is the lone exception, barely moving (16.8% → 17.7%, ×1.1).
  On barbarism clips the three leaders are level (17.7–18.2%). A word-level check
  confirms the errors land on the Russian insertions themselves rather than the
  surrounding Kazakh (Google mis-recognizes **100%** of them), with per-system
  nuances — full breakdown in [`ANALYSIS.md`](ANALYSIS.md). Caveat: only 11 clips
  carry a barbarism, so treat the exact deltas as directional.
- **Three-way tie at the top.** The open fine-tune leads on average (11.9% WER),
  but Saidzoda (13.9%) and Yandex (17.1%) are not statistically distinguishable
  from it on 31 clips — whereas a general LLM (Gemini, 29.5%) and Google STT are
  far back. The base-Whisper / fine-tuned figures track published Kazakh
  baselines (base >40% WER; fine-tuned ≈14.5% WER / 3.39% CER), a sanity check
  on the harness.
- **Same base model, three outcomes.** Saidzoda's model is built on Whisper
  large-v3, the same base as the zero-shot entry and the open fine-tune. On this
  data: 42.5% zero-shot → 13.9% (Saidzoda) / 11.9% (open fine-tune). Kazakh
  adaptation, not architecture, is what moves the number. Saidzoda reports 7.74%
  WER on Kazakh FLEURS (read speech); spontaneous code-switched speech nearly
  doubles that.
- **Saidzoda's error signature: lost clip openings and transcribed hesitations.**
  It drops the opening words of a clip far more often than the other strong
  systems (22 words across 10 clips, vs. 1–5 for the others; Google shows the
  same pattern) — worth ~4 WER points. It also writes hesitations
  literally ("ыыы", "ммм"), which shows up as insertions (19% of its errors). Both
  look like pipeline behaviour (e.g. voice-activity trimming of the clip onset)
  rather than recognition quality; this is a hypothesis, not yet tested.
- **Google STT hallucinates.** Its 3×-everyone-else CER reflects whole-word
  substitutions and inventions ("мышеловки", "институционалды", "567"), not mere
  mis-inflection — a purpose-built speech API being the worst option here.
- **The two reference layers earn their keep.** The fine-tuned model scores
  19.8% WER against the *verbatim* layer but 11.9% against the *normalized* one —
  a 7.9-point gap that is auto-normalization of morphology, not recognition
  error. Base Whisper's gap is only 4.6 points (47.6% → 43.0%): it normalizes
  less. Scoring against one reference would have conflated these.
- **WER vs CER gap** illustrates the agglutinative-language point: base Whisper's
  42.5% WER but 13.0% CER means many "wrong" words are off by only a suffix or a
  letter. CER (and BERTScore) are the fairer lens for Kazakh.
- **Number formatting is normalized.** Whisper-family models emit digits ("5, 6,
  7", "40 минут") where the references spell them out ("бес алты жеті", "қырық
  минут"). The reported numbers apply `--normalize-numbers`, which spells digits
  as Kazakh words before scoring; without it, base Whisper's WER/CER would read
  44.9% / 14.2% — the extra ~1.4 points being formatting, not misrecognition.

**Deeper analyses:**
- [`ANALYSIS.md`](ANALYSIS.md) — literal vs normalized transcription style,
  word-level error localization on code-switching, and the annotation
  quality-control audit.
- [`STATISTICAL-ANALYSIS.md`](STATISTICAL-ANALYSIS.md) — bootstrap significance
  testing (which ranking gaps are real), error-type profiles, and per-clip
  difficulty correlation.

**Additional experiments:**
- [`experiments/saidzoda-onset-padding/`](experiments/saidzoda-onset-padding/) —
  Saidzoda drops opening words on tightly cut clips. Prepending 0.5 s of silence
  recovers most of them (22 → 8 lost words) and lowers its WER from 13.9% to
  11.8%, level with the best system; the gain is borderline (not significant on
  31 clips). A what-if result: the main ranking above keeps the unpadded run,
  because all systems there received identical audio.

Six systems are covered. OpenAI's audio API is the main one not yet run — its
runner is ready in `runners/`, it just needs a key.

## Repository layout

```
metadata.csv                 # 31 clips: 2 reference layers + flags + source links
annotation_methodology.md    # annotation scheme (read this first)
audio/                       # 31 WAV clips (see "Audio format" note below)
evaluate.py                  # scorer: predictions -> WER/CER/(BERTScore) + summary
benchmark/                   # scoring library (normalize, numbers, metrics, aggregation)
runners/                     # one script per ASR provider -> predictions_<svc>.jsonl
scripts/                     # leaderboard chart, word-level & statistical analysis
results/                     # predictions, score tables, and the leaderboard chart
requirements.txt             # core scoring deps
requirements-runners.txt     # per-provider runner deps
```

## Quickstart

The workflow is two steps: **run a provider** to get transcripts, then **score**
them. The scorer is model-agnostic — if you already have transcripts from any
system, you can skip straight to scoring.

### 1. Score existing predictions

```bash
pip install -r requirements.txt

python evaluate.py --predictions results/predictions_myservice.jsonl --normalize-numbers
```

`--normalize-numbers` spells out digits as Kazakh words before scoring (so "40"
isn't penalized against "қырық"); it's recommended for a fair cross-service
comparison and is what the published results use.

A predictions file is one hypothesis per clip, as JSONL:

```json
{"audio_id": "kzaudio_1", "raw_output": "біз өзімізге ..."}
```

or a CSV with `audio_id,raw_output` columns. Pass several files at once to build
a leaderboard. Outputs land in `results/`: `scores_<service>.csv` (per clip) and
`summary.csv` (aggregates, overall + per flag).

### 2. Run an ASR provider

```bash
pip install -r requirements-runners.txt   # or just the SDK you need

# OpenAI audio API
export OPENAI_API_KEY=sk-...
python runners/run_openai_whisper.py --model whisper-1

# Google Cloud Speech-to-Text
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
python runners/run_google_stt.py --language kk-KZ

# Gemini (LLM-based, uses a plain Gemini API key)
export GEMINI_API_KEY=...
python runners/run_gemini.py --model gemini-2.5-flash   # --rpm 5 throttle for free tier

# Yandex SpeechKit
export YANDEX_API_KEY=...  YANDEX_FOLDER_ID=...
python runners/run_yandex_stt.py --language kk-KZ

# Saidzoda AI Lab (Central Asia STT)
export SAIDZODA_API_KEY=sz_...
python runners/run_saidzoda.py --lang kk

# Local Whisper (CPU/GPU, no API key)
python runners/run_whisper_local.py --model large-v3 --device cpu

# Any Hugging Face ASR model, incl. the fine-tuned Kazakh Whisper
python runners/run_hf_transformers.py --model shyngys879/kazakh-whisper-large-v3-turbo
```

Each runner writes `results/predictions_<service>.jsonl`. Then score everything:

```bash
python evaluate.py --predictions results/predictions_*.jsonl --normalize-numbers
```

Add `--bertscore` to also compute the semantic metric (pulls a large
multilingual model; needs `bert-score` + network).

Use `--limit N` on any runner for a quick smoke test on the first N clips.

## Notes and limitations

- **Audio format.** The distributed clips in `audio/` are **48 kHz stereo**
  16-bit PCM (as documented in `annotation_methodology.md` §6). The runners
  resample to 16 kHz mono on the fly — the input format most ASR systems
  expect — so no manual conversion is needed; `runners/prep_audio.py` can also
  write a canonical 16 kHz mono copy to `audio_16k/` if you want one on disk.
- **Small set.** 31 clips is enough for a directional comparison, not for tight
  confidence intervals — treat differences between close services with caution.
- **`has_dialect_slang` is empty.** The flag is defined in the methodology but
  no current clip triggers it.
- **Number/formatting normalization** is intentionally minimal: a system that
  emits digits ("5") where the reference spells them out ("бес") is penalized.
  This is a known WER artifact; BERTScore is less sensitive to it.

## Author & Contributions

Created and maintained by **Timur Seidalin**.

- **Dataset & annotation** — sourced and segmented the audio; designed and
  applied the two-layer (verbatim / normalized) transcription scheme and the
  phenomenon flags; authored the annotation methodology and ran the
  quality-control audit.
- **Benchmark design** — defined the evaluation protocol (dual-reference WER/CER,
  per-phenomenon breakdown, number normalization) and the analyses in
  `ANALYSIS.md`.
- **Engineering** — scoring harness, provider runners and reproducibility
  tooling, built with AI-assisted coding to my specification and under my
  review.

License: MIT.

## License & attribution

Code and annotations: see [`LICENSE`](LICENSE). Source audio is derived from
CC BY YouTube material; the originating channel and title for every clip are
recorded in the `audio_source_link` column of `metadata.csv` for attribution.
