# Experiment: does Saidzoda lose the clip onset?

**Status:** done (2026-11-28). Hypothesis partly confirmed.

## Hypothesis

In the main benchmark, Saidzoda STT 1.5B Central Asia (`saidzoda-stt-1.5b-ca`)
dropped the opening words of 10 of 31 clips (22 words, ~4 WER points), far more
than the other strong systems (1–5 words). The benchmark clips start abruptly,
with speech from the first frame. If the service trims the start of the audio
(for example with voice-activity detection), those first words would be lost
before recognition even happens.

**Prediction:** prepending silence gives the service room to "find" the speech
onset, so the lost opening words come back and WER drops.

## Design

One variable changed, everything else identical to the main run:

| | Main run | This experiment |
|---|---|---|
| Audio | clip as-is (16 kHz mono WAV) | **0.5 s of silence prepended** |
| Model / language | `saidzoda-stt-1.5b-ca` / `kk` | same |
| References / scoring | `metadata.csv`, `evaluate.py --normalize-numbers` | same |

Measured: WER/CER versus the main run, and the number of opening words lost.

## Reproduce

```bash
export SAIDZODA_API_KEY=sz_...
python runners/run_saidzoda.py --pad-start 0.5 \
    --service-name saidzoda_stt_pad500 \
    --results-dir experiments/saidzoda-onset-padding/results
python evaluate.py --normalize-numbers \
    --predictions results/predictions_saidzoda_stt.jsonl \
                  experiments/saidzoda-onset-padding/results/predictions_saidzoda_stt_pad500.jsonl \
    --outdir experiments/saidzoda-onset-padding/results
```

The main benchmark results in `results/` are not modified by this experiment.

## Results

| | Main run | +0.5 s silence |
|---|---:|---:|
| WER (macro `wer_best`) | 13.9% | **11.8%** |
| CER (macro `cer_best`) | 6.2% | **4.3%** |
| Opening words lost | 22 words in 10 clips | 8 words in 7 clips |
| Clips better / worse / unchanged | | 8 / 3 / 20 |

- **Onset loss shrinks by about two thirds** (22 → 8 words). Clips that
  recovered their opening include `kzaudio_15` («ерік сен …»: 29% → 14% WER),
  `kzaudio_23` (29% → 12%) and `kzaudio_6` (55% → 35%).
- **WER drops by 2.0 points**, to 11.8% — numerically level with the best
  system in the main benchmark (open fine-tuned Whisper, 11.9%).
- **The improvement is borderline, not statistically significant** on 31 clips:
  paired bootstrap Δ = −2.0%, 95% CI [−4.4, +0.1] (10,000 resamples, seed 42).
- Three clips got worse (`kzaudio_4` 0 → 6%, `kzaudio_8` 8 → 15%,
  `kzaudio_18` 0 → 11%), with changes in the middle of the sentence, not at the
  start.

## Where the padded run would sit among all systems

The other systems' numbers are from the main benchmark (unpadded audio). This
is a *what-if* placement, not a new official ranking — see the caveat below.

| System | WER | CER |
|---|---:|---:|
| **Saidzoda + 0.5 s silence (this experiment)** | **11.8%** | 4.3% |
| Fine-tuned Kazakh Whisper (open) | 11.9% | **3.8%** |
| Saidzoda, main run | 13.9% | 6.2% |
| Yandex SpeechKit | 17.1% | 6.5% |
| Gemini 2.5 Flash | 29.5% | 12.5% |
| Whisper large-v3 (zero-shot) | 42.5% | 13.0% |
| Google Cloud STT | 64.9% | 38.1% |

Paired bootstrap of the padded run against each system (10,000 resamples,
seed 42; 95% CI for the WER difference):

| Padded Saidzoda vs | Δ WER | 95% CI | |
|---|---:|---|---|
| Fine-tuned Kazakh Whisper | −0.1% | [−3.8, +3.5] | not significant (tie) |
| Saidzoda, main run | −2.0% | [−4.4, +0.1] | not significant |
| Yandex SpeechKit | −5.3% | [−11.1, −0.3] | significant (barely) |
| Gemini, Base Whisper, Google | −17.6 … −53.0% | | significant |

By phenomenon (WER), padded run vs the main-run leaders:

| Subset | n | Saidzoda + pad | Saidzoda main | Fine-tuned | Yandex |
|---|---:|---:|---:|---:|---:|
| All | 31 | 11.8% | 13.9% | 11.9% | 17.1% |
| with Russian barbarisms | 11 | **15.3%** | 17.8% | 18.2% | 17.7% |
| without barbarisms | 20 | 9.9% | 11.7% | 8.4% | 16.8% |
| with contractions | 20 | 12.4% | 14.1% | 13.8% | 15.9% |
| without contractions | 11 | 10.8% | 13.5% | 8.5% | 19.4% |
| with proper nouns* | 5 | 10.7% | 11.4% | 9.2% | 24.1% |

\* n = 5, directional only.

With padding, Saidzoda ties the open fine-tune overall and has the lowest WER of
any system on the Russian-insertion clips (15.3%). Against Yandex the gap
becomes significant, but only just — the CI ends at −0.3.

**Caveat — why this is not the official ranking.** Every system in the main
benchmark received identical, unpadded audio; only Saidzoda was re-run with
padding. A fair "padded" leaderboard would re-run all systems on padded audio
(padding may help or hurt the others too). Until then, the main benchmark keeps
Saidzoda at 13.9%.

## Interpretation

The pattern fits the hypothesis: when speech starts at the very first frame,
the service's pipeline tends to clip it, and a short lead-in of silence lets most
of those words through. Padding does not remove the effect entirely (7 clips
still lose something at the start).

What this experiment cannot tell apart: whether the three clips that got worse
reflect the padding or ordinary run-to-run variation of the service. Repeating
the *unpadded* run would measure that variation and show how much of the 2-point
gain is noise.

## Practical takeaway

For anyone calling this API on short, tightly cut audio: prepend ~0.5 s of
silence. On this data it costs nothing and recovers most of the lost opening
words. The main benchmark keeps the unpadded result (13.9%), because every
system there received the same unpadded audio.
