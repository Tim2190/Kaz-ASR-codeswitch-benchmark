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
