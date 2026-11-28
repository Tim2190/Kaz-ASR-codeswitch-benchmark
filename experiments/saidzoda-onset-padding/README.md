# Experiment: does Saidzoda lose the clip onset?

**Status:** running — results pending.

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

Pending.
