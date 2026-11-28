# Statistical Analysis

This note complements [`ANALYSIS.md`](ANALYSIS.md) with significance testing and
error-type profiling. It asks not just *which system is better*, but *how much of
the ranking is statistically real* given only 31 clips, and *what kind* of errors
each system makes. Reproduce with `python scripts/significance.py` (bootstrap
seed = 42).

## 1. How reliable are the numbers? (Bootstrap confidence intervals)

With only 31 clips, a single WER number can be misleading. To quantify the
uncertainty, the 31 clips were **resampled with replacement 10,000 times**
(bootstrap); each resample yields a mean WER, and the middle 95% of those means
is the confidence interval (CI).

| System | WER | 95% CI |
|---|---:|---|
| Fine-tuned Kazakh Whisper | 11.9% | [8.4, 15.6] |
| Saidzoda STT 1.5B Central Asia | 13.9% | [10.0, 18.2] |
| Yandex SpeechKit | 17.1% | [11.4, 23.8] |
| Gemini 2.5 Flash | 29.5% | [23.1, 36.2] |
| Base Whisper large-v3 | 42.5% | [36.1, 49.6] |
| Google Cloud STT | 64.9% | [59.1, 70.5] |

The intervals are wide (±4–7 points) — the honest consequence of a 31-clip pilot.

**Which differences are statistically significant** (paired bootstrap; a
difference is significant when its 95% CI excludes zero):

| Pair | Δ WER | 95% CI | |
|---|---:|---|---|
| Fine-tuned vs Saidzoda | −2.0% | [−5.6, +1.9] | not significant |
| Fine-tuned vs Yandex | −5.3% | [−11.8, +0.6] | not significant |
| Saidzoda vs Yandex | −3.3% | [−8.5, +1.2] | not significant |
| every other pair (12) | | | significant |

So the systems fall into a statistically-grounded ordering: a top tier of
**{Fine-tuned, Saidzoda, Yandex}** that cannot be separated on this data, then
significant steps down to Gemini, Base Whisper, and Google. The useful takeaway
is not "the fine-tune wins" but **"two commercial APIs are statistically on par
with the dedicated open fine-tune, and clearly ahead of everything else."**

## 2. What kind of errors does each system make?

Aligning each hypothesis to its closer reference layer and counting edit
operations gives an error *profile* (share of substitutions / deletions /
insertions), plus an "orthographic-tic" count — substitutions that differ from
the reference by a Kazakh-specific letter only (і↔и, қ↔к …).

| System | subs | dels | ins | orthographic tic |
|---|---:|---:|---:|---:|
| Fine-tuned | 66% | 23% | 11% | 2% of subs |
| Saidzoda | 47% | 34% | **19%** | 3% |
| Yandex | 68% | 19% | 12% | **8% of subs** |
| Gemini | 79% | 19% | 3% | 5% |
| Base Whisper | 82% | 16% | 2% | 4% |
| Google Cloud STT | 44% | **55%** | 1% | 1% |

Three signatures stand out:
- **Google mostly *omits* words** — 55% of its errors are deletions (193
  deletions vs. 155 substitutions). It does not just mis-hear; it drops roughly
  half the content. Combined with its 100% failure on Russian insertions (see
  `ANALYSIS.md`), this is a distinctive failure mode, not generic noise.
- **Saidzoda has few substitutions but many deletions and insertions.** Most of
  its deletions sit at the *start* of a clip: it lost the opening words in 10 of
  31 clips (22 words in total, vs. 1–5 for the other strong systems; Google shows
  the same pattern with 27 words). Its insertions are largely hesitations written
  out literally ("ыыы", "ммм"). Both look like pipeline behaviour — for example
  voice-activity trimming of an abrupt clip onset — rather than recognition
  quality. This is a hypothesis; re-running with ~0.5 s of leading silence would
  test it.
- **Yandex has a systematic orthographic tic** — ~8% of its substitutions differ
  from the reference by a Kazakh-only letter (writing и/к for і/қ). Its *true*
  recognition quality is therefore marginally better than its 17.1% WER suggests.

## 3. Is difficulty shared across systems?

Per-clip WER correlations (Spearman) between systems are mostly **moderate
(0.17–0.64)** — difficulty is partly intrinsic to a clip and partly
system-specific. The one strong pair is **Saidzoda–Yandex (0.71)**: the two
commercial STT services struggle on the same clips. **Google correlates weakly
with the fine-tuned model (0.17)**: it fails on different clips than the strong
systems do. Gemini and Base Whisper correlate at 0.64 — the two "generalist"
models struggle in similar places.

The clips that are hard for *everyone* (highest mean WER) are the fast, mumbled,
heavily code-switched ones (`kzaudio_6`, `kzaudio_31`, `kzaudio_15`, `kzaudio_3`,
`kzaudio_16`).

## Reproduction & caveats

- `python scripts/significance.py` — bootstrap CIs, error profiles, correlation.
- Bootstrap: 10,000 resamples, seed = 42, paired design (same resampled clip
  indices across systems for pairwise tests).
- With n = 31, confidence intervals are inherently wide; results are a
  well-quantified *pilot*, not tight population estimates. Expanding the dataset
  would narrow every interval.
