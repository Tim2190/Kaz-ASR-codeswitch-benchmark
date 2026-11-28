#!/usr/bin/env python3
"""Transcribe the benchmark clips with Saidzoda AI Lab's STT API.

Model: ``saidzoda-stt-1.5b-ca`` ("STT 1.5B Central Asia"), a Whisper large-v3
derivative for Tajik, Kazakh, Uzbek and Kyrgyz.

    pip install requests soundfile scipy numpy
    export SAIDZODA_API_KEY=sz_...
    python runners/run_saidzoda.py --limit 1      # smoke test: checks the key and the language code
    python runners/run_saidzoda.py                # full run

API (https://api.ai.saidzoda.com/developers): ``POST /api/v1/stt``, multipart
fields ``audio`` / ``model`` / ``lang``, ``Authorization: Bearer <key>``; the
transcript is in the ``text`` field of the JSON response. The Kazakh language
code is not documented — ``kk`` is assumed; override with ``--lang``.

Like the other API runners this one is resumable: it saves after every clip and
skips clips that already have a transcript. Service name: ``saidzoda_stt``.
"""

import argparse
import io
import os
import sys
import time

from common import (
    add_common_args, iter_clips, write_predictions, read_predictions_map,
    load_audio_16k_mono, pcm16_wav_bytes,
)

ENDPOINT = "https://api.ai.saidzoda.com/api/v1/stt"

# Errors worth retrying: rate limit, worker cold start, worker failure/timeout.
RETRYABLE = {429, 502, 503, 504}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--model", default="saidzoda-stt-1.5b-ca")
    ap.add_argument("--lang", default="kk", help="Language code sent as 'lang'.")
    ap.add_argument("--service-name", default="saidzoda_stt")
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=1.1,
                    help="Pause between calls (free keys allow 60 calls/min).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Re-transcribe every clip, ignoring any saved output.")
    ap.add_argument("--pad-start", type=float, default=0.0,
                    help="Seconds of silence prepended to each clip (0 = off). "
                         "Used by experiments/saidzoda-onset-padding.")
    args = ap.parse_args()

    api_key = os.environ.get("SAIDZODA_API_KEY")
    if not api_key:
        sys.exit("SAIDZODA_API_KEY is not set.")

    try:
        import requests
    except ImportError:
        sys.exit("Install deps first:  pip install requests")

    headers = {"Authorization": f"Bearer {api_key}"}
    data = {"model": args.model, "lang": args.lang}

    clips = list(iter_clips(args.metadata, args.audio_dir))
    if args.limit:
        clips = clips[: args.limit]
    clip_order = [c.audio_id for c in clips]

    results = {} if args.overwrite else read_predictions_map(args.service_name, args.results_dir)
    done = sum(1 for aid in clip_order if results.get(aid))
    if done:
        print(f"Resuming: {done} clips already done, {len(clip_order) - done} to go.")

    def flush():
        write_predictions(args.service_name,
                          [{"audio_id": aid, "raw_output": results.get(aid, "")}
                           for aid in clip_order], args.results_dir)

    for i, clip in enumerate(clips, 1):
        if results.get(clip.audio_id):
            print(f"({i}/{len(clips)}) {clip.audio_id}: [skip, already done]")
            continue

        samples, sr = load_audio_16k_mono(clip.path)
        if args.pad_start > 0:
            import numpy as np
            samples = np.concatenate([np.zeros(int(args.pad_start * sr), dtype=samples.dtype), samples])
        wav = pcm16_wav_bytes(samples, sr)

        text = ""
        for attempt in range(args.max_retries + 1):
            try:
                resp = requests.post(
                    ENDPOINT, headers=headers, data=data,
                    files={"audio": (f"{clip.audio_id}.wav", io.BytesIO(wav), "audio/wav")},
                    timeout=180,
                )
            except Exception as e:  # noqa: BLE001 - network error: retry
                err = f"{type(e).__name__}: {e}"
                status = None
            else:
                if resp.ok:
                    text = (resp.json().get("text") or "").strip()
                    break
                status = resp.status_code
                try:
                    body = resp.json()
                    err = f"{status} {body.get('error')}: {body.get('message')}"
                except ValueError:
                    err = f"{status}: {resp.text[:200]}"
                if status == 401:
                    sys.exit(f"Key rejected ({err}). Check SAIDZODA_API_KEY.")
                if status == 400:
                    # Most likely a wrong language code — stop and show the server's reason.
                    sys.exit(f"[{clip.audio_id}] Request rejected ({err}). "
                             f"If it is about the language, retry with another --lang.")
            if (status is None or status in RETRYABLE) and attempt < args.max_retries:
                delay = 5 * (attempt + 1)
                print(f"[{clip.audio_id}] {err} — retry {attempt + 1}/{args.max_retries} in {delay}s",
                      file=sys.stderr)
                time.sleep(delay)
                continue
            print(f"[{clip.audio_id}] ERROR: {err}", file=sys.stderr)
            break

        if text:
            results[clip.audio_id] = text
            flush()
        print(f"({i}/{len(clips)}) {clip.audio_id}: {text[:60]!r}")
        time.sleep(args.sleep)

    flush()
    missing = [aid for aid in clip_order if not results.get(aid)]
    print(f"\nWrote {args.results_dir}/predictions_{args.service_name}.jsonl — "
          f"{len(clip_order) - len(missing)}/{len(clip_order)} done.")
    if missing:
        print(f"Still missing {len(missing)}: {', '.join(missing)}. Re-run to fill.")


if __name__ == "__main__":
    main()
