# Goldcrest v2027.1.1 package and serving checks

[Public download](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) · [Installation](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/QWEN4_SUSTAIN.md) · [Benchmark](README.md) · [Reproduction](REPLAY.md)

GitHub published the Linux x86-64 release at 17:37:03 UTC on 1 January 2027. The [engine](https://github.com/LeoStehlik/goldcrest/tree/b5726838c66b1706b148e7fdbe2348ec7f27c0c0) and [release tree](https://github.com/LeoStehlik/goldcrest/tree/f7467d23dccb86c3ca4f062203f5d1bf63351626) identify the worker and the complete distribution. The worker, launcher, benchmark client and projection table in the archive are byte-identical to the files used for the four release measurements.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Linux archive | 45,389,490 | `c6950a9c54f0fbab5dae7a69aac564d120c7a419114d1475e39d3013214375c8` |
| HIP worker | 78,614,696 | `d2f56a39518d026e82213b270108e2a6c849e5ac2d2c0d43a6fec333dc9764eb` |
| Included projection | 14,902,912 | `2671958e5e6c95614bc1e19c9335173bb055f2b1d6d401f41ce06e98a2bc4c3a` |
| External draft pack | 222,655,488 | `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b` |

## Verify the download

Two clean worker builds agreed byte for byte. Packaging the measured worker and rebuilt projection produced exactly the same bytes as packaging the rebuilt worker and measured projection. We downloaded both public assets without signing in and compared them to the originals. The [archive checker](check_release.py) reads the compressed file without extracting it or running any packaged code. It checks all 1,253 inner manifest entries and matches the launcher, worker, benchmark helper, draft settings, table, evidence manifest and six result files to this study.

Run these commands from this directory. No GPU or model is required.

```bash
tmp=$(mktemp -d)
base='https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.1'
pkg='goldcrest-v2027.1.1-gfx1151-qwen4-q8-bf16.tar.gz'
curl -fsSL "$base/$pkg" -o "$tmp/$pkg"
curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS"
(cd "$tmp" && sha256sum --strict -c SHA256SUMS)
python3 -ISB check_release.py "$tmp/$pkg"
python3 -ISB verify.py
```

On Linux, the generic HIP and CPU builds passed. Ten HIP parity tests and both recurrent self-tests passed on the pinned build. We also checked package identity, the queue, API behaviour, launch flags and invalid inputs. The following tests exercise the extracted package with conversation caching enabled. They contribute no intervals to the decode benchmark.

## Three cold and warm pairs per mode

For each prompt, we generated up to 96 tokens, issued a one-token separator, primed the prefix ending 16 tokens before the end and requested the complete prompt again. The [records](measurements/cache.jsonl) show that MTP and DFlash2 each returned their own cold answer and stop reason. Both reproduced the [December results](../goldcrest-qwen4-2026-12-31/cache.jsonl) for their respective modes.

| Input | Prompt tokens | Reused on return | Read again | Output tokens |
|---|---:|---:|---:|---:|
| Short code | 5,079 | 5,074 | 5 | 96 |
| Exact 32K | 32,768 | 32,761 | 7 | 4 |
| Longer prose | 31,269 | 31,264 | 5 | 96 |

## Alternating two long conversations

We used [replay_cache.py](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/tools/tiercel/replay_cache.py) against a fresh loopback server and private state for each mode. The script alternates two synthetic manifests and asks for a five-digit reference three times per conversation. Run `python tools/tiercel/replay_cache.py "$PROFILE"` from the extracted archive with `PROFILE` pointing to the launcher's local profile on an idle server.

All [12 replies](measurements/conversations.jsonl) returned the expected digits. Request hashes, answer hashes and token counts matched the [December API records](../goldcrest-qwen4-2026-12-31/conversations.jsonl) for both modes. The first return to each thread reread the entire prompt. The second return reused a large prefix in both threads.

| Thread and visit | Prompt tokens | Reused | Read again |
|---|---:|---:|---:|
| A, first request | 180,029 | 0 | 180,029 |
| B, first request | 44,030 | 13 | 44,017 |
| A, first return | 180,055 | 0 | 180,055 |
| B, first return | 44,056 | 0 | 44,056 |
| A, second return | 180,082 | 163,840 | 16,242 |
| B, second return | 44,083 | 32,768 | 11,315 |

One preliminary API attempt stopped before its first answer when system swap use grew by over 1 GiB. The retry used the same limit. After the six DFlash2 responses, a local test incorrectly required both initial requests to reuse zero tokens and every later request to reuse some. We compared the saved six records directly against the previous release, then used those same references for MTP. The [offline verifier](verify.py) checks every row against the December fixtures. Both mode checks used the frozen release files.
