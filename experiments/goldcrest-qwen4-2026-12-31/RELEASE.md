# Goldcrest v2026.12.6 · Package and serving checks

[Public release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) · [Study](README.md) · [Installation](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/docs/QWEN4_DECODE.md) · [Deployment history](../../handoff.md)

The [engine revision](https://github.com/LeoStehlik/goldcrest/tree/3f242502a4162d3dc62cda2cbab8d51aa55304c3) fixes the worker used for timing. The [release tag](https://github.com/LeoStehlik/goldcrest/tree/f9e946e510394565c47e8d0bbc15dbb6af940935) also includes the launcher, benchmark, verification scripts and documentation. Two builds of the worker agreed byte for byte. Two packaging passes produced identical archives.

| Item | Bytes | SHA-256 |
|---|---:|---|
| Linux gfx1151 tarball | 31,056,387 | `169f0c1ce8b0dabe663f206bdcd25150f8f04db9f50e46b0c96532bb4e759fdf` |
| Worker | 77,787,792 | `9b68898cf6c3944eb6ced518295f5c73f3e4aa09742417012b5b6d32997306ac` |
| Separately supplied Q4_0 draft with Q4 selector | 222,655,488 | `5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b` |

## Compare the download with the measurements

We downloaded both assets again after publication and compared them with the originals. The [offline checker](check_release.py) reads the compressed archive directly. It validates all 1,239 entries in the inner manifest and compares the build, worker, draft identities, benchmark code and eight evidence files with this research directory. It needs no ROCm installation.

```bash
tmp=$(mktemp -d)
base='https://github.com/LeoStehlik/goldcrest/releases/download/v2026.12.6'
pkg='goldcrest-v2026.12.6-gfx1151-qwen4-q8-bf16.tar.gz'
curl -fsSL "$base/$pkg" -o "$tmp/$pkg"
curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS"
(cd "$tmp" && sha256sum --strict -c SHA256SUMS)
python3 -ISB check_release.py "$tmp/$pkg"
```

Ten HIP parity tests and both additional self-tests passed on Tiercel. We verified the generic gfx1151 build and ran the package identity, queue, keepalive and API checks. These are Linux results. The [run manifest](runs.json) identifies the GPU checks. See [the reproduction notes](REPLAY.md) for controller replay and draft quantisation.

## Tiercel on December 31

GitHub published the release at 12:34:39 UTC. At 12:36:29 UTC the Discord picker was ready on the new worker. The public download defaults to MTP at depth three. Tiercel explicitly enables DFlash2, a maximum width of eight, 66,856 draft IDs and no MTP fallback. The target still uses the complete vocabulary. We checked all 16 profile switches, the worker, draft file and generated vocabulary against the release. The live profile adds the existing vision helper.

The server retained its single active request, high reasoning effort, 262,144-token context and 8 GiB conversation cache. Three synthetic text requests through the picker returned the correct values across two threads and a follow-up. The image test identified two colours in the correct left-to-right order. All four stopped normally. The short follow-up reported zero reused tokens. These were local API checks through the service that handles Discord, without sending chat messages.

The timed result of **90.17 tok/s** remains one direct worker pass with thinking closed. The separate 112-question launcher replay confirmed the answers. The untraced reverse-order and 1,024-token runs were deferred when the machine went into service. A live conversation includes work outside the timing window. The previous installation remains available for rollback.
