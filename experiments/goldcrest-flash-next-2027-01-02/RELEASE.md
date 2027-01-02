# Goldcrest v2027.1.2 · Qwen3.8 Flash-Next package checks

[Public release](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.2) · [Setup and vision](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/FLASH_NEXT_DECODE.md) · [Measurements](README.md) · [Qwen4 v2027.1.1](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1)

GitHub published the Linux x86-64 build at **2027-01-02 11:51:53 UTC**. Its model is Qwen3.8 Flash-Next UD-Q4_K_XL with the two-pass adapter. Qwen4 has a separate download. The version number advances across Goldcrest releases, including when a different model gets the next build.

| Item | Identity |
|---|---|
| Linux archive | [`goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2.tar.gz`](https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.2/goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2.tar.gz) |
| Compressed size | 64,416,645 bytes |
| SHA-256 | `ec8989bff1b83fbccb13cbff17c7a2d1abf23488625bbbe12fd8d814c5c36b26` |
| [Engine](https://github.com/LeoStehlik/goldcrest/commit/0e4e172a721a56ac6cf45c551e401d8014355257) | `0e4e172a721a56ac6cf45c551e401d8014355257` |
| [Release files](https://github.com/LeoStehlik/goldcrest/commit/15918f3fda38fef4fa5265330a1055a8290884e6) | `15918f3fda38fef4fa5265330a1055a8290884e6` |
| Executable SHA-256 | `ba757b2ea0bf0e76ffc042cccc8878ce2a73b8d69dad0e0adc9d3f2776372670` |
| Full-vocabulary draft projection | 36,454,400 bytes · `6b56fc591a7db057c54e8c3d7c1a8d49e39ba8fd4891b71273c54912081d2c22` |
| [Study at release time](https://github.com/LeoStehlik/qwen-strix-halo/tree/7cf55ac3b0bc853a4f357a89b1484f36e011ee62/experiments/goldcrest-flash-next-2027-01-02) | `7cf55ac3b0bc853a4f357a89b1484f36e011ee62` |

The clean build reproduced the executable we timed. We downloaded both public assets without signing in and compared them byte for byte with the final local package and its checksum file. The inner manifest covers 1,237 files. We checked every digest, including the worker, the draft projection, its [license](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/LICENSE) and notice, the Python launcher and the five timing runs. The [archive record](measurements/archive.json) also pins the launcher scripts individually.

## Verify the public download

From this study directory, run the following in Bash with an empty destination. No model or GPU is necessary. The first check compares the asset against this study and checks all entries without extracting the archive.

```bash
dest="$(mktemp -d)"
pkg=goldcrest-v2027.1.2-gfx1151-qwen3.8-flash-next-t2.tar.gz
url=https://github.com/LeoStehlik/goldcrest/releases/download/v2027.1.2
curl --fail --location --retry 3 "$url/$pkg" -o "$dest/$pkg"
curl --fail --location --retry 3 "$url/SHA256SUMS" -o "$dest/SHA256SUMS"
python3 -ISB check_release.py "$dest/$pkg"
(
    cd "$dest"
    sha256sum --strict -c SHA256SUMS
    tar -xzf "$pkg"
    cd "${pkg%.tar.gz}"
    sha256sum --strict --quiet -c SHA256SUMS
    python3 -ISB start.py --version
    python3 -ISB tools/tiercel/maintenance_check.py --package --identity-only
    python3 -ISB tools/tiercel/flash_next_results.py
)
```

The Flash-Next launcher prints `Goldcrest v2027.1.2 · Qwen3.8 Flash-Next`. The results script recomputes **42.966 tok/s** for Goldcrest and **33.675 tok/s** for the public R2.2 Flash-Next worker from the [embedded timing records](measurements/release/). We did not include launch checks or extra sessions in those figures.

## What we verified

- **Archive contents.** The worker and draft projection in the public download matched the files used for the measurements. We checked the public archive against the published SHA-256 digest and verified the files inside it. The [archive checker](check_release.py) runs without model weights.
- **Offline service checks.** We extracted the final local archive and checked the package identity, service API and request queue under Python 3.12 and 3.14.
- **Launch and image checks during development.** We used the staged launcher to check the original and fast modes over standard input. The original mode matched R2.2 on four 192-token replies. We also checked both modes on a local HTTP server. The image check used the optional BF16 projector and four alternating red and blue inputs in the original mode. See the [launch records](measurements/launch.json) and the [loopback client](checks/#try-the-service-on-loopback).

The speed figures come from the development comparison. Verifying the public archive required no further timed runs. The model weights, two-pass adapter, draft pack, image projector and ROCm runtime are separate downloads. The [setup guide](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.2/docs/FLASH_NEXT_DECODE.md) links to each one.
