# Halogen, Gufo and Goldcrest on Strix Halo

**Qwen4-35B-A3B · Ryzen AI Max+ 395 · Radeon 8060S · 128 GB · 31 December 2026**

[Halogen measurements and test design](HALOGEN.md) · [Gufo 0.46 analysis](GUFO.md) · [Goldcrest 2026.12.6 on Tiercel](../goldcrest-qwen4-2026-12-31/) · [Qwen4 guide](../../by-model/qwen4-35b-a3b/)

## Which numbers can we compare?

Sébastien Chandonnet’s [December 6 test](https://github.com/chandotnet/strix-halo-notes/blob/8d85449c9184d9c419a02da8e4a8976924e58dfe/posts/2026-12-05-qwen4-35b-a3b.md#update-2-qwen4-on-halogen-0220) put Halogen 0.22.0 ahead of Gufo 0.40 on prefill, prose and new code. Gufo led on an edit that copied most of a file. The systems ran different weights and drafters. Both have since changed. This review connects that report to the December 31 releases using published data. No additional GPU run underlies the review.

| Evidence | What it measures | Result |
|---|---|---|
| [Halogen HT5](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht5) | Vendor HTTP test at about 117 W, engine 0.24.0, short coding tasks, 256 output tokens | 126 greedy and 113 sampled tok/s |
| [Gufo 0.46](https://github.com/gufo-org/gufo/releases/tag/v0.46.0) | UD-Q4_K_XL plus DFlash2, cached 4K and 32K histories, about 2K fresh tokens, 128 generated, server timing | 135.20 and 145.57 tok/s |
| [Gufo 0.46 detailed rows](GUFO.md#release-data-versus-measured-builds) | UD-Q8_K_XL plus DFlash2 under the same Gufo recipe | 80.79 and 81.18 tok/s |
| [Goldcrest 2026.12.6](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.6) | Local Q8_0 and BF16 PLE, optional DFlash2, six uncached prompts, 512 tokens each, first to last token | 90.17 tok/s, 95.78 for the shortest pair |

The Halogen 0.27.1 documentation covers proprietary HT4 and HT5 checkpoints with different default drafters. Its [newer 5-bit prefill result](HALOGEN.md#what-changed-in-halogen) of 4,340 tok/s on 30,391 tokens uses time to first content. Goldcrest 2026.12.5 measured [3,577 tok/s over six cold 32,768-token reads](../goldcrest-qwen4-2026-12-30/). Even these similar input lengths leave timing boundaries, weights and power unmatched.

Gufo 0.46 changed its target kernels **and** model files. Across all ten depths, both Q4 and Q8 ordinary decode improved. Assisted Q8 decode improved at only four. The [controlled comparisons](GUFO.md#the-model-files-changed-too) explain why a faster engine can still produce a slower result on a particular model file.

## Recommended next experiment

Measure Goldcrest and Gufo on the same source weights and input IDs, starting with the drafter disabled. Record target work at several verification widths and then the benefits and costs of drafting. Separately compare the complete Halogen HT4 and HT5 systems for speed, tool use and answer quality. Its public repository describes the kernels without providing their source. The [matched test plan](HALOGEN.md#what-would-make-this-comparable) covers power, cache state, language tasks and stopping conditions. The [engineering plan](GUFO.md#existing-work-and-the-next-comparison) covers projection packing, read-ahead and expert fusion.

## Check the data

Run from this directory with Python 3.10 or later. [verify.py](verify.py) checks the selected [CSV](gufo.csv), the ten-depth table, the four rounded release rows and the five historical ratios. The eight-user row is kept separate. The CSV contains single-user results only. Its `fresh_prefill_tok_s` field refers to the added prompt after the cached prefix.

```bash
python3 -ISB verify.py
```

To reproduce the extraction from the public benchmark files, use a temporary directory. The script prints pinned URLs and expected digests without making a network request. It checks both source files before rebuilding the CSV in memory. It also checks the separately published eight-user aggregate rates.

```bash
set -euo pipefail
folder=$(mktemp -d)
while read -r url expected; do
    rev=${url#https://raw.githubusercontent.com/gufo-org/gufo/}
    file="$folder/${rev%%/*}.json"
    curl -fsSL "$url" -o "$file"
    printf '%s  %s\n' "$expected" "$file" | sha256sum --strict -c -
done < <(python3 -ISB verify.py --urls)
python3 -ISB verify.py --sources "$folder"
```

The input commits identify snapshots of Gufo’s published tables. The CSV’s `run` column identifies the earlier builds actually measured. A single measured sample per cell limits what a percentage change can establish.
