# What happened when we let Qwen4 finish?

The six speed prompts ask for three C++ headers and three essays. None fits a useful correctness test of the first 128 tokens alone. We gave each Goldcrest mode a separate run with a limit of 2,048 new tokens, kept the same input IDs and disabled thinking as in the original prompts. [The record](results.json) includes the raw generated IDs, stop reason, output hashes, first differences and compiler diagnostics. The `.hpp` and `.txt` files are model outputs. We removed only the trailing chat end marker from the files used for grading.

## C++20

| Input tokens | Ordinary | MTP | DFlash-2 |
|---:|---|---|---|
| 5,079 | [Failed its eviction assertion](cpp-62f23bba.hpp) | [Cut off at 2,048](cpp-1d7fb838.hpp) | [Missing declaration of assert](cpp-26f81a9e.hpp) |
| 43,441 | [Cut off at 2,048](cpp-339963e5.hpp) | [Cut off at 2,048](cpp-1044613a.hpp) | [First insert failed](cpp-9c2b987b.hpp) |
| 175,533 | [Wrong eviction key](cpp-0048e0c5.hpp) | [Failed while filling](cpp-b7129105.hpp) | [Instance field used from static function](cpp-9b66e8c4.hpp) |

Four compiled, and all four failed assertions in the program they supplied. Of the other five, three stopped mid-expression and two reached the end of their answer with compile errors. No mode produced a working header on these three prompts. The requests specify a slab pool, an intrusive LRU, optional results and five assertions. A successful build and self-test are only the first two checks.

We recorded the [grading plan](../grading-plan.txt) before reading the completed answers, assigned random file names and compiled each unedited submission in a disposable, offline, unprivileged container. We used Ubuntu GCC 11.4.0, C++20, -O1, assertions enabled, no extra includes. We checked the compiler logs and ran a separate test against the four programs that compiled before looking up the labels. One compiler diagnostic, the static member error, was transcribed into the summary after unblinding. The raw failure was recorded with the others.

The independent test renamed the supplied main and used the public API of each class. It checks misses, insert and read, erase, reuse, filling to declared capacity, access before eviction and reuse after filling. It records admission of a new key separately. A capacity refusal alone does not determine the verdict. The first exploratory test used nonzero epochs. Some submissions deliberately XOR values with the epoch. The recorded follow-up uses epoch zero for all four so the check can compare stored values directly. A timeout is a timeout. It does not identify a cause.

Two longer DFlash-2 programs already differed from their speed samples at output positions 75 and 76 (counted from one). The other 16 answers matched their original 128-token prefix. The table grades the longer runs alone.

## Essays

All nine responses discussed operational incentives, workload drift, engineering culture, durability and thermal limits. None included lists, code blocks, formulas or headings copied from the supplied notes. Two used the label p99. One used a new Markdown heading and several used separators or introductory text. This is a narrow check of the explicit exclusions. We did not assign style or originality scores.

## Optional replay of the C++ checks

These are untrusted model outputs. The offline research verifier reads them as data. The separate [grader](grade) and [independent checks](independent) require Docker and a local compiler image that can run as uid 65534. The original image was private, so replay uses your choice of equivalent local image with Bash, GNU timeout and GCC 11.4. [The wrapper](isolate) disables the network, drops capabilities, uses a read-only root and limits resources. Work in a copy of this directory so the logs stay outside the checksummed release.

```bash
export GCC_IMAGE=your-local-gcc-11.4-image
./grade
./independent
```
