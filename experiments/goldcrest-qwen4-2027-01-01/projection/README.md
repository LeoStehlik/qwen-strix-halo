# Rebuild the Goldcrest draft table

[Study](../README.md) · [Measured alternatives](../lab/02-projection.md) · [Engine](https://github.com/LeoStehlik/goldcrest/commit/b5726838c66b1706b148e7fdbe2348ec7f27c0c0)

The [v2027.1.1 archive](https://github.com/LeoStehlik/goldcrest/releases/tag/v2027.1.1) includes the finished table. This CPU recipe rebuilds all 14,902,912 bytes. Use the same Qwen4-35B-A3B Q8_0 backbone as the release. Supply the original `trunk40.gguf` in [the published layout](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/SKEPTIKAL_TECHIE.md#qwen4-q8-with-bf16). The script checks the file size and SHA-256 before interpreting the output layer.

## Verified environment

I used Linux x86-64 on a Ryzen AI Max+ 395 with AVX-512, g++ 15.2.0, Python 3.12.16 and the NumPy 2.5.3 wheel with 64-bit-index OpenBLAS 0.3.34.106.0. The activation transform needs the same eigensolver and operation order. With one OpenBLAS thread the result differed in the low bits and failed the table checksum. With four it matched the original byte for byte. Use an empty output directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.3
mkdir build
g++ -O3 -march=native -fopenmp -fPIC -shared qmse.cpp -o build/libfit.so
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=3 python -IBu build.py \
  "$TRUNK" build/libfit.so build/qwen4-draft-r256.bin
echo '2671958e5e6c95614bc1e19c9335173bb055f2b1d6d401f41ce06e98a2bc4c3a  build/qwen4-draft-r256.bin' | sha256sum --check
```

`TRUNK` is the path to the model. The program opens a new output file only after the checksum passes. Goldcrest's packager accepts this file as the third argument. The OpenBLAS setting here applies to fitting the projection on the CPU. The decode benchmark uses a separate configuration.

## What is in the calibration file?

I wrote 48 separate prompts, 16 prose, 16 code, eight reasoning and eight structured records. The `sample1` run capped replies at 384 generated tokens. Every fourth prompt was reserved, counting from one. The fit used 33,537 of the 44,779 draft vectors. Each has 2,048 components. The six speed inputs and the four additional comparison tasks supplied none of these vectors. They did help to select the configuration, so the four extra tasks are exploratory.

`second_moment.npy` contains just the lower triangle of the uncentered second moment `X.T @ X / 33537` in NumPy row order. It has 2,098,176 little-endian FP32 values. The code mirrors it to recover the symmetric matrix. The file carries no prompt text, per-token traces, model weights or responses.

## Layout and calculations

1. Dequantize the output matrix in the verified trunk. Center the first 99,000 vocabulary rows and compute their covariance. Use the activation moment to weight those directions. Eigendecompose both 2,048 by 2,048 matrices in FP64 and return the directions to FP32.
2. Keep the 256 leading directions. Split the scale between the activation transform and vocabulary projection using the square root of the eigenvalues divided by its median. The rank choice preserved about 91% of the weighted variance in this fit.
3. Build the candidate vocabulary in order from IDs 0 through 98,303 and 247,000 through 248,319 inclusive. Index it with `(4099 * row) % 99624` before multiplying by the projection. The vocabulary file itself remains in ascending order.
4. Quantize the input transform to 256 × 64 blocks of Q8_0. For the 99,624 × 8 remaining blocks, fit signed four-bit codes against rounded FP16 scales in `qmse.cpp`. The file concatenates 557,056 bytes for the transform, 12,751,872 bytes for the packed codes and 1,593,984 bytes for the scales.

This is a lossy screen inside DFlash2. The target evaluates its full vocabulary. The [license notice](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/notices/QWEN4-DRAFT-PROJECTION.txt) describes the modifications to the Apache 2.0 Qwen4 output rows. Keep that notice and the original license with a redistributed table.
