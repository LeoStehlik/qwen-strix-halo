#!/usr/bin/env python3
"""Verify the R2 Qwen4 download offline. Optionally run its actual HIP code on gfx1151."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import tarfile
import tempfile

ARCHIVE = 'ffafc3267574c559ff518b0ee1b8a5d7b49fb8f64d57ff92a3682f96ccc010e8'
ENGINE = '48a1e176ff91ef76456ffba8a67c53a63e200a69a88c127201fc780e1c76b008'
SOURCE = '7a3dfa8fd1de783b85afa3d22f2a1f1391f9cd49'
MODULE = '264cb19f77ab13ac86eb9cbc997d2aaefe0f1030849db30d07c998767173af22'
FLASH = 'dfe11b7638e9fcea049d3dc0e42e2e57f502a43e67c78525ede38fda13c4f1c2'
ROOT = 'skeptikal-strata-v0.2.32-gfx1151-r2-qwen4-q8-bf16'


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(path):
    # Check before decoding anything. Only the exact public R2 file is accepted.
    raw = path.read_bytes()
    require(digest(raw) == ARCHIVE, 'Wrong Qwen4 archive SHA-256. Expected R2.')
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        def read(name):
            return archive.extractfile(ROOT + '/' + name).read()

        sums = read('SHA256SUMS').decode('utf-8').splitlines()
        for row in sums:
            expected, name = row.split('  ./', 1)
            require(digest(read(name)) == expected, 'Digest mismatch for ' + name)
        meta = json.loads(read('BUILD.json'))
        exe = read('bin/strata')
        settings = json.loads(read('terminal/data/settings-register.json'))['settings']
    require(digest(exe) == ENGINE == meta['binary_sha256'], 'Wrong executable')
    require(meta['engine_source'] == SOURCE, 'Wrong source revision')
    env = meta['launch']['env']
    require(env.get('STRATA_HALO_Q4_INJECT_EXACT') == '1', 'Exact injection is inactive')
    require('STRATA_PF_FUSE_INJECT' not in env, 'Unexpected fusion override')
    item = next(x for x in settings if x['name'] == 'STRATA_HALO_Q4_INJECT_EXACT')
    require(item['backends'] == ['hip'] and item['code_default'] == '0', 'Unexpected register entry')
    print(f'PASS R2 package, {len(sums)} inner checksums, source, executable and profile', flush=True)
    return exe


def modules(exe):
    # Clang embeds several uncompressed offload bundles in this particular binary.
    # Each table gives the payload offset relative to its own bundle header.
    marker = b'__CLANG_OFFLOAD_BUNDLE__'
    offset = 0
    while (base := exe.find(marker, offset)) != -1:
        offset = base + len(marker)
        count, = struct.unpack_from('<Q', exe, offset)
        if not 0 < count <= 64:
            continue
        cursor = offset + 8
        for _ in range(count):
            start, size, length = struct.unpack_from('<QQQ', exe, cursor)
            cursor += 24
            target = exe[cursor:cursor + length]
            cursor += length
            if target == b'hipv4-amdgcn-amd-amdhsa--gfx1151':
                yield exe[base + start:base + start + size]


def device_code(exe):
    for obj in modules(exe):
        if b'halo_inject_gsu3' in obj and digest(obj) == MODULE:
            print('PASS gfx1151 injection module', MODULE, flush=True)
            return obj
    raise SystemExit('Missing gfx1151 injection module')


def text_sections(exe):
    # Compare GPU instructions independently of file paths and other ELF metadata.
    texts = Counter()
    for obj in modules(exe):
        require(obj.startswith(b'\x7fELF\x02\x01'), 'Expected ELF64 little-endian')
        table, = struct.unpack_from('<Q', obj, 40)
        size, count, names = struct.unpack_from('<HHH', obj, 58)
        strings, = struct.unpack_from('<Q', obj, table + names * size + 24)
        for i in range(count):
            entry = table + i * size
            name, = struct.unpack_from('<I', obj, entry)
            if obj[strings + name:strings + name + 6] == b'.text\0':
                start, length = struct.unpack_from('<QQ', obj, entry + 24)
                require(0 < length <= len(obj) - start, 'Invalid GPU text length')
                texts[digest(obj[start:start + length])] += 1
                break
        else:
            raise SystemExit('No GPU .text section')
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('qwen4_archive', type=Path)
    parser.add_argument('--flash', type=Path, help='also verify the original Flash-Next archive')
    parser.add_argument('--compare-rebuild', type=Path, help='optional locally rebuilt strata executable')
    parser.add_argument('--gpu-check', type=Path, help='path to the host test built from r2-gpu.cpp')
    args = parser.parse_args()
    if args.flash:
        require(digest(args.flash.read_bytes()) == FLASH, 'Unexpected Flash-Next archive')
        print('PASS Flash-Next is byte-identical to the original archive', flush=True)
    exe = read_archive(args.qwen4_archive)
    obj = device_code(exe)
    if args.compare_rebuild:
        shipped = text_sections(exe)
        rebuilt = text_sections(args.compare_rebuild.read_bytes())
        require(sum(shipped.values()) == 64 and shipped == rebuilt, 'GPU machine code differs')
        print('PASS all 64 gfx1151 .text sections match the rebuild', flush=True)
    if args.gpu_check:
        with tempfile.TemporaryDirectory() as work:
            module = Path(work) / 'r2.hsaco'
            module.write_bytes(obj)
            result = subprocess.run([args.gpu_check.resolve(strict=True), module], timeout=120)
            require(result.returncode == 0, f'GPU check did not pass (exit {result.returncode})')
    else:
        print('GPU execution skipped. Use --gpu-check to run the module.')


if __name__ == '__main__':
    main()
