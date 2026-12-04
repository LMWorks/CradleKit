#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise target export and the CPU-only translation bank with a synthetic shader.

Usage: python3 gfx/tests/test_core_prebuild.py <x_core_prebuild> <Vulkan ICD JSON>
"""
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def fixture(root, control_size=0xc0):
    ctl = bytearray(control_size)
    code = struct.pack('<8I', 0x794d, 0, 0x03800000, 0, 0x7947, 0xfffffff0, 0x0383ffff, 0x000fc000)
    for offset, value in ((0, 0x98761234), (4, 0xc9), (0x38, len(code)), (0x40, len(code)), (0x44, len(code)),
                          (0x54, 5 << 16), (0x58, 32), (0x5c, 1), (0x60, 1)):
        struct.pack_into('<I', ctl, offset, value)
    stage = hashlib.sha256(ctl + code).digest()[:16]
    ids = b'\x00' * (5 * 16) + stage + b'\x01\x00\x00\x00'
    program = bytearray()
    mask = (1 << 64) - 1
    for lane in range(2):
        h = 0xcbf29ce484222325 ^ ((0x50524f4743474b31 + lane * 0x9e3779b97f4a7c15) & mask)
        for byte in ids:
            h = ((h ^ byte) * 0x100000001b3) & mask
        program.extend(struct.pack('<Q', h))
    (root / 'stages').mkdir()
    header = struct.pack('<8s4I8x', b'CGSTAGE1', 5, len(ctl), len(code), 0)
    (root / 'stages' / (stage.hex() + '.bin')).write_bytes(header + ctl + code)
    manifest = root / 'manifest.txt'
    manifest.write_text(f'cradlegfx-manifest 1\nP {program.hex()} 1 5:{stage.hex()}\n', encoding='ascii')
    return manifest


def main(tool, icd):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = fixture(root)
        env = dict(os.environ, MESA_SHADER_CACHE_DIR=str(root / 'mesa'))

        def run(*args, target=None, no_gpu=False, expected=0):
            current = env.copy()
            if target is not None:
                current['CG_VK_POSITION_INVARIANT'] = str(target)
                current['RX_VK_NO_DRAW_PARAMS'] = str(target)
            if no_gpu:
                current['VK_DRIVER_FILES'] = current['VK_ICD_FILENAMES'] = str(root / 'unavailable-driver.json')
            result = subprocess.run([tool, *map(str, args)], env=current, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
            assert result.returncode == expected, result.stdout
            return result.stdout

        def counts(output, hits, misses, writes):
            match = re.search(r'translation cache (\d+) hits, (\d+) misses, (\d+) writes', output)
            assert match and tuple(map(int, match.groups())) == (hits, misses, writes), output

        profiles = [root / 'target-a.cgprofile', root / 'target-b.cgprofile']
        for target, profile in enumerate(profiles):
            run('export-host', profile, '--icd', icd, '--pipelines', target=target)
        assert profiles[0].read_bytes() != profiles[1].read_bytes()
        bank = root / 'bank'
        counts(run('translate', manifest, bank, '--host', profiles[0], target=1, no_gpu=True), 0, 1, 1)
        counts(run('translate', manifest, bank, '--host', profiles[0], target=1, no_gpu=True), 1, 0, 0)
        # A different target using the same guest stage must fill its own cache entry.
        counts(run('translate', manifest, bank, '--host', profiles[1], target=0, no_gpu=True), 0, 1, 1)
        assert len(list((bank / 'translations-v1').glob('*.bin'))) == 2
        assert not list(bank.glob('pipelines-*.bin'))
        legacy = root / 'legacy'
        legacy.mkdir()
        padded_manifest = fixture(legacy, control_size=0x880)
        counts(run('translate', padded_manifest, bank, '--host', profiles[0], no_gpu=True), 0, 1, 1)
        counts(run('translate', padded_manifest, bank, '--host', profiles[0], no_gpu=True), 1, 0, 0)
        blocked = root / 'blocked'
        blocked.mkdir()
        (blocked / 'translations-v1').touch()
        failure = run('translate', manifest, blocked, '--host', profiles[0], no_gpu=True, expected=1)
        assert '0 writes (1 failed)' in failure, failure

        # Import just the portable entries into a separate runtime cache directory.
        runtime = root / 'runtime'
        shutil.copytree(bank / 'translations-v1', runtime / 'translations-v1')
        counts(run('build', manifest, runtime, '--icd', icd, '--pipelines', '--once', target=1), 1, 0, 0)
        counts(run('build', manifest, runtime, '--icd', icd, '--pipelines', '--once',
                   '--no-translation-cache', target=1), 0, 0, 0)

        invalid = root / 'invalid.cgprofile'
        data = bytearray(profiles[0].read_bytes())
        data[-1] ^= 1
        invalid.write_bytes(data)
        assert 'cannot read translation profile' in run('translate', manifest, bank, '--host', invalid,
                                                        no_gpu=True, expected=2)
        # A valid file envelope with a stale translator stamp must also be refused.
        body = data[:-32]
        body[body.index(0) + 1] ^= 1
        invalid.write_bytes(body + hashlib.sha256(body).digest())
        assert 'stamp differs' in run('translate', manifest, bank, '--host', invalid, no_gpu=True, expected=2)
    print('prebuild tool: target exports, offline bank, runtime import, opt-out and invalid profiles passed')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*(str(Path(p).resolve()) for p in sys.argv[1:]))
