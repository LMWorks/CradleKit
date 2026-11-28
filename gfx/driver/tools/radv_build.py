"""RADV for the PS5, the one recipe of the three runtimes: build it from PS5_Mesa and the patches in
gfx/driver/ps5/mesa-patches, or take an archive already built from that tree, then move its device-memory region for
the title's layout. Everything goes to a build folder outside the sources (default build/ps5/radv); nothing of the
driver is ever copied into git. gfx/driver/README.md says why each piece is there.

  radv_build.py recipe                         the pins: revision, patches, options, build id, expected tree
  radv_build.py check-tree --mesa CLONE        the patches on the pinned revision give the expected tree (an index-only
                                               apply in a shared clone under the build folder; CLONE is not touched)
  radv_build.py build --mesa CLONE [--jobs N]  clone (shared), patch, configure and build the archive, then `region`
  radv_build.py fetch --archive A.a            take a prebuilt archive (checked against the recipe's SHA-256 unless
                                               --any-archive), then `region`
  radv_build.py patch-region IN.a OUT.a BASE   only the region step (what the runtimes' link scripts ran)
  radv_build.py verify A.a                     which region base the archive holds

Common options: --out DIR (the build folder), --region BASE|old-window|stock (default old-window: 0x80_0000_0000,
the layout DKB and Orbitals run today; stock: 0x40_0000_0000, Grapnel's, for a title whose only window is plat_win's).
The region step writes OUT/libvulkan_radeon.ps5.a with:
  - the region moved (patch_region below; the immediates of radv_ps5_platform.c's object),
  - Mesa's vk_sync_finish renamed mesa_vk_sync_finish (both runtimes define a vk_sync_finish of their own),
  - a member cg_radv_region.o defining cg_ps5_radv_region_base, which the library checks at start
    (cg_ps5_region_check),
and OUT/PROVENANCE.txt. Tools: LLVM_BIN (llvm-ar, llvm-objcopy, llvm-readelf, llvm-objdump, llvm-mc; default
Homebrew's llvm@21), and for `build` PS5_SDK, PS5_VULKAN (its tooling/radv/ps5-cross.ini), CLC_BIN (mesa_clc and
vtn_bindgen2 built from the same PS5_Mesa revision), meson and ninja on PATH. Python 3 standard library only."""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = HERE.parent
ROOT = DRIVER.parent.parent
PATCHES = DRIVER / 'ps5' / 'mesa-patches'
NX = Path(os.environ.get('NX', '/Volumes/Working/Git/nx'))
LLVM = Path(os.environ.get('LLVM_BIN', '/opt/homebrew/opt/llvm@21/bin'))

# ---- the recipe (gfx/driver/README.md "Driver source recipe")
UPSTREAM = 'https://github.com/mihawk-99/PS5_Mesa.git'
BASE_REV = '0f86253f674c425052948eb3cb116c81e646a734'   # PS5_Mesa main, 2026-11-10
# The tree the ten patches give on BASE_REV: the tree of ps5-grapnel's 0fcc39ed92e in the local PS5_Mesa clone, which
# radv-local/grapnel/libvulkan_radeon.ps5.a (the archive DKB and Orbitals link) was built from on 2026-11-28.
TREE = 'd2390ae5c304fade630184bfdeceaae4f589786f'
BUILD_ID = 'b6df0e3830fbc17704a845c47cfeda643d2e75e0'   # the shader cache key; the Mac host model uses the same
ARCHIVE_SHA256 = 'e9b44771be7812664e1680c49ab765c7b9de08c80eb3055bfe1e052daa15fb8c'   # radv-local/grapnel's
ARCHIVE_DEFAULT = NX / 'ps5' / 'radv-local' / 'grapnel' / 'libvulkan_radeon.ps5.a'
MESON_OPTIONS = [
    '-Dbuildtype=debugoptimized', '-Dvulkan-drivers=amd', '-Dgallium-drivers=', '-Dplatforms=', '-Dradv-winsys=ps5',
    '-Dllvm=disabled', '-Damd-use-llvm=false', '-Dvideo-codecs=', '-Db_ndebug=true', '-Dglx=disabled',
    '-Degl=disabled', '-Dgbm=disabled', '-Dopengl=false', '-Dgles1=disabled', '-Dgles2=disabled',
    '-Dvalgrind=disabled', '-Dlibunwind=disabled', '-Dzstd=disabled', '-Dzlib=enabled', '-Dforce_fallback_for=zlib',
    '-Dexpat=disabled', '-Dxmlconfig=disabled', '-Dshader-cache=enabled', '-Dbuild-tests=false', '-Dvulkan-layers=',
    '-Dtools=', '-Dmesa-clc=system',
    # (patch 0009's override: the archive keeps the stock base, so its bytes are the tested archive's; the region
    # step moves it)
    '-Dc_args=-DRADV_PS5_REGION_BASE_OVERRIDE=0x4000000000',
    f'-Dradv-build-id={BUILD_ID}',
]

# ---- the region (patch-radv-region.py of DKB @ 465a0f1 and patch_radv_region.py of Orbitals, one script)
STOCK = 0x4000000000
OLD_WINDOW = 0x8000000000
REGION_SIZE = 0x4000000000
GRANULE = 0x200000
MAP_END = 0xFC00000000
M = 2 ** 64


def tool(name):
    return str(LLVM / name)


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def immediates(base):
    """The three 64-bit immediates of radv_ps5_platform.c's object that hold the base (driver_ps5.h
    cg_ps5_region_immediates): base, -base, base - 1."""
    return [base % M, (-base) % M, (base - 1) % M]


def check_base(base):
    if base % GRANULE or base < 1 << 38 or base + REGION_SIZE > MAP_END:
        sys.exit(f'radv_build.py: region base {base:#x} is not 2 MiB aligned, is below 2^38, or ends past {MAP_END:#x}')


def region_member(archive):
    names = [m for m in run([tool('llvm-ar'), 't', archive], capture_output=True, text=True).stdout.split()
             if 'radv_ps5_platform' in m]
    if len(names) != 1:
        sys.exit(f'radv_build.py: {archive}: expected one radv_ps5_platform member, found {names}')
    return names[0]


def text_sections(obj):
    out = run([tool('llvm-readelf'), '-S', '-W', obj], capture_output=True, text=True).stdout
    res = []
    for line in out.splitlines():
        m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9a-f]+\s+([0-9a-f]+)\s+([0-9a-f]+)', line)
        if m and m.group(1).startswith('.text'):
            res.append((m.group(1), int(m.group(2), 16), int(m.group(3), 16)))
    return res


def rewrite(data, sections, old, new):
    """Rewrites old's immediates into new's, section by section; returns {(section, old value): count}. The size
    function radv_ps5_vrange_space_bytes keeps old[0] when old is the stock base (256 GiB is 0x40_0000_0000 too)."""
    counts = {}
    swap = dict(zip(immediates(old), immediates(new)))
    for name, off, size in sections:
        keep_size = name.endswith('radv_ps5_vrange_space_bytes')
        for o, r in swap.items():
            if keep_size and o == REGION_SIZE:
                continue
            pat = o.to_bytes(8, 'little')
            i = data.find(pat, off, off + size)
            while i >= 0:
                data[i:i + 8] = r.to_bytes(8, 'little')
                counts[(name, o)] = counts.get((name, o), 0) + 1
                i = data.find(pat, i + 8, off + size)
    return counts


def count_base(obj, base):
    """How many times base's immediates appear in the object's .text sections (the size function's own one apart)."""
    data = bytearray(Path(obj).read_bytes())
    return sum(rewrite(data, text_sections(obj), base, base).values())


def patch_region(src, dst, new, old=STOCK, rename=True, member=True):
    check_base(new)
    src, dst = Path(src).resolve(), Path(dst).resolve()
    with tempfile.TemporaryDirectory(dir=dst.parent) as d:
        name = region_member(src)
        run([tool('llvm-ar'), 'x', src, name], cwd=d)
        obj = Path(d) / name
        data = bytearray(obj.read_bytes())
        counts = rewrite(data, text_sections(obj), old, new)
        for (sec, o), v in sorted(counts.items()):
            print(f'  {sec:55s} {o:#x} x{v}')
        if sum(counts.values()) < 6:
            sys.exit(f'radv_build.py: only {sum(counts.values())} immediates of base {old:#x} found (expected 7): '
                     'not the archive this recipe knows')
        obj.write_bytes(data)
        tmp = dst.with_suffix('.tmp.a')
        shutil.copyfile(src, tmp)
        run([tool('llvm-ar'), 'r', tmp, obj])
        if rename:
            # (Mesa's own vk_sync_finish, which RADV calls, shares its name with DKB's runtime/vk_sync.c and an
            # Orbitals function: Mesa's is renamed, as both link scripts did)
            run([tool('llvm-objcopy'), '--redefine-sym', 'vk_sync_finish=mesa_vk_sync_finish', tmp])
        if member:
            asm = Path(d) / 'cg_radv_region.s'
            asm.write_text('.section .rodata.cg_ps5_radv_region_base,"a",@progbits\n.globl cg_ps5_radv_region_base\n'
                           '.type cg_ps5_radv_region_base,@object\n.size cg_ps5_radv_region_base,8\n.balign 8\n'
                           f'cg_ps5_radv_region_base:\n.quad {new:#x}\n')
            run([tool('llvm-mc'), '-triple=x86_64-sie-ps5', '-filetype=obj', '-o', Path(d) / 'cg_radv_region.o', asm])
            run([tool('llvm-ar'), 'r', tmp, Path(d) / 'cg_radv_region.o'])
        tmp.replace(dst)
    left = count_base_in_archive(dst, old) if new != old else None
    print(f'radv_build.py: wrote {dst} (region {new:#x}' +
          (f'; immediates of {old:#x} left: {left}, the size in vrange_space_bytes: 1)' if left is not None else ')'))


def count_base_in_archive(archive, base):
    with tempfile.TemporaryDirectory(dir=Path(archive).parent) as d:
        name = region_member(archive)
        run([tool('llvm-ar'), 'x', archive, name], cwd=d)
        dis = run([tool('llvm-objdump'), '-d', '--no-show-raw-insn', Path(d) / name], capture_output=True,
                  text=True).stdout
        return len(re.findall(rf'\${base:#x}\b', dis))


def verify(archive):
    with tempfile.TemporaryDirectory() as d:   # (TMPDIR: keep it off a full system disk)
        name = region_member(archive)
        run([tool('llvm-ar'), 'x', Path(archive).resolve(), name], cwd=d)
        obj = Path(d) / name
        found = {b: count_base(obj, b) for b in (STOCK, OLD_WINDOW, 0x1100000000)}
    for b, n in found.items():
        print(f'  base {b:#014x}: {n} immediates')
    best = max(found, key=found.get)
    print(f'radv_build.py: {archive}: region base {best:#x}' if found[best] >= 6 else
          f'radv_build.py: {archive}: no known region base')
    return best if found[best] >= 6 else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def patches():
    ps = sorted(PATCHES.glob('0*.patch'))
    if len(ps) != 10:
        sys.exit(f'radv_build.py: expected 10 patches in {PATCHES}, found {len(ps)}')
    return ps


def provenance(out, archive, src_desc, region):
    lines = [f'source: PS5_Mesa {BASE_REV} ({UPSTREAM}) + gfx/driver/ps5/mesa-patches 0001-0010 (tree {TREE})',
             f'build id: {BUILD_ID}', f'input: {src_desc}', f'region: {region:#x}',
             f'archive sha256: {sha256(archive)}']
    lines += [f'patch {p.name}: sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}' for p in patches()]
    (out / 'PROVENANCE.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:5]))


def parse_region(s):
    return {'old-window': OLD_WINDOW, 'stock': STOCK}.get(s) or int(s, 0)


def shared_clone(mesa, dst, checkout):
    if dst.exists():
        shutil.rmtree(dst)
    run(['git', 'clone', '-q', '--shared', '--no-checkout', mesa, dst])
    if checkout:
        run(['git', '-C', dst, 'checkout', '-q', '--detach', BASE_REV])


def cmd_check_tree(a, out):
    work = out / 'tree-check'
    shared_clone(a.mesa, work, checkout=False)
    run(['git', '-C', work, 'read-tree', BASE_REV])
    for p in patches():
        run(['git', '-C', work, 'apply', '--cached', p])
    tree = run(['git', '-C', work, 'write-tree'], capture_output=True, text=True).stdout.strip()
    shutil.rmtree(work)
    print(f'radv_build.py: tree {tree} ({"the recipe" if tree == TREE else "NOT the recipe: " + TREE})')
    return tree == TREE


def cmd_build(a, out):
    src, bld = out / 'src', out / 'build'
    shared_clone(a.mesa, src, checkout=True)
    for p in patches():
        run(['git', '-C', src, 'apply', '--index', p])
    tree = run(['git', '-C', src, 'write-tree'], capture_output=True, text=True).stdout.strip()
    if tree != TREE:
        sys.exit(f'radv_build.py: the patched tree is {tree}, not the recipe\'s {TREE}')
    sdk = Path(os.environ.get('PS5_SDK', NX / 'ps5' / 'sdk-ps5'))
    vk = Path(os.environ.get('PS5_VULKAN', NX / 'ps5' / 'PS5_Vulkan'))
    clc = Path(os.environ.get('CLC_BIN', '/Volumes/Working/tools/clc-bin'))
    consts = out / 'constants.ini'
    consts.write_text(f"[constants]\nsdk = '{sdk}'\n")
    env = dict(os.environ, PATH=f'{clc}{os.pathsep}{os.environ["PATH"]}')
    if not (bld / 'build.ninja').exists():
        run(['meson', 'setup', bld, src, *MESON_OPTIONS, f'--cross-file={consts}',
             f'--cross-file={vk / "tooling" / "radv" / "ps5-cross.ini"}'], env=env)
    run(['ninja', '-C', bld, '-j', str(a.jobs), 'src/amd/vulkan/libvulkan_radeon.a'], env=env)
    return bld / 'src' / 'amd' / 'vulkan' / 'libvulkan_radeon.a'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('recipe', 'check-tree', 'build', 'fetch', 'patch-region', 'verify'))
    ap.add_argument('args', nargs='*')
    ap.add_argument('--out', type=Path, default=ROOT / 'build' / 'ps5' / 'radv')
    ap.add_argument('--region', type=parse_region, default=OLD_WINDOW)
    ap.add_argument('--mesa', type=Path, default=NX / 'ps5' / 'PS5_Mesa', help='a PS5_Mesa clone that has BASE_REV')
    ap.add_argument('--archive', type=Path, default=ARCHIVE_DEFAULT)
    ap.add_argument('--any-archive', action='store_true', help='fetch: accept an archive of another SHA-256')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'recipe':
        print(f'PS5_Mesa {BASE_REV} ({UPSTREAM})')
        for p in patches():
            print(f'  + {p.name}')
        print(f'tree {TREE}\nbuild id {BUILD_ID}\nmeson {" ".join(MESON_OPTIONS)}\nprebuilt {ARCHIVE_DEFAULT} '
              f'sha256 {ARCHIVE_SHA256}')
        return
    if a.cmd == 'verify':
        sys.exit(0 if verify(a.args[0] if a.args else a.archive) else 1)
    if a.cmd == 'patch-region':
        if len(a.args) != 3:
            sys.exit('usage: radv_build.py patch-region IN.a OUT.a BASE')
        patch_region(a.args[0], a.args[1], parse_region(a.args[2]))
        return
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == 'check-tree':
        sys.exit(0 if cmd_check_tree(a, out) else 1)
    if a.cmd == 'build':
        archive, desc = cmd_build(a, out), f'built from {a.mesa} into {out / "build"}'
    else:
        archive = a.archive.resolve()
        digest = sha256(archive)
        if digest != ARCHIVE_SHA256 and not a.any_archive:
            sys.exit(f'radv_build.py: {archive} has SHA-256 {digest}, not the recipe\'s {ARCHIVE_SHA256} '
                     '(--any-archive takes it anyway)')
        desc = f'prebuilt {archive} (sha256 {digest})'
    dst = out / 'libvulkan_radeon.ps5.a'
    stamp = out / 'libvulkan_radeon.ps5.a.stamp'
    key = f'v1 {archive} {archive.stat().st_mtime_ns} {a.region:#x}'
    if dst.exists() and stamp.exists() and stamp.read_text() == key:
        print(f'radv_build.py: {dst} is current')
        return
    patch_region(archive, dst, a.region)
    stamp.write_text(key)
    provenance(out, dst, desc, a.region)


if __name__ == '__main__':
    main()
