# Native store marks for Windows and Linux HOS

A game build that uses software write tracking needs instrumented native writers and a compatible lifted ABI.
Under `WRITE_WATCH=auto` (the default), Windows and Linux without `userfaultfd` asynchronous write protection
(kernels older than 6.7) select software marks when built with them; Linux 6.7+ and macOS default to OS tracking
with `WRITE_WATCH=soft` as opt-in. Generate with `dirty_marks = true`, `dirty_marks_group = false`, a zero memory base, and
`dirty_marks_skip = "none"` or `"frame"`. Use `"frame"` only when the GPU never accesses the guest stack.
It omits marks on constant-offset SP and proven frame-pointer stores. Indexed stores retain their marks.
Both modes advertise `RT_SOFT_WATCH_MARKS` in `rt_abi.h`.

Build `hostmark.c` against the LLVM C headers and library matching the compiler that emits the bitcode. A Ninja
port can import `prepare_hostmark` from `tools/cradle_build.py` to validate the lifted ABI, find LLVM, and get the
rules and native writer list. The module instruments HOS C sources and the kit graphics writers that need the pass.
Include the game's own native sources that write GPU-visible guest memory through `game_sources`, or call
`hos_mark_guest_write` explicitly after those writes. For each instrumented translation unit the build does three
steps:

1. Compile with the usual target and optimization flags, `-DRT_HOST_STORES_MARKED=1 -emit-llvm -c`.
2. Run `hostmark input.bc marked.bc`.
3. Compile `marked.bc` to an object with the same target compiler and `-x ir -O2 -Xclang -disable-llvm-passes -c`.

The pass instruments stores through pointers, atomic updates and memory intrinsics. Unowned stores mark their pages inline. Writes to owned pages and late ownership publication use the runtime. A masked vector store or scatter marks only its active lanes. The pass skips writes to proven local allocations and static objects. A compare-and-swap reports a nonzero length only on success.
It cannot see writes inside a DLL or the kernel. Report borrowed output buffers at completion, after the last write,
including partial reads. A port that cannot account for a writable reservation must retain its OS watch.


With compatible LLVM tools on PATH and hostmark built as above, run the masked-store regression from this directory:

```sh
llvm-as tests/masked.ll -o "$TMPDIR/masked.bc"
hostmark "$TMPDIR/masked.bc" "$TMPDIR/masked-out.bc"
clang "$TMPDIR/masked-out.bc" tests/masked.c -o "$TMPDIR/masked-test"
"$TMPDIR/masked-test"
```

The lifted-store regression checks cross-page marking and a first publication between the data store and the mark. With x86-64 clang, run it from the repository root:

```sh
clang -O1 -fno-strict-aliasing -DPLAT_MIRROR_LOCAL_FENCE=0 -Ilift/rt -Iinclude \
    tools/softwatch/tests/lifted.c -o "$TMPDIR/lifted-test"
"$TMPDIR/lifted-test"
```

The HOS loop regression builds `cfg.c`, `ipc.c`, and `loader.c` through `mark-object`, including the verifier in
hostmark. From the repository root, run:

```sh
python3 tools/softwatch/tests/verify_hos.py /path/to/hostmark clang
```

Pass target and sysroot flags after `clang` to exercise a cross-compiler configuration.

The audit regression substitutes two OS snapshots. A delayed mark confirms the carried page. A permanently
absent mark counts as a miss. Both deliver the page. From the CradleKit root on macOS, after building the kit library:

```sh
clang -O2 -fvisibility=hidden -ffunction-sections -Wl,-dead_strip -Ihos/kernel -Ihos/core -Ihos/include \
    -Ilift/rt -Iinclude -Itests tools/softwatch/tests/audit.c build/darwin/libcradlekit.a \
    -framework CoreFoundation -o "$TMPDIR/audit-test"
"$TMPDIR/audit-test"
```
