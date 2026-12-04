# Native store marks for Windows HOS

A game build that uses software write tracking needs a fully marked lift and matching native writers.
Generate with `dirty_marks = true`, `dirty_marks_skip = "none"` and `dirty_marks_group = false`.
The generated `rt_abi.h` advertises that combination to HOS.

Build hostmark.c against the LLVM C headers and library matching the compiler that emits the bitcode.
The Orbitals experiment uses the LLVM 23 C API of its existing llvm-mingw toolchain. For each HOS
translation unit, blocklinear.cpp, vk_mem.cpp and vk_img.cpp, the game build performs three steps:

1. Compile with the usual target and optimization flags, `-DRT_HOST_STORES_MARKED=1 -emit-llvm -c`.
2. Run `hostmark input.bc marked.bc`.
3. Compile `marked.bc` to an object with the same target compiler and `-x ir -O2 -Xclang -disable-llvm-passes -c`.

The pass adds post-write calls for stores through pointers, atomic updates and memory intrinsics. A masked vector store or scatter publishes only its active lanes. It skips writes
to proven local allocations and static objects. A compare-and-swap reports a nonzero length only on success.
It cannot see writes inside a DLL or the kernel. Report borrowed output buffers at completion, after the last write,
including partial reads. A port that cannot account for a writable reservation must retain its OS watch.


The masked-store regression uses LLVM 23. With its tools on PATH and hostmark built as above, run from this directory:

```sh
llvm-as tests/masked.ll -o "$TMPDIR/masked.bc"
hostmark "$TMPDIR/masked.bc" "$TMPDIR/masked-out.bc"
clang "$TMPDIR/masked-out.bc" tests/masked.c -o "$TMPDIR/masked-test"
"$TMPDIR/masked-test"
```

The audit regression substitutes two OS snapshots. A delayed mark confirms the carried page. A permanently
absent mark counts as a miss. Both deliver the page. From the CradleKit root on macOS, after building the kit library:

```sh
clang -O2 -fvisibility=hidden -ffunction-sections -Wl,-dead_strip -Ihos/kernel -Ihos/core -Ihos/include \
    -Ilift/rt -Iinclude -Itests tools/softwatch/tests/audit.c build/darwin/libcradlekit.a \
    -framework CoreFoundation -o "$TMPDIR/audit-test"
"$TMPDIR/audit-test"
```
