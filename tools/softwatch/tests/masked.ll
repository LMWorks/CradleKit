; SPDX-License-Identifier: GPL-3.0-or-later
declare void @llvm.masked.store.v4i64.p0(<4 x i64>, ptr, <4 x i1>)
define void @masked(ptr %p) {
  call void @llvm.masked.store.v4i64.p0(<4 x i64> <i64 1, i64 2, i64 3, i64 4>, ptr %p, <4 x i1> <i1 false, i1 true, i1 false, i1 true>)
  ret void
}

; The instrumenter splits the loop latch before and after the shared store. Its PHI must follow the new latch.
define void @scalar_loop(ptr %p) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 1, %entry ], [ %next, %loop ]
  %at = getelementptr i64, ptr %p, i64 %i
  %value = add i64 %i, 1
  store i64 %value, ptr %at
  %next = add i64 %i, 2
  %keep = icmp ult i64 %next, 4
  br i1 %keep, label %loop, label %done
done:
  ret void
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
define void @bulk(ptr %p, i64 %len) {
  call void @llvm.memset.p0.i64(ptr %p, i8 7, i64 %len, i1 false)
  ret void
}
