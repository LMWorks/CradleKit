; SPDX-License-Identifier: GPL-3.0-or-later
declare void @llvm.masked.store.v4i64.p0(<4 x i64>, ptr, <4 x i1>)
define void @masked(ptr %p) {
  call void @llvm.masked.store.v4i64.p0(<4 x i64> <i64 1, i64 2, i64 3, i64 4>, ptr %p, <4 x i1> <i1 false, i1 true, i1 false, i1 true>)
  ret void
}
