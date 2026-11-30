// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from LAS Recomp runtime/simd_fp.h @ da35b83 (MIT, Copyright (c) 2026 Peiikai).
// FP helpers for one precision; included twice by simd.h (F = s/float, d/double). No include guard.
// Scalar entry points take/return T, vector ones VT (all lanes; callers zero the unused half for Q=0).

#define FN(x) SIMD_CAT(x, F)
#define SGN ((U)1 << (NB - 1))
#define EXPM ((((U)1 << EB) - 1) << MB)
#define QB ((U)1 << (MB - 1))
#define DNAN (EXPM | QB)
#define MINN ((U)1 << MB) // smallest normal
#define VK(v) ((VT){} + (T)(v))
#define K(v) ((T)(v))

SI U FN(fb)(T x) { U u; memcpy(&u, &x, sizeof u); return u; }
SI T FN(fv)(U u) { T x; memcpy(&x, &u, sizeof x); return x; }
SI int FN(isnan)(U u) { return (u & ~SGN) > EXPM; }
SI int FN(issnan)(U u) { return FN(isnan)(u) && !(u & QB); }
SI int FN(isqnan)(U u) { return FN(isnan)(u) && (u & QB); }
SI int FN(isinf)(U u) { return (u & ~SGN) == EXPM; }
SI int FN(iszero)(U u) { return !(u & ~SGN); }
SI int FN(isden)(U u) { return !(u & EXPM) && (u & ~SGN); }
// The asm hides the float origin of u: LLVM turns the bit test into an FP class compare otherwise, and with
// MXCSR.DAZ set (FPCR.FZ) the host compare sees a denormal as zero. Same in FN(vflush).
SI T FN(flush)(T x) {
    U u = FN(fb)(x);
    __asm__("" : "+r"(u));
    return FN(fv)(FN(isden)(u) ? u & SGN : u);
}
// The bits of x, opaque to the compiler: a bit test on them is not turned into an FP compare, which the host's
// flush-to-zero (FPCR.FZ mirrored) would answer for a denormal as for zero (the same reason as in FN(flush)).
SI U FN(ob)(T x) {
    U u = FN(fb)(x);
    __asm__("" : "+r"(u));
    return u;
}
// FPCR.FZ input flush for helpers that run host FP (options.fpsr: a flushed input raises IDC).
#ifdef RT_FPSR
SI T FN(fz)(Cpu *c, T x) {
    if (!(c->fpcr & FPCR_FZ)) return x;
    if (__builtin_expect(FN(isden)(FN(ob)(x)), 0)) c->fpsr |= FPSR_IDC;
    return FN(flush)(x);
}
#else
SI T FN(fz)(Cpu *c, T x) { return c->fpcr & FPCR_FZ ? FN(flush)(x) : x; }
#endif
SI T FN(neg)(T x) { return FN(fv)(FN(fb)(x) ^ SGN); }

// FPProcessNaN(s): first signalling NaN (quietened), else first quiet NaN, else (invalid op) default NaN
SN T FN(nan1)(uint64_t fpcr, T a) {
    U x = FN(fb)(a);
    if (!(fpcr & FPCR_DN) && FN(isnan)(x)) return FN(fv)(x | QB);
    return FN(fv)(DNAN);
}
SN T FN(nan2)(uint64_t fpcr, T a, T b) {
    U x = FN(fb)(a), y = FN(fb)(b);
    if (!(fpcr & FPCR_DN)) {
        if (FN(issnan)(x)) return FN(fv)(x | QB);
        if (FN(issnan)(y)) return FN(fv)(y | QB);
        if (FN(isnan)(x)) return a;
        if (FN(isnan)(y)) return b;
    }
    return FN(fv)(DNAN);
}
SN T FN(nan3)(uint64_t fpcr, T a, T b, T d) {
    U x = FN(fb)(a), y = FN(fb)(b), z = FN(fb)(d);
    if (!(fpcr & FPCR_DN)) {
        if (FN(issnan)(x)) return FN(fv)(x | QB);
        if (FN(issnan)(y)) return FN(fv)(y | QB);
        if (FN(issnan)(z)) return FN(fv)(z | QB);
        if (FN(isnan)(x)) return a;
        if (FN(isnan)(y)) return b;
        if (FN(isnan)(z)) return d;
    }
    return FN(fv)(DNAN);
}

// The arithmetic itself, for scalars (KK = K) and vectors (KK = VK). MADD: a + b*d (a = addend).
// RECPS/RSQRTS get their first operand already negated (FPNeg happens before NaN processing).
#define FCALC(op, a, b, d, KK)                                                                       \
    ((op) == FOP_ADD ? (a) + (b) : (op) == FOP_SUB ? (a) - (b)                                     \
   : (op) == FOP_MUL || (op) == FOP_MULX ? (a) * (b) : (op) == FOP_NMUL ? -((a) * (b))              \
   : (op) == FOP_DIV ? (a) / (b) : (op) == FOP_ABD ? __builtin_elementwise_abs((a) - (b))          \
   : (op) == FOP_SQRT ? __builtin_elementwise_sqrt(a)                                              \
   : (op) == FOP_MADD ? __builtin_elementwise_fma(b, d, a)                                         \
   : (op) == FOP_RECPS ? __builtin_elementwise_fma(a, b, KK(2))                                    \
   : (op) == FOP_RSQRTS ? __builtin_elementwise_fma(a, b, KK(3)) * KK(0.5) : (a))

// Lanes whose fast result needs fixing: NaN results (NaN operand or invalid op), RSQRTS overflow.
#define FBAD(op, r) ((op) == FOP_RSQRTS ? ((r) != (r)) | (__builtin_elementwise_abs(r) == K(INFINITY)) : (r) != (r))

// (3 + a*b) / 2 with one rounding (a already negated): halve a normal operand first, so a product beyond
// the format's range (which the fast path rounds to inf, or to the largest normal when rounding down) is exact.
SN T FN(rsqrts)(T a, T b) {
    if (__builtin_elementwise_abs(a) >= FN(fv)(2 * MINN)) return __builtin_elementwise_fma(a * K(0.5), b, K(1.5));
    if (__builtin_elementwise_abs(b) >= FN(fv)(2 * MINN)) return __builtin_elementwise_fma(a, b * K(0.5), K(1.5));
    return __builtin_elementwise_fma(a, b, K(3)) * K(0.5);
}

// ARM result for a lane flagged by FBAD (operands already flushed).
SN T FN(fix)(uint64_t fpcr, int op, T a, T b, T d) {
    U x = FN(ob)(a), y = FN(ob)(b), z = FN(ob)(d);
    int nan = FN(isnan)(x) || FN(isnan)(y);
    switch (op) {
    case FOP_SQRT: return FN(nan1)(fpcr, a); // NaN in, or negative -> default NaN
    case FOP_MADD:
        if (FN(isnan)(x) || FN(isnan)(y) || FN(isnan)(z)) {
            if (FN(isqnan)(x) && ((FN(isinf)(y) && FN(iszero)(z)) || (FN(iszero)(y) && FN(isinf)(z))))
                return FN(fv)(DNAN);
            return FN(nan3)(fpcr, a, b, d);
        }
        return FN(fv)(DNAN);
    case FOP_MULX:
        if (!nan) return FN(fv)(((x ^ y) & SGN) | FN(fb)(K(2)));
        break;
    case FOP_RECPS:
        if (!nan) return K(2);
        break;
    case FOP_RSQRTS:
        if (!nan) {
            if ((FN(isinf)(x) && FN(iszero)(y)) || (FN(iszero)(x) && FN(isinf)(y))) return K(1.5);
            return FN(rsqrts)(a, b);
        }
        break;
    case FOP_NMUL: return FN(neg)(FN(nan2)(fpcr, a, b));
    case FOP_ABD: return FN(fv)(FN(fb)(FN(nan2)(fpcr, a, b)) & ~SGN);
    }
    return FN(nan2)(fpcr, a, b);
}

// FMAX/FMIN/FMAXNM/FMINNM (operands already flushed)
SI T FN(minmax)(uint64_t fpcr, int op, T a, T b) {
    U x = FN(fb)(a), y = FN(fb)(b);
    if (__builtin_expect(FN(isnan)(x) || FN(isnan)(y), 0)) {
        if (op == FOP_MAXNM || op == FOP_MINNM) {
            if (FN(isqnan)(x) && !FN(isnan)(y)) return b;
            if (FN(isqnan)(y) && !FN(isnan)(x)) return a;
        }
        return FN(nan2)(fpcr, a, b);
    }
    if (op == FOP_MAX || op == FOP_MAXNM) return a == b ? FN(fv)(x & y) : a > b ? a : b;
    return a == b ? FN(fv)(x | y) : a < b ? a : b;
}
#define FMINMAX(op) ((op) >= FOP_MAX && (op) <= FOP_MINNM)

// FPCR.FZ / RMode path: flush inputs, round in the FPCR mode, flush tiny results (tininess is detected
// before rounding on ARM: a result rounded up to the smallest normal is recomputed toward zero).
SN T FN(slow)(uint64_t fpcr, int op, T a, T b, T d) {
#pragma STDC FENV_ACCESS ON
    if (fpcr & FPCR_FZ) a = FN(flush)(a), b = FN(flush)(b), d = FN(flush)(d);
    if (FMINMAX(op)) return FN(minmax)(fpcr, op, a, b);
    simd_fpstate old = simd_rm_enter(fpcr);
    volatile T va = a, vb = b, vd = d;
    volatile T vr = op == FOP_RSQRTS ? FN(rsqrts)(va, vb) : FCALC(op, va, vb, vd, K);
    T r = vr;
    if (FBAD(op, r)) vr = FN(fix)(fpcr, op, a, b, d), r = vr;
    if ((fpcr & FPCR_FZ) && (FN(fb)(r) & ~SGN) <= MINN && !FN(iszero)(FN(fb)(r))) {
        if ((FN(fb)(r) & ~SGN) == MINN) {
            simd_rm_rz();
            volatile T vz = FCALC(op, va, vb, vd, K);
            if ((FN(fb)(vz) & ~SGN) < MINN) r = FN(fv)(FN(fb)(r) & SGN);
        } else {
            r = FN(fv)(FN(fb)(r) & SGN);
        }
    }
    simd_rm_leave(old);
    return r;
}

// Fast-path results that need a second look: FBAD lanes, and +-smallest normal. Under FZ the host runs with
// FTZ|DAZ, which flushes denormal inputs and tiny results like ARM, but x86 detects tininess after rounding:
// an exact result just below the smallest normal that rounds up to it is flushed on ARM only. The slow path
// decides both cases with the operands flushed.
#define FREDO(op, r) (FBAD(op, r) | (__builtin_elementwise_abs(r) == FN(fv)(MINN)))
// The complement of FREDO for every op but RSQRTS, as one compare: |r| ordered and not the smallest normal (LLVM folds
// it to fcmp one, a single ucomiss + jne for scalars and one vcmpps for vectors).
#define FOK(r) ((__builtin_elementwise_abs(r) < FN(fv)(MINN)) | (__builtin_elementwise_abs(r) > FN(fv)(MINN)))
SN T FN(redo)(uint64_t fpcr, int op, T a, T b, T d, T r) {
    if (fpcr & FPCR_FZ) return FN(slow)(fpcr, op, a, b, d);
    return FBAD(op, r) ? FN(fix)(fpcr, op, a, b, d) : r;
}

// Scalar FP op (constant op folds the selection). RMode = nearest runs on the host, with or without FZ.
SI T FN(op_fpcr)(uint64_t fpcr, int op, T a, T b, T d) {
    if (simd_directed_fpcr(fpcr)) return FN(slow)(fpcr, op, a, b, d);
    if (FMINMAX(op)) {
        if (fpcr & FPCR_FZ) a = FN(flush)(a), b = FN(flush)(b);
        return FN(minmax)(fpcr, op, a, b);
    }
    T r = FCALC(op, a, b, d, K);
    if (__builtin_expect(op == FOP_RSQRTS ? FREDO(op, r) : !FOK(r), 0)) r = FN(redo)(fpcr, op, a, b, d, r);
    return r;
}
#ifdef RT_FPSR
// options.fpsr: the bits of one operation (the comment above simd_fe_begin in simd.h). Cold: only reached when the
// result alone does not show that IXC, already set, is all it can have raised.
SN uint32_t FN(fl)(uint64_t fpcr, int op, T a, T b, T d) {
#pragma STDC FENV_ACCESS ON
    uint32_t f = 0;
    int madd = op == FOP_MADD, unary = op == FOP_SQRT;
    if (fpcr & FPCR_FZ) {
        if (FN(isden)(FN(ob)(a)) || (!unary && FN(isden)(FN(ob)(b))) || (madd && FN(isden)(FN(ob)(d)))) f |= FPSR_IDC;
        a = FN(flush)(a), b = FN(flush)(b), d = FN(flush)(d);
    }
    U x = FN(ob)(a), y = FN(ob)(b), z = FN(ob)(d);
    int nan = FN(isnan)(x) || (!unary && FN(isnan)(y)) || (madd && FN(isnan)(z));
    if (FN(issnan)(x) || (!unary && FN(issnan)(y)) || (madd && FN(issnan)(z))) return f | FPSR_IOC;
    if (FMINMAX(op)) return f;
    if (nan) {   // quiet NaNs propagate silently, but for the addend of an invalid product (FPMulAdd)
        if (madd && FN(isqnan)(x) && ((FN(isinf)(y) && FN(iszero)(z)) || (FN(iszero)(y) && FN(isinf)(z))))
            f |= FPSR_IOC;
        return f;
    }
    if ((op == FOP_MULX || op == FOP_RECPS || op == FOP_RSQRTS) &&
        ((FN(isinf)(x) && FN(iszero)(y)) || (FN(iszero)(x) && FN(isinf)(y))))
        return f;   // the defined results 2, 2, 1.5: no exception
    simd_fe s = simd_fe_begin(fpcr);
    volatile T va = a, vb = b, vd = d;
    volatile T vr = op == FOP_RSQRTS ? FN(rsqrts)(va, vb) : FCALC(op, va, vb, vd, K);
    uint32_t h = simd_fe_end(s);
    T r = vr;
    f |= h & (FPSR_IOC | FPSR_DZC);
    if (h & (FPSR_IOC | FPSR_DZC)) return f;
    int inexact = !!(h & FPSR_IXC);
    U m = FN(fb)(r) & ~SGN;
    // tiny before rounding: below the smallest normal, or rounded up to it from below (decided toward zero)
    int tiny = (m < MINN && (m || inexact));
    if (!tiny && m == MINN && inexact) {
        simd_fe z2 = simd_fe_begin(fpcr | FPCR_RM);
        volatile T vz = op == FOP_RSQRTS ? FN(rsqrts)(va, vb) : FCALC(op, va, vb, vd, K);
        simd_fe_end(z2);
        tiny = (FN(fb)(vz) & ~SGN) < MINN;
    }
    if (tiny && (fpcr & FPCR_FZ)) return f | FPSR_UFC;   // flushed to zero: underflow alone
    if (inexact) f |= FPSR_IXC | (tiny ? FPSR_UFC : 0);
    return f | (h & FPSR_OFC);
}
// Nothing but IXC can have been raised, and IXC already is: finite operands not flushed, a finite result above the
// smallest normal in magnitude (or an exact zero sum), round to nearest (directed rounding saturates on overflow).
SI int FN(fquiet)(Cpu *c, int op, T a, T b, T d, T r) {
    uint64_t fpcr = c->fpcr;
    if (!(c->fpsr & FPSR_IXC) || (fpcr & FPCR_RM)) return 0;
    T ar = __builtin_elementwise_abs(r);
    if (!(ar > FN(fv)(MINN) && ar < K(INFINITY)) &&
        !(ar == K(0) && (op == FOP_ADD || op == FOP_SUB || op == FOP_ABD)))
        return 0;
    if (FMINMAX(op) || (fpcr & FPCR_FZ)) {   // NaN operands, IDC: flushed or compared operands
        if (FN(isnan)(FN(fb)(a)) || FN(isnan)(FN(fb)(b))) return 0;
        if ((fpcr & FPCR_FZ) && (FN(isden)(FN(ob)(a)) || FN(isden)(FN(ob)(b)) || FN(isden)(FN(ob)(d)))) return 0;
    }
    return 1;
}
static __attribute__((noinline, cold)) void FN(op_fl)(Cpu *c, int op, T a, T b, T d, T r) {
    if (!FN(fquiet)(c, op, a, b, d, r)) c->fpsr |= FN(fl)(c->fpcr, op, a, b, op == FOP_MADD ? d : 0);
}
SI T FN(op)(Cpu *c, int op, T a, T b, T d) {
    T r = FN(op_fpcr)(c->fpcr, op, a, b, d);
    // inline, the common case of fquiet: IXC set, round to nearest without FZ, a finite result above the smallest
    // normal; everything else out of line
    T ar = __builtin_elementwise_abs(r);
    if (__builtin_expect(!(c->fpsr & FPSR_IXC) || (c->fpcr & (FPCR_RM | FPCR_FZ)) || FMINMAX(op) ||
                         !(ar > FN(fv)(MINN) && ar < K(INFINITY)), 0))
        FN(op_fl)(c, op, a, b, op == FOP_MADD ? d : 0, r);
    return r;
}
#else
SI T FN(op)(Cpu *c, int op, T a, T b, T d) { return FN(op_fpcr)(c->fpcr, op, a, b, d); }
#endif

SN VT FN(vslow)(uint64_t fpcr, int op, VT a, VT b, VT d) {
    VT r;
    for (int i = 0; i < NL; i++) r[i] = FN(op_fpcr)(fpcr, op, a[i], b[i], d[i]);
    return r;
}

SI VTU FN(vsel)(VTS m, VTU x, VTU y) { return (x & (VTU)m) | (y & ~(VTU)m); }

SI VT FN(vflush)(VT a) {
    VTU u = (VTU)a;
    __asm__("" : "+x"(u));
    VTU mag = u & ~((VTU){} + SGN);
    VTS den = (mag != 0) & ((u & EXPM) == 0);
    return (VT)FN(vsel)(den, u & SGN, u);
}

// Vector FP op: native lanes; any lane FREDO flags (or FPCR.RMode) reruns all lanes through the scalar path.
SI VT FN(vop)(Cpu *c, int op, VT a, VT b, VT d) {
    uint64_t fpcr = c->fpcr;
    if (simd_directed_fpcr(fpcr)) return FN(vslow)(fpcr, op, a, b, d);
    VT r;
    if (FMINMAX(op)) {
        if (fpcr & FPCR_FZ) a = FN(vflush)(a), b = FN(vflush)(b);
        if (__builtin_expect(__builtin_reduce_or((a != a) | (b != b)) != 0, 0)) return FN(vslow)(fpcr, op, a, b, d);
        VTU x = (VTU)a, y = (VTU)b;
        if (op == FOP_MAX || op == FOP_MAXNM)
            r = (VT)FN(vsel)(a > b, x, FN(vsel)(a == b, x & y, y));
        else
            r = (VT)FN(vsel)(a < b, x, FN(vsel)(a == b, x | y, y));
        return r;
    }
    r = FCALC(op, a, b, d, VK);
    if (__builtin_expect(op == FOP_RSQRTS ? __builtin_reduce_or(FREDO(op, r)) != 0 : __builtin_reduce_and(FOK(r)) == 0, 0))
        return FN(vslow)(fpcr, op, a, b, d);
    return r;
}

SI VT FN(vfz)(Cpu *c, VT a) { return c->fpcr & FPCR_FZ ? FN(vflush)(a) : a; }
#ifdef RT_FPSR
// options.fpsr: a vector op's bits from its Q lanes (the others hold zeros of the 64-bit form)
static __attribute__((noinline, cold)) void FN(vopq_fl)(Cpu *c, int op, int Q, VT a, VT b, VT d, VT r) {
    int nl = Q ? NL : NL / 2;
    for (int i = 0; i < nl; i++)
        if (!FN(fquiet)(c, op, a[i], b[i], op == FOP_MADD ? d[i] : 0, r[i]))
            c->fpsr |= FN(fl)(c->fpcr, op, a[i], b[i], op == FOP_MADD ? d[i] : 0);
}
SI VT FN(vopq)(Cpu *c, int op, int Q, VT a, VT b, VT d) {
    VT r = FN(vop)(c, op, a, b, d);
    // quiet when IXC is set, FPCR is round to nearest without FZ (no operand flushed), and every lane's result is
    // finite above the smallest normal (the upper lanes of the 64-bit form hold zeros: counted as quiet there)
    VT ar = __builtin_elementwise_abs(r);
    VTS ok = (ar > VK(FN(fv)(MINN))) & (ar < VK(INFINITY));
    for (int i = Q ? NL : NL / 2; i < NL; i++) ok[i] = -1;
    if (__builtin_expect(!(c->fpsr & FPSR_IXC) || (c->fpcr & (FPCR_RM | FPCR_FZ)) || FMINMAX(op) ||
                         __builtin_reduce_and(ok) == 0, 0))
        FN(vopq_fl)(c, op, Q, a, b, d, r);
    return r;
}
// compares: IOC for a signalling NaN, for any NaN when the compare signals (FCMPE, FCMGE/GT, FACGE/GT); IDC
SI void FN(cmpfl)(Cpu *c, T a, T b, int sig) {
    U x = FN(ob)(a), y = FN(ob)(b);
    if (__builtin_expect(FN(isnan)(x) || FN(isnan)(y), 0) && (sig || FN(issnan)(x) || FN(issnan)(y)))
        c->fpsr |= FPSR_IOC;
    if ((c->fpcr & FPCR_FZ) && (FN(isden)(x) || FN(isden)(y))) c->fpsr |= FPSR_IDC;
}
#define FPSR_CMP(c, a, b, sig) FN(cmpfl)(c, a, b, sig)
#else
#define FPSR_CMP(c, a, b, sig) ((void)0)
#endif

// ---- compares
// On x86-64, rt_fpcr_sync keeps MXCSR.DAZ == FPCR.FZ so host SSE/AVX compares already flush denormal inputs to zero in
// hardware. Expressing NZCV directly as bitfields avoids branches and lets LLVM fold fc_nz(cmp_s(...), cc).
// The empty asm hides the operands' values: Apple clang 21 (-O1, -fdenormal-fp-math=dynamic) folds `x == 0.0` with a
// constant zero into an integer test of x's bits, which ignores MXCSR.DAZ, so FCMP Dn, #0.0 of a denormal with FPCR.FZ
// set came out "not equal" (tests/flags_check.py on x86-64, 29/11/2026). The asm emits no instruction.
#define SIMD_OPAQUE_FP(a, b) __asm__("" : "+x"(a), "+x"(b))
SI uint64_t FN(cmp)(Cpu *c, T a, T b) { // FCMP NZCV
    FPSR_CMP(c, a, b, 0);
#if !(defined(__x86_64__) || defined(_M_X64))
    a = FN(fz)(c, a), b = FN(fz)(c, b);
#else
    (void)c;
    SIMD_OPAQUE_FP(a, b);
#endif
    return ((uint64_t)(a < b) << 31) | ((uint64_t)(a == b) << 30) |
           ((uint64_t)!(a < b) << 29) | ((uint64_t)!(a <= b || a > b) << 28);
}
#ifdef RT_FPSR
SI uint64_t FN(cmpe)(Cpu *c, T a, T b) { // FCMPE, FCCMPE (options.fpsr): FCMP that signals on a quiet NaN too
    FPSR_CMP(c, a, b, 1);
    return FN(cmp)(c, a, b);
}
#endif
// FCMEQ/FCMGE/FCMGT/FACGE/FACGT (op 0..4)
SI VTU FN(vcmp)(Cpu *c, int op, VT a, VT b) {
#ifdef RT_FPSR
    for (int i = 0; i < NL; i++) FPSR_CMP(c, a[i], b[i], op != 0);
#endif
#if !(defined(__x86_64__) || defined(_M_X64))
    a = FN(vfz)(c, a), b = FN(vfz)(c, b);
#else
    (void)c;
#endif
    if (op >= 3) a = __builtin_elementwise_abs(a), b = __builtin_elementwise_abs(b);
    switch (op) {
    case 0: return (VTU)(a == b);
    case 1: case 3: return (VTU)(a >= b);
    default: return (VTU)(a > b);
    }
}

// ---- rounding to integral (FRINT*): rm 0 N, 1 P, 2 M, 3 Z, 4 A; 5 X / 6 I = FPCR mode
// roundeven = ties-to-even independent of FPCR.RMode (frintn on AArch64, roundss/sd on SSE4.1+; no CRT call)
#ifndef SIMD_ROUNDEVEN
#if (defined(__aarch64__) || defined(__SSE4_1__)) && defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_roundeven)
#define SIMD_ROUNDEVEN(x) __builtin_elementwise_roundeven(x)
#endif
#endif
#ifndef SIMD_ROUNDEVEN
#define SIMD_ROUNDEVEN(x) __builtin_elementwise_rint(x)
#endif
#endif
SI T FN(rnd)(T x, int rm) {
    switch (rm) {
    case 0: return SIMD_ROUNDEVEN(x);
    case 1: return __builtin_elementwise_ceil(x);
    case 2: return __builtin_elementwise_floor(x);
    case 3: return __builtin_elementwise_trunc(x);
    default: return __builtin_elementwise_round(x);
    }
}
SI T FN(frint)(Cpu *c, T x, int rm) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(RT_FPSR)
    if (rm == 4) x = FN(fz)(c, x);   // vroundss/sd obeys MXCSR.DAZ; roundf/round may not
#else
    x = FN(fz)(c, x);   // (options.fpsr: always, for IDC)
#endif
    int exact = rm == 5;   // FRINTX: inexact raises IXC
    if (rm >= 5) rm = (int)((c->fpcr >> 22) & 3);
    T r = FN(rnd)(x, rm);
    if (__builtin_expect(r != r, 0)) {
#ifdef RT_FPSR
        if (FN(issnan)(FN(fb)(x))) c->fpsr |= FPSR_IOC;
#endif
        r = FN(nan1)(c->fpcr, x);
    }
#ifdef RT_FPSR
    else if (exact && r != x) c->fpsr |= FPSR_IXC;
#endif
    (void)exact;
    return r;
}
SI VT FN(vfrint)(Cpu *c, VT x, int rm) {
#ifdef RT_FPSR
    {   // options.fpsr: lane by lane through frint (IDC, IOC, FRINTX's IXC)
        VT r;
        for (int i = 0; i < NL; i++) r[i] = FN(frint)(c, x[i], rm);
        return r;
    }
#endif
#if defined(__x86_64__) || defined(_M_X64)
    if (rm == 4) x = FN(vfz)(c, x);
#else
    x = FN(vfz)(c, x);
#endif
    if (rm >= 5) rm = (int)((c->fpcr >> 22) & 3);
    VT r;
    switch (rm) {
    case 0: r = SIMD_ROUNDEVEN(x); break;
    case 1: r = __builtin_elementwise_ceil(x); break;
    case 2: r = __builtin_elementwise_floor(x); break;
    case 3: r = __builtin_elementwise_trunc(x); break;
    default: r = __builtin_elementwise_round(x); break;
    }
    if (__builtin_expect(__builtin_reduce_or(r != r) != 0, 0)) {
        uint64_t fpcr = c->fpcr;
        for (int i = 0; i < NL; i++)
            if (r[i] != r[i]) r[i] = FN(nan1)(fpcr, x[i]);
    }
    return r;
}

// ---- FP -> integer (FCVT[NPMZA][SU], fixed point): saturating, NaN -> 0. ib = 32/64.
#ifdef RT_FPSR
// options.fpsr: NaN or out of range raise IOC (the result saturates), otherwise an inexact result IXC
#define FPSR_TOINT(bad, r, x) (c->fpsr |= (bad) ? FPSR_IOC : (r) != (x) ? FPSR_IXC : 0)
#else
#define FPSR_TOINT(bad, r, x) ((void)0)
#endif
SI uint64_t FN(toint)(Cpu *c, T x, int rm, int fbits, int ib, int uns) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(RT_FPSR)
    if (rm == 4) x = FN(fz)(c, x);
#else
    x = FN(fz)(c, x);
#endif
    if (fbits) x = x * (T)(1ull << (fbits - 1)) * K(2);
    T r = FN(rnd)(x, rm);
    if (r != r) {
        FPSR_TOINT(1, r, x);
        return 0;
    }
#ifdef RT_FPSR
    {
        T lo = uns ? K(0) : ib == 32 ? K(-2147483648.0) : K(-9223372036854775808.0);
        T hi = uns ? (ib == 32 ? K(4294967296.0) : K(18446744073709551616.0))
                   : (ib == 32 ? K(2147483648.0) : K(9223372036854775808.0));
        FPSR_TOINT(r < lo || r >= hi, r, x);
    }
#endif
    if (uns) {
        if (r <= K(0)) return 0;
        if (ib == 32) return r >= K(4294967296.0) ? 0xffffffffull : (uint32_t)r;
        return r >= K(18446744073709551616.0) ? ~0ull : (uint64_t)r;
    }
    if (ib == 32) return r >= K(2147483648.0) ? 0x7fffffffull : r < K(-2147483648.0) ? 0x80000000ull : (uint32_t)(int32_t)r;
    return r >= K(9223372036854775808.0) ? 0x7fffffffffffffffull : r < K(-9223372036854775808.0) ? 0x8000000000000000ull
                                                                                              : (uint64_t)(int64_t)r;
}

// ---- integer -> FP (SCVTF/UCVTF, fixed point), rounded in the FPCR mode
SN T FN(fromint_slow)(uint64_t fpcr, uint64_t v, int ib, int uns, int fbits) {
#pragma STDC FENV_ACCESS ON
    simd_fpstate old = simd_rm_enter(fpcr);
    volatile uint64_t vv = v;
    volatile T r;
    if (uns) r = ib == 32 ? (T)(uint32_t)vv : (T)vv;
    else r = ib == 32 ? (T)(int32_t)vv : (T)(int64_t)vv;
    simd_rm_leave(old);
    T x = r;
    if (fbits) x = x / (T)(1ull << (fbits - 1)) / K(2);
    return x;
}
#ifdef RT_FPSR
// options.fpsr: IXC when the integer does not convert exactly (the host's flag in the FPCR rounding mode)
SN uint32_t FN(fromint_fl)(uint64_t fpcr, uint64_t v, int ib, int uns) {
#pragma STDC FENV_ACCESS ON
    simd_fe s = simd_fe_begin(fpcr);
    volatile uint64_t vv = v;
    volatile T r;
    if (uns) r = ib == 32 ? (T)(uint32_t)vv : (T)vv;
    else r = ib == 32 ? (T)(int32_t)vv : (T)(int64_t)vv;
    (void)r;
    return simd_fe_end(s) & FPSR_IXC;
}
SI void FN(fromint_flags)(Cpu *c, uint64_t v, int ib, int uns) {
    uint64_t m = uns ? (ib == 32 ? (uint32_t)v : v) : (uint64_t)(ib == 32 ? (int64_t)(int32_t)v : (int64_t)v);
    if (!uns && (int64_t)m < 0) m = 0 - m;
    if (__builtin_expect(m >> (MB + 1), 0)) c->fpsr |= FN(fromint_fl)(c->fpcr, v, ib, uns);
}
#else
#define fromint_flags_s(c, v, ib, uns) ((void)0)
#define fromint_flags_d(c, v, ib, uns) ((void)0)
#endif
SI T FN(fromint)(Cpu *c, uint64_t v, int ib, int uns, int fbits) {
    uint64_t fpcr = c->fpcr;
    FN(fromint_flags)(c, v, ib, uns);
    if (__builtin_expect(fpcr & FPCR_RM, 0)) return FN(fromint_slow)(fpcr, v, ib, uns, fbits);
    T r;
    if (uns) r = ib == 32 ? (T)(uint32_t)v : (T)v;
    else r = ib == 32 ? (T)(int32_t)v : (T)(int64_t)v;
    if (fbits) r = r / (T)(1ull << (fbits - 1)) / K(2);
    return r;
}

// ---- reciprocal estimates (bit-exact ARMv8.0 pseudocode)
#ifdef RT_FPSR
#define FPSR_SET(bits) (c->fpsr |= (bits))
#else
#define FPSR_SET(bits) ((void)0)
#endif
SI T FN(recpe)(Cpu *c, T a) {
    U x = FN(fb)(FN(fz)(c, a)), s = x & SGN;
    if (FN(isnan)(x)) {
        if (FN(issnan)(x)) FPSR_SET(FPSR_IOC);
        return FN(nan1)(c->fpcr, a);
    }
    if (FN(isinf)(x)) return FN(fv)(s);
    if (FN(iszero)(x)) {
        FPSR_SET(FPSR_DZC);
        return FN(fv)(s | EXPM);
    }
    U mag = x & ~SGN;
    if (mag < ((U)1 << (MB - 2))) { // |x| < 2^(emin - 2): result overflows
        int rm = (c->fpcr >> 22) & 3;
        int inf = rm == 0 || (rm == 1 && !s) || (rm == 2 && s);
        FPSR_SET(FPSR_OFC | FPSR_IXC);
        return FN(fv)(s | (inf ? EXPM : EXPM - 1));
    }
    int64_t e = (int64_t)(mag >> MB);
    U frac = mag & (((U)1 << MB) - 1);
    if ((c->fpcr & FPCR_FZ) && e >= (int64_t)((1 << EB) - 3)) { // result would be tiny
        FPSR_SET(FPSR_UFC);
        return FN(fv)(s);
    }
    if (e == 0) {
        if (!(frac >> (MB - 1))) e = -1, frac = (frac << 2) & (((U)1 << MB) - 1);
        else frac = (frac << 1) & (((U)1 << MB) - 1);
    }
    int scaled = 256 | (int)(frac >> (MB - 8));
    int64_t re = (int64_t)((1 << EB) - 3) - e;
    U est = (U)simd_recip_tab[scaled - 256]; // 8 fraction bits
    U f = est << (MB - 8);
    if (re == 0) f = (f >> 1) | ((U)1 << (MB - 1));
    else if (re == -1) f = (f >> 2) | ((U)1 << (MB - 2)), re = 0;
    return FN(fv)(s | ((U)re << MB) | f);
}
SI T FN(rsqrte)(Cpu *c, T a) {
    U x = FN(fb)(FN(fz)(c, a)), s = x & SGN;
    if (FN(isnan)(x)) {
        if (FN(issnan)(x)) FPSR_SET(FPSR_IOC);
        return FN(nan1)(c->fpcr, a);
    }
    if (FN(iszero)(x)) {
        FPSR_SET(FPSR_DZC);
        return FN(fv)(s | EXPM);
    }
    if (s) {
        FPSR_SET(FPSR_IOC);
        return FN(fv)(DNAN);
    }
    if (FN(isinf)(x)) return K(0);
    int64_t e = (int64_t)(x >> MB);
    U frac = x & (((U)1 << MB) - 1);
    if (e == 0) {
        while (!(frac >> (MB - 1))) frac <<= 1, e--;
        frac = (frac << 1) & (((U)1 << MB) - 1);
    }
    int scaled = (e & 1) ? 128 | (int)(frac >> (MB - 7)) : 256 | (int)(frac >> (MB - 8));
    int64_t re = ((int64_t)(3 * ((1 << (EB - 1)) - 1) - 1) - e) / 2; // (380 - e) / 2, (3068 - e) / 2
    U est = (U)simd_rsqrt_tab[scaled - 128];
    return FN(fv)(((U)re << MB) | (est << (MB - 8)));
}
SI T FN(recpx)(Cpu *c, T a) {
    U x = FN(fb)(FN(fz)(c, a)), s = x & SGN;
    if (FN(isnan)(x)) {
        if (FN(issnan)(x)) FPSR_SET(FPSR_IOC);
        return FN(nan1)(c->fpcr, a);
    }
    if (!(x & EXPM)) return FN(fv)(s | (EXPM - MINN));
    return FN(fv)(s | (~x & EXPM));
}

// Function-local lazy FCMP helpers (cradlelift/flags.py, options.lazy_fcmp): keep the compared operands in Flags F so FCMP + B.cc / CSEL
// folds to a single host ucomiss/ucomisd + jcc/cmov instead of packing and unpacking NZCV. On x86-64, rt_fpcr_sync
// keeps MXCSR.DAZ == FPCR.FZ so host compares already flush denormal inputs in hardware (gen.py disables lazy FCMP in
// functions that execute MSR FPCR / rt_fpcr_sync).
SI void FN(ffcmp)(Flags *f, Cpu *c, T a, T b) {
    FPSR_CMP(c, a, b, 0);
#if !(defined(__x86_64__) || defined(_M_X64))
    a = FN(fz)(c, a), b = FN(fz)(c, b);
#else
    (void)c;
    SIMD_OPAQUE_FP(a, b);   // as in FN(cmp)
#endif
    f->FA = a;
    f->FB = b;
}
SI int FN(fc_fcmp)(const Flags *f, int cc) {
    T a = f->FA, b = f->FB;
    switch (cc) {
    case CC_EQ: return a == b;
    case CC_NE: return !(a == b);
    case CC_CS: case CC_PL: return !(a < b);
    case CC_CC: case CC_MI: return a < b;
    case CC_VS: return __builtin_isunordered(a, b);
    case CC_VC: return !__builtin_isunordered(a, b);
    case CC_HI: return !(a <= b);
    case CC_LS: return a <= b;
    case CC_GE: return a >= b;
    case CC_LT: return !(a >= b);
    case CC_GT: return a > b;
    default: return !(a > b);
    }
}
SI uint64_t FN(fnz_fcmp)(const Flags *f) {
    T a = f->FA, b = f->FB;
    return ((uint64_t)(a < b) << 31) | ((uint64_t)(a == b) << 30) |
           ((uint64_t)!(a < b) << 29) | ((uint64_t)__builtin_isunordered(a, b) << 28);
}

#undef SIMD_OPAQUE_FP
#undef FPSR_CMP
#undef FPSR_TOINT
#undef FPSR_SET
#undef FN
#undef SGN
#undef EXPM
#undef QB
#undef DNAN
#undef MINN
#undef VK
#undef K
