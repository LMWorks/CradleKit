# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from LAS Recomp tools/simd_c.py @ da35b83 (MIT, Copyright (c) 2026 Peiikai), through TotK Recomp, DKB Recomp
# and Orbitals (recomp/simd_c.py); merged here.
"""Portable C lowering of AArch64 FP / AdvSIMD / crypto / CRC32 instructions (lifter --simd=c).

Every encoding is decoded here at lift time and turned into C over the Cpu struct, calling the static
inline helpers in rt/simd.h with constant fields (sizes, lanes, ops), so clang folds the helpers'
switches. Covers ARMv8.0-A + Crypto + CRC32 (the Switch's Cortex-A57), and of the later classes what the games use
(UDOT/SDOT, FP16 FABS/FNEG); other unallocated or later-architecture encodings (FP16 arithmetic, RDM, FCMA, JSCVT,
...) raise Unsupported.

Each instruction is built as a cradlelift/sem.py tree (the IR backend lowers it); its C text is what this file wrote
as text before, byte for byte. Helper calls carry their result types from cradlelift/helpers.py.
"""
from . import helpers
from .lifter import (COND_NAMES, EA, REGS, Unsupported, W, X, XS, bits, extend_expr, guard_store, mark_node, offset, set_reg,
                     sext)
from .sem import (CPU, F32, F64, U8, U16, U32, U64, U128, VEC, Assign, Bin, Block, Call, Cast, Cond, Decl, Do, Field,
                  Index, Lane, Lit, Load, Paren, Select, Seq, Store, Sym, TName, Un, Var, VecLit, VFull, dec, hxl)


def H(name, *args):
    """A call of an rt/simd.h helper, typed from cradlelift/helpers.py."""
    return Call(name, list(args), helpers.result(name))


def lop(name, u=0):
    """A lane op (enum in rt/simd.h), with the unsigned flag."""
    return Sym(f'LOP_{name}' + (' | LOP_U' if u else ''))


def vu(sz):
    return ('vu8', 'vu16', 'vu32', 'vu64')[sz]


def vs(sz):
    return ('vs8', 'vs16', 'vs32', 'vs64')[sz]


def ut(sz):
    return ('uint8_t', 'uint16_t', 'uint32_t', 'uint64_t')[sz]


def VR(T, n):
    """VREG(T, n): V register n as the vector type T."""
    return Call('VREG', [TName(T), dec(n)], VEC[T])


def VQ(T, Q, n):
    """VQ(T, 0, n): the low half, the upper half zero; VREG when Q."""
    return VR(T, n) if Q else Call('VQ', [TName(T), dec(0), dec(n)], VEC[T])


def VWr(T, Q, d, e):
    """VW(T, Q, d, e); writes e to V register d, the upper half zero unless Q."""
    return Do(Call('VW', [TName(T), dec(Q), dec(d), e], None))


def V(view, n):
    """A scalar view of lane 0 (VS8..VS64, VSF32, VSF64) or the upper 64 bits (VHI64) of V register n."""
    return Call(view, [dec(n)], VIEW_T[view])


VIEW_T = {'VS8': U8, 'VS16': U16, 'VS32': U32, 'VS64': U64, 'VSF32': F32, 'VSF64': F64, 'VHI64': U64}


def fpset(name, d, e):
    """FP_SETS(d, e); / FP_SETD(d, e);: a float or double into V register d, the rest zero."""
    return Do(Call(name, [dec(d), e], None))


def cond(c):
    return Cond(c) if c < 14 else dec(1)


def vzero(T):
    return VecLit(T, [])


def gen(op, sz, ne, d, szd, offd, keep, n, szn, offn, m=-1, szm=0, offm=0, bidx=-1, bimm=0):
    return Do(H('sl_gen', CPU, op, *(dec(x) for x in (sz, ne, d, szd, offd, keep, n, szn, offn, m, szm, offm, bidx)),
                hxl(bimm)))


def same(op, sz, ne, d, n, m=-1, bimm=0, bidx=-1):
    """Lane-wise op, all operands the same size."""
    return gen(op, sz, ne, d, sz, 0, 0, n, sz, 0, m, sz, 0, bidx, bimm)


def lanes(Q, sz):
    return (8 << Q) >> sz


def shuf(T, a, b, idx):
    return Call('SHUF', [a, b] + [dec(i) for i in idx], VEC[T])


def u128(v):
    lo, hi = v & ((1 << 64) - 1), v >> 64
    return Paren(Bin('|', Bin('<<', Cast('u128', hxl(hi)), dec(64)), hxl(lo))) if hi else hxl(lo)


def ints(*xs):
    return [dec(x) for x in xs]


ONES = Un('~', Lit(0, '0ull', U64))   # ~0ull


def neg(F, x):
    return Call(f'neg_{F}', [x], F32 if F == 's' else F64)


def vneg(F, x):
    return Call(f'vneg_{F}', [x], VEC['vf32' if F == 's' else 'vf64'])


def svfop(F, fop, Q, d, a, b, c3):
    """SV_FOP_S(op, Q, d, a, b, c); / SV_FOP_D: a vector FP operation written to V register d."""
    return Do(Call(f'SV_FOP_{F.upper()}', [Sym(fop), dec(Q), dec(d), a, b, c3], None))


SIGN = {0: Lit(0x80000000, '0x80000000u', U32), 1: Lit(0x8000000000000000, '0x8000000000000000ull', U64)}


def lane0(d, e):
    """c->v[d] = (uint64_t)((e)[0]); the scalar form of a vector expression."""
    return Assign(VFull(d), Cast('uint64_t', Index(Paren(e), 0), paren=True))


def mask_ones(x):
    """(x) ? ~0ull : 0"""
    return Select(Paren(x), ONES, dec(0))


FT = {0: ('s', 'vf32', 'vu32', 'float', 'VSF32', 'VS32', 'FP_SETS'),
      1: ('d', 'vf64', 'vu64', 'double', 'VSF64', 'VS64', 'FP_SETD')}

FOP3 = {  # vector three-same FP: (U, a, opcode) -> FOP
    (0, 0, 0b11000): 'FOP_MAXNM', (0, 0, 0b11010): 'FOP_ADD', (0, 0, 0b11011): 'FOP_MULX',
    (0, 0, 0b11110): 'FOP_MAX', (0, 0, 0b11111): 'FOP_RECPS',
    (0, 1, 0b11000): 'FOP_MINNM', (0, 1, 0b11010): 'FOP_SUB', (0, 1, 0b11110): 'FOP_MIN', (0, 1, 0b11111): 'FOP_RSQRTS',
    (1, 0, 0b11011): 'FOP_MUL', (1, 0, 0b11111): 'FOP_DIV', (1, 1, 0b11010): 'FOP_ABD',
}
FPAIRV = {(1, 0, 0b11000): 'FOP_MAXNM', (1, 1, 0b11000): 'FOP_MINNM', (1, 0, 0b11010): 'FOP_ADD',
          (1, 0, 0b11110): 'FOP_MAX', (1, 1, 0b11110): 'FOP_MIN'}
FCMP3 = {(0, 0, 0b11100): 0, (1, 0, 0b11100): 1, (1, 1, 0b11100): 2, (1, 0, 0b11101): 3, (1, 1, 0b11101): 4}


def vfp_expand_imm(imm8, N):
    E = 8 if N == 32 else 11
    F = N - E - 1
    sign = imm8 >> 7
    b6 = (imm8 >> 6) & 1
    exp = ((b6 ^ 1) << (E - 1)) | ((((1 << (E - 3)) - 1) if b6 else 0) << 2) | ((imm8 >> 4) & 3)
    frac = (imm8 & 15) << (F - 4)
    return (sign << (N - 1)) | (exp << F) | frac


def simd_expand_imm(op, cmode, imm8):
    c = cmode >> 1
    if c == 0:
        imm = (imm8 << 32) | imm8
    elif c == 1:
        imm = ((imm8 << 8) << 32) | (imm8 << 8)
    elif c == 2:
        imm = ((imm8 << 16) << 32) | (imm8 << 16)
    elif c == 3:
        imm = ((imm8 << 24) << 32) | (imm8 << 24)
    elif c == 4:
        imm = sum(imm8 << s for s in range(0, 64, 16))
    elif c == 5:
        imm = sum((imm8 << 8) << s for s in range(0, 64, 16))
    elif c == 6:
        v = ((imm8 << 8) | 0xFF) if not (cmode & 1) else ((imm8 << 16) | 0xFFFF)
        imm = (v << 32) | v
    else:
        if not (cmode & 1) and not op:
            imm = sum(imm8 << s for s in range(0, 64, 8))
        elif not (cmode & 1) and op:
            imm = 0
            for i in range(8):
                if (imm8 >> i) & 1:
                    imm |= 0xFF << (8 * i)
        elif (cmode & 1) and not op:
            v = vfp_expand_imm(imm8, 32)
            imm = (v << 32) | v
        else:
            imm = vfp_expand_imm(imm8, 64)
    return imm


class SimdC:
    """FP/SIMD decoder emitting portable C. Methods return C statements or raise Unsupported."""

    def __init__(self, options=None):
        from .options import Options
        self.opt = options if options is not None else Options()
        self.fp16_sign = self.opt.fp16_sign

    def fp16_misc2(self, w):
        """AdvSIMD two-register miscellaneous (FP16): FABS and FNEG only, the sign bit of each 16-bit lane, exact with
        no half-precision arithmetic (Orbitals' 1.8.0 sdk has four FNEG v.8h, the first FP16 vector instructions met).
        options.fp16_sign."""
        Q, U, opc, n, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc != 0b01111:
            raise Unsupported('fp16 misc')
        x = VQ('vu16', Q, n)
        return VWr('vu16', Q, d, Bin('^', x, Cast('uint16_t', Lit(0x8000, '0x8000', (True, 32)))) if U else
                   Bin('&', x, Cast('uint16_t', Lit(0x7fff, '0x7fff', (True, 32)))))

    # ------------------------------------------------------------ top level

    def dp(self, w, pc):
        op0, op1, op2, op3 = bits(w, 28, 4), bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9)
        if op0 == 0b0100 and not (op1 & 2) and (op2 & 7) == 5 and (op3 & 0b110000011) == 0b10:
            return self.crypto_aes(w)
        if op0 == 0b0101 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 0:
            return self.crypto_sha3(w)
        if op0 == 0b0101 and not (op1 & 2) and (op2 & 7) == 5 and (op3 & 0b110000011) == 0b10:
            return self.crypto_sha2(w)
        if (op0 & 0b1101) == 0b0101:  # AdvSIMD scalar
            if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:
                return self.scalar_copy(w)
            if not (op1 & 2) and (op2 & 7) == 4 and (op3 & 0b110000011) == 0b10:
                return self.misc2(w, scalar=True)
            if not (op1 & 2) and (op2 & 7) == 6 and (op3 & 0b110000011) == 0b10:
                return self.scalar_pairwise(w)
            if not (op1 & 2) and (op2 & 4) and (op3 & 3) == 0:
                return self.three_diff(w, scalar=True)
            if not (op1 & 2) and (op2 & 4) and (op3 & 1):
                return self.three_same(w, scalar=True)
            if op1 == 2 and (op3 & 1):
                return self.shift_imm(w, scalar=True)
            if (op1 & 2) and not (op3 & 1):
                return self.indexed(w, scalar=True)
            raise Unsupported(f'simd scalar {w:08x}')
        if (op0 & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 0:
            return self.tbl(w)
        if (op0 & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 2:
            return self.permute(w)
        if (op0 & 0b1011) == 0b0010 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100001) == 0:
            return self.ext(w)
        if (op0 & 0b1001) == 0:  # AdvSIMD vector
            if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:
                return self.copy(w)
            if not (op1 & 2) and (op2 & 4) and (op3 & 1):
                return self.three_same(w)
            if not (op1 & 2) and (op2 & 4) and (op3 & 3) == 0:
                return self.three_diff(w)
            if not (op1 & 2) and (op2 & 7) == 4 and (op3 & 0b110000011) == 0b10:
                return self.misc2(w)
            if self.fp16_sign and op1 == 1 and op2 == 0b1111 and (op3 & 0b110000011) == 0b10:
                return self.fp16_misc2(w)
            if not (op1 & 2) and (op2 & 7) == 6 and (op3 & 0b110000011) == 0b10:
                return self.across(w)
            if op1 == 2 and op2 == 0 and (op3 & 1):
                return self.modimm(w)
            if op1 == 2 and op2 and (op3 & 1):
                return self.shift_imm(w)
            if (op1 & 2) and not (op3 & 1):
                return self.indexed(w)
            if not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100001) == 0b000100001:
                return self.three_same_extra(w)
            raise Unsupported(f'simd vector {w:08x}')
        if (op0 & 0b0101) == 0b0001:  # scalar FP
            if bits(w, 29, 1) or (bits(w, 31, 1) and (op1 & 2 or (op2 & 4 and op3 & 0b111111))):
                raise Unsupported('fp M/S')
            if op1 & 2:
                return self.fp_dp3(w)
            if not (op2 & 4):
                return self.fp_fixed(w)
            if (op3 & 0b111111) == 0:
                return self.fp_int(w)
            if (op3 & 0b11111) == 0b10000:
                return self.fp_dp1(w)
            if (op3 & 0b1111) == 0b1000:
                return self.fp_cmp(w)
            if (op3 & 0b111) == 0b100:
                return self.fp_imm(w)
            if (op3 & 3) == 1:
                return self.fp_ccmp(w)
            if (op3 & 3) == 2:
                return self.fp_dp2(w)
            if (op3 & 3) == 3:
                return self.fp_csel(w)
            raise Unsupported('fp op3')
        raise Unsupported(f'fp/simd {w:08x}')

    # ------------------------------------------------------------ crypto

    def crypto_aes(self, w):
        if bits(w, 22, 2):
            raise Unsupported('aes size')
        opc = bits(w, 12, 5)
        if opc not in (4, 5, 6, 7):
            raise Unsupported('aes opcode')
        return Do(H('sv_aes', CPU, *ints(opc - 4, bits(w, 0, 5), bits(w, 5, 5))))

    def crypto_sha3(self, w):
        if bits(w, 22, 2):
            raise Unsupported('sha size')
        opc, d, n, m = bits(w, 12, 3), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
        if opc < 3:
            return Do(H('sv_sha1hash', CPU, *ints(opc, d, n, m)))
        if opc == 3:
            return Do(H('sv_sha_misc', CPU, *ints(0, d, n, m)))
        if opc in (4, 5):
            return Do(H('sv_sha256hash', CPU, *ints(int(opc == 4), d, n, m)))
        if opc == 6:
            return Do(H('sv_sha_misc', CPU, *ints(3, d, n, m)))
        raise Unsupported('sha3 opcode')

    def crypto_sha2(self, w):
        if bits(w, 22, 2):
            raise Unsupported('sha size')
        opc, d, n = bits(w, 12, 5), bits(w, 0, 5), bits(w, 5, 5)
        op = {0: 4, 1: 1, 2: 2}.get(opc)
        if op is None:
            raise Unsupported('sha2 opcode')
        return Do(H('sv_sha_misc', CPU, *ints(op, d, n, 0)))

    # ------------------------------------------------------------ copy / permute / table

    @staticmethod
    def _imm5(imm5):
        if not imm5 & 15:
            raise Unsupported('copy imm5')
        sz = (imm5 & -imm5).bit_length() - 1
        return sz, imm5 >> (sz + 1)

    def scalar_copy(self, w):
        if bits(w, 29, 1) or bits(w, 11, 4):
            raise Unsupported('scalar copy')
        sz, idx = self._imm5(bits(w, 16, 5))
        if sz > 3:
            raise Unsupported('scalar dup size')
        d, n = bits(w, 0, 5), bits(w, 5, 5)
        return Assign(VFull(d), Lane(('uint8_t', 'sa16', 'sa32', 'sa64')[sz], n, idx))

    def copy(self, w):
        Q, op, imm5, imm4 = bits(w, 30, 1), bits(w, 29, 1), bits(w, 16, 5), bits(w, 11, 4)
        d, n = bits(w, 0, 5), bits(w, 5, 5)
        sz, idx = self._imm5(imm5)
        if sz > 3:
            raise Unsupported('copy size')
        P = ('uint8_t', 'sa16', 'sa32', 'sa64')[sz]
        if op:
            if not Q:
                raise Unsupported('ins elem Q')
            idx2 = imm4 >> sz
            return Assign(Lane(P, d, idx), Lane(P, n, idx2))
        if imm4 == 0:  # DUP (element)
            if sz == 3 and not Q:
                raise Unsupported('dup 1d')
            nl = 16 >> sz
            return VWr(vu(sz), Q, d, shuf(vu(sz), VR(vu(sz), n), VR(vu(sz), n), [idx] * nl))
        if imm4 == 1:  # DUP (general)
            if sz == 3 and not Q:
                raise Unsupported('dup 1d')
            return VWr(vu(sz), Q, d, Bin('+', vzero(vu(sz)), Cast(ut(sz), X(n))))
        if imm4 == 3:  # INS (general)
            if not Q:
                raise Unsupported('ins Q')
            return Assign(Lane(P, d, idx), Cast(ut(sz), X(n)))
        if imm4 == 5:  # SMOV
            if sz >= 2 + Q:
                raise Unsupported('smov size')
            st = ('int8_t', 'int16_t', 'int32_t')[sz]
            return set_reg(Q, d, Cast('uint64_t', Cast('int64_t', Cast(st, Lane(P, n, idx)))))
        if imm4 == 7:  # UMOV
            if (Q and sz != 3) or (not Q and sz == 3):
                raise Unsupported('umov size')
            return set_reg(Q, d, Lane(P, n, idx))
        raise Unsupported('copy imm4')

    def permute(self, w):
        Q, sz, m, opc, n, d = bits(w, 30, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 12, 3), bits(w, 5, 5), bits(w, 0, 5)
        if opc in (0, 4) or (sz == 3 and not Q):
            raise Unsupported('permute')
        ne, NL = lanes(Q, sz), 16 >> sz
        part = opc >> 2
        kind = opc & 3
        idx = []
        for i in range(ne):
            if kind == 1:  # UZP
                j = 2 * i + part
                idx.append(j if j < ne else NL + j - ne)
            elif kind == 2:  # TRN
                p = i & ~1
                idx.append(p + part if not (i & 1) else NL + p + part)
            else:  # ZIP
                base = part * ne // 2
                idx.append(base + i // 2 if not (i & 1) else NL + base + i // 2)
        idx += [0] * (NL - ne)
        return VWr(vu(sz), Q, d, shuf(vu(sz), VR(vu(sz), n), VR(vu(sz), m), idx))

    def ext(self, w):
        Q, m, imm4, n, d = bits(w, 30, 1), bits(w, 16, 5), bits(w, 11, 4), bits(w, 5, 5), bits(w, 0, 5)
        if bits(w, 22, 2) or (not Q and imm4 >= 8):
            raise Unsupported('ext')
        if Q:
            idx = [imm4 + i for i in range(16)]
        else:
            idx = [(imm4 + i) if imm4 + i < 8 else 16 + imm4 + i - 8 for i in range(8)] + [0] * 8
        return VWr('vu8', Q, d, shuf('vu8', VR('vu8', n), VR('vu8', m), idx))

    def tbl(self, w):
        Q, m, ln, op, n, d = bits(w, 30, 1), bits(w, 16, 5), bits(w, 13, 2), bits(w, 12, 1), bits(w, 5, 5), bits(w, 0, 5)
        if bits(w, 22, 2):
            raise Unsupported('tbl op2')
        return Do(H('sv_tbl', CPU, *ints(Q, ln, op, d, n, m)))

    # ------------------------------------------------------------ three same

    def three_same(self, w, scalar=False):
        Q, U, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 11, 5),
                                  bits(w, 5, 5), bits(w, 0, 5))
        if opc >= 0b11000:
            return self.three_same_fp(w, scalar)
        if scalar:
            return self.three_same_scalar(U, sz, opc, d, n, m)
        if sz == 3 and not Q and opc != 3:
            raise Unsupported('3same 1d')
        ne = lanes(Q, sz)
        T, S = vu(sz), vs(sz)
        a, b, o = VR(T, n), VR(T, m), VR(T, d)
        sa, sb = VR(S, n), VR(S, m)
        x, y = (a, b) if U else (sa, sb)
        if opc in (0, 2, 4, 14, 15, 12, 13) and sz == 3:
            raise Unsupported('3same size')
        if opc == 0:
            return same(lop('HADD', U), sz, ne, d, n, m)
        if opc in (1, 5) and self.opt.fpsr:   # SQADD/UQADD/SQSUB/UQSUB lane by lane: a saturated lane sets QC
            return same(lop(('UQ' if U else 'SQ') + ('ADD' if opc == 1 else 'SUB')), sz, ne, d, n, m)
        if opc == 1:
            return VWr(T, Q, d, Cast(T, Call('__builtin_elementwise_add_sat', [x, y], x.t)))
        if opc == 2:
            return same(lop('RHADD', U), sz, ne, d, n, m)
        if opc == 3:
            a64, b64, o64 = VR('vu64', n), VR('vu64', m), VR('vu64', d)
            nb = Un('~', b64)
            e = [[lambda: Bin('&', a64, b64), lambda: Bin('&', a64, nb), lambda: Bin('|', a64, b64),
                  lambda: Bin('|', a64, nb)],
                 [lambda: Bin('^', a64, b64),
                  lambda: Bin('|', Bin('&', o64, a64, paren=True), Bin('&', Un('~', o64), b64, paren=True)),
                  lambda: Bin('|', Bin('&', o64, nb, paren=True), Bin('&', a64, b64, paren=True)),
                  lambda: Bin('|', Bin('&', o64, b64, paren=True), Bin('&', a64, nb, paren=True))]][U][sz]()
            return VWr('vu64', Q, d, e)
        if opc == 4:
            return same(lop('HSUB', U), sz, ne, d, n, m)
        if opc == 5:
            return VWr(T, Q, d, Cast(T, Call('__builtin_elementwise_sub_sat', [x, y], x.t)))
        if opc == 6:
            return VWr(T, Q, d, Cast(T, Bin('>', x, y), paren=True))
        if opc == 7:
            return VWr(T, Q, d, Cast(T, Bin('>=', x, y), paren=True))
        if 8 <= opc <= 11:
            return same(lop(('SHL', 'QSHL', 'RSHL', 'QRSHL')[opc - 8], U), sz, ne, d, n, m)
        if opc == 12:
            return VWr(T, Q, d, Cast(T, Call('__builtin_elementwise_max', [x, y], x.t)))
        if opc == 13:
            return VWr(T, Q, d, Cast(T, Call('__builtin_elementwise_min', [x, y], x.t)))
        if opc in (14, 15):
            e = Bin('-', Cast(T, Call('__builtin_elementwise_max', [x, y], x.t)),
                    Cast(T, Call('__builtin_elementwise_min', [x, y], x.t)))
            return VWr(T, Q, d, Bin('+', o, Paren(e)) if opc == 15 else e)
        if opc == 16:
            return VWr(T, Q, d, Bin('-' if U else '+', a, b))
        if opc == 17:
            return VWr(T, Q, d, Cast(T, Bin('==', a, b), paren=True) if U else
                       Cast(T, Bin('!=', Bin('&', a, b, paren=True), dec(0)), paren=True))
        if sz == 3 and opc != 23:
            raise Unsupported('3same size')
        if opc == 18:
            return VWr(T, Q, d, Bin('-' if U else '+', o, Bin('*', a, b)))
        if opc == 19:
            if U:
                if sz:
                    raise Unsupported('pmul size')
                return same(lop('PMUL'), 0, ne, d, n, m)
            return VWr(T, Q, d, Bin('*', a, b))
        if opc in (20, 21, 23):
            if opc == 23 and U:
                raise Unsupported('addp U')
            ev, od = self._pair_idx(Q, sz)
            A, B = (a, b) if (U or opc == 23) else (sa, sb)
            L, R = shuf(T, A, B, ev), shuf(T, A, B, od)
            if opc == 23:
                return VWr(T, Q, d, Cast(T, Bin('+', L, R), paren=True))
            return VWr(T, Q, d, Cast(T, Call(f'__builtin_elementwise_{"max" if opc == 20 else "min"}', [L, R], L.t)))
        if opc == 22:
            if sz not in (1, 2):
                raise Unsupported('sqdmulh size')
            return same(lop('SQRDMULH' if U else 'SQDMULH'), sz, ne, d, n, m)
        raise Unsupported('3same opcode')

    @staticmethod
    def _pair_idx(Q, sz):
        """Lane indices (into SHUF(a, b)) of the left / right operands of a pairwise op; for Q=0 the
        padding lanes point at a's upper half."""
        ne, NL = lanes(Q, sz), 16 >> sz
        src = list(range(ne)) + [NL + i for i in range(ne)]
        ev = [src[2 * k] for k in range(ne)] + [ne % NL] * (NL - ne)
        od = [src[2 * k + 1] for k in range(ne)] + [ne % NL] * (NL - ne)
        return ev, od

    def three_same_scalar(self, U, sz, opc, d, n, m):
        if opc in (1, 5):
            return same(lop('UQADD' if U else 'SQADD') if opc == 1 else lop('UQSUB' if U else 'SQSUB'), sz, 1, d, n, m)
        if opc in (9, 11):
            return same(lop('QSHL' if opc == 9 else 'QRSHL', U), sz, 1, d, n, m)
        if opc == 22:
            if sz not in (1, 2):
                raise Unsupported('sqdmulh size')
            return same(lop('SQRDMULH' if U else 'SQDMULH'), sz, 1, d, n, m)
        if sz != 3:
            raise Unsupported('scalar 3same size')
        a, b = V('VS64', n), V('VS64', m)
        sa, sb = Cast('int64_t', a), Cast('int64_t', b)
        x, y = (a, b) if U else (sa, sb)
        if opc == 6:
            return Assign(VFull(d), mask_ones(Bin('>', x, y)))
        if opc == 7:
            return Assign(VFull(d), mask_ones(Bin('>=', x, y)))
        if opc in (8, 10):
            return same(lop('SHL' if opc == 8 else 'RSHL', U), 3, 1, d, n, m)
        if opc == 16:
            return Assign(VFull(d), Cast('uint64_t', Bin('-' if U else '+', a, b), paren=True))
        if opc == 17:
            return Assign(VFull(d), mask_ones(Bin('==' if U else '&', a, b)))
        raise Unsupported('scalar 3same opcode')

    def three_same_fp(self, w, scalar):
        Q, U, a_, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1), bits(w, 16, 5),
                                      bits(w, 11, 5), bits(w, 5, 5), bits(w, 0, 5))
        if not scalar and sz and not Q:
            raise Unsupported('fp 2d Q')
        F, VT, VU, T, SF, SU, SET = FT[sz]
        key = (U, a_, opc)
        if key in FCMP3:
            cop = FCMP3[key]
            if scalar:
                return Assign(VFull(d), Cast(ut(2 + sz), Index(H(f'vcmp_{F}', CPU, dec(cop), VecLit(VT, [V(SF, n)]),
                                                                  VecLit(VT, [V(SF, m)])), 0)))
            return VWr(VU, Q, d, H(f'vcmp_{F}', CPU, dec(cop), VQ(VT, Q, n), VQ(VT, Q, m)))
        if scalar:
            if key not in ((0, 0, 0b11011), (0, 0, 0b11111), (0, 1, 0b11111), (1, 1, 0b11010)):
                raise Unsupported('scalar fp 3same')
            fop = FOP3[key]
            x = neg(F, V(SF, n)) if fop in ('FOP_RECPS', 'FOP_RSQRTS') else V(SF, n)
            return fpset(SET, d, H(f'op_{F}', CPU, Sym(fop), x, V(SF, m), dec(0)))
        A, B = VQ(VT, Q, n), VQ(VT, Q, m)
        if key in FPAIRV:
            ev, od = self._pair_idx(Q, 2 + sz)
            return svfop(F, FPAIRV[key], Q, d, shuf(VT, A, B, ev), shuf(VT, A, B, od), vzero(VT))
        if U == 0 and opc == 0b11001:  # FMLA / FMLS: the multiplicand is negated for FMLS
            return svfop(F, 'FOP_MADD', Q, d, VQ(VT, Q, d), vneg(F, A) if a_ else A, B)
        fop = FOP3.get(key)
        if fop is None:
            raise Unsupported('fp 3same opcode')
        if fop in ('FOP_RECPS', 'FOP_RSQRTS'):
            A = vneg(F, A)
        return svfop(F, fop, Q, d, A, B, vzero(VT))

    # ------------------------------------------------------------ three different

    def three_diff(self, w, scalar=False):
        Q, U, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 12, 4),
                                  bits(w, 5, 5), bits(w, 0, 5))
        if scalar:
            if U or opc not in (9, 11, 13) or sz not in (1, 2):
                raise Unsupported('scalar 3diff')
            op = {9: 'SQDMLAL', 11: 'SQDMLSL', 13: 'SQDMULL'}[opc]
            return gen(lop(op), sz, 1, d, sz + 1, 0, 0, n, sz, 0, m, sz, 0)
        if opc == 14:  # PMULL
            if U:
                raise Unsupported('pmull U')
            if sz == 3:
                return Do(H('sl_pmull64', CPU, *ints(Q, d, n, m)))
            if sz:
                raise Unsupported('pmull size')
        if sz == 3 or opc == 15:
            raise Unsupported('3diff size')
        ne = 8 >> sz
        off = Q * ne
        if opc in (4, 6):  # ADDHN/RADDHN/SUBHN/RSUBHN: narrow into the low or high half
            op = ('ADDHN', 'RADDHN', 'SUBHN', 'RSUBHN')[(opc == 6) * 2 + U]
            return gen(lop(op), sz, ne, d, sz, off, Q, n, sz + 1, 0, m, sz + 1, 0)
        if opc in (1, 3):  # wide
            op = 'ADDW' if opc == 1 else 'SUBW'
            return gen(lop(op, U), sz, ne, d, sz + 1, 0, 0, n, sz + 1, 0, m, sz, off)
        op = {0: 'ADDL', 2: 'SUBL', 5: 'ABAL', 7: 'ABDL', 8: 'MLAL', 10: 'MLSL', 12: 'MULL',
              9: 'SQDMLAL', 11: 'SQDMLSL', 13: 'SQDMULL', 14: 'PMULL'}[opc]
        if op.startswith('SQD'):
            if U or sz not in (1, 2):
                raise Unsupported('sqdmull')
        return gen(lop(op, U if not op.startswith(('SQD', 'PM')) else 0), sz, ne, d, sz + 1, 0, 0, n, sz, off,
                   m, sz, off)

    # ------------------------------------------------------------ two-register misc

    def misc2(self, w, scalar=False):
        Q, U, sz, opc, n, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc >= 0b11000 or opc in (0b10110, 0b10111) or 0b01100 <= opc <= 0b01111:
            return self.misc2_fp(w, scalar)
        if scalar:
            return self.misc2_scalar(U, sz, opc, d, n)
        ne = lanes(Q, sz)
        T, S = vu(sz), vs(sz)
        if opc == 0 or (opc == 1 and not U):  # REV64 / REV32 / REV16
            gsz = {(0, 0): 3, (1, 0): 2, (0, 1): 1}.get((U, opc))
            if gsz is None or sz >= gsz:
                raise Unsupported('rev')
            es = 1 << sz
            gb = 1 << gsz
            idx = []
            for i in range(16):
                g, o = i // gb * gb, i % gb
                e, b = o // es, o % es
                idx.append(g + (gb // es - 1 - e) * es + b)
            return VWr('vu8', Q, d, shuf('vu8', VR('vu8', n), VR('vu8', n), idx))
        if sz == 3 and not Q and opc not in (0b10010, 0b10100, 0b10011):
            raise Unsupported('misc 1d')
        if opc in (2, 6):
            if sz == 3:
                raise Unsupported('addlp size')
            return Do(H('sl_addlp', CPU, *ints(U, int(opc == 6), Q, sz, d, n)))
        if opc == 3:
            return same(lop('USQADD' if U else 'SUQADD'), sz, ne, d, n)
        if opc == 4:
            if sz == 3:
                raise Unsupported('clz size')
            return same(lop('CLZ' if U else 'CLS'), sz, ne, d, n)
        if opc == 5:
            if not U:
                if sz:
                    raise Unsupported('cnt size')
                return same(lop('CNT'), 0, ne, d, n)
            if sz == 0:
                return VWr('vu64', Q, d, Un('~', VR('vu64', n)))
            if sz == 1:
                return same(lop('RBIT'), 0, lanes(Q, 0), d, n)
            raise Unsupported('not/rbit size')
        if opc == 7:
            return same(lop('SQNEG' if U else 'SQABS'), sz, ne, d, n)
        a, sa = VR(T, n), VR(S, n)
        if opc == 8:
            return VWr(T, Q, d, Cast(T, Bin('>=' if U else '>', sa, dec(0)), paren=True))
        if opc == 9:
            return VWr(T, Q, d, Cast(T, Bin('<=' if U else '==', sa, dec(0)), paren=True))
        if opc == 10 and not U:
            return VWr(T, Q, d, Cast(T, Bin('<', sa, dec(0)), paren=True))
        if opc == 11:
            if U:
                return VWr(T, Q, d, Un('-', a))
            sgn = Cast(T, Bin('>>', sa, dec((8 << sz) - 1)), paren=True)
            return VWr(T, Q, d, Bin('-', Bin('^', Cast(T, sa), sgn, paren=True), sgn))
        if opc in (0b10010, 0b10100):  # XTN / SQXTUN / SQXTN / UQXTN
            if sz == 3:
                raise Unsupported('xtn size')
            op = {(0b10010, 0): 'XTN', (0b10010, 1): 'SQXTUN', (0b10100, 0): 'SQXTN', (0b10100, 1): 'UQXTN'}[(opc, U)]
            ne = 8 >> sz
            return gen(lop(op), sz, ne, d, sz, Q * ne, Q, n, sz + 1, 0)
        if opc == 0b10011 and U:  # SHLL
            if sz == 3:
                raise Unsupported('shll size')
            ne = 8 >> sz
            return gen(lop('SHLL'), sz, ne, d, sz + 1, 0, 0, n, sz, Q * ne)
        raise Unsupported('misc2 opcode')

    def misc2_scalar(self, U, sz, opc, d, n):
        if opc == 3:
            return same(lop('USQADD' if U else 'SUQADD'), sz, 1, d, n)
        if opc == 7:
            return same(lop('SQNEG' if U else 'SQABS'), sz, 1, d, n)
        if opc in (0b10010, 0b10100):
            if sz == 3 or (opc == 0b10010 and not U):
                raise Unsupported('scalar xtn')
            op = {(0b10010, 1): 'SQXTUN', (0b10100, 0): 'SQXTN', (0b10100, 1): 'UQXTN'}[(opc, U)]
            return gen(lop(op), sz, 1, d, sz, 0, 0, n, sz + 1, 0)
        if sz != 3:
            raise Unsupported('scalar misc size')
        a = V('VS64', n)
        sa = Cast('int64_t', a)
        if opc == 8:
            return Assign(VFull(d), mask_ones(Bin('>=' if U else '>', sa, dec(0))))
        if opc == 9:
            return Assign(VFull(d), mask_ones(Bin('<=' if U else '==', sa, dec(0))))
        if opc == 10 and not U:
            return Assign(VFull(d), mask_ones(Bin('<', sa, dec(0))))
        if opc == 11:
            na = Cast('uint64_t', Un('-', a))
            return Assign(VFull(d), na if U else Select(Paren(Bin('<', sa, dec(0))), na, a))
        raise Unsupported('scalar misc opcode')

    def misc2_fp(self, w, scalar):
        """FP two-register misc, vector and scalar."""
        Q, U, a_, sz, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1), bits(w, 12, 5),
                                   bits(w, 5, 5), bits(w, 0, 5))
        F, VT, VU, T, SF, SU, SET = FT[sz]
        if opc in (0b10110, 0b10111):  # FCVTN / FCVTL / FCVTXN
            if a_:
                raise Unsupported('fcvtn a')
            if opc == 0b10110 and U:
                if not sz:
                    raise Unsupported('fcvtxn size')
                if scalar:
                    return fpset('FP_SETS', d, H('simd_d2s_odd', CPU, V('VSF64', n)))
                return Do(H('sv_fcvtn', CPU, *ints(1, Q, 1, d, n)))
            if scalar or U:
                raise Unsupported('fcvtn/l')
            if opc == 0b10110:
                return Do(H('sv_fcvtn', CPU, *ints(sz, Q, 0, d, n)))
            return Do(H('sv_fcvtl', CPU, *ints(sz, Q, d, n)))
        if not scalar and sz and not Q:
            raise Unsupported('fp misc 2d Q')
        x = VQ(VT, Q, n)
        if 0b01100 <= opc <= 0b01111:
            if not a_:
                raise Unsupported('fp16 misc')
            if opc == 0b01111:  # FABS / FNEG
                if scalar:
                    raise Unsupported('scalar fabs')
                mask = SIGN[sz]
                return VWr(VU, Q, d, Bin('^', VR(VU, n), mask) if U else Bin('&', VR(VU, n), Un('~', mask)))
            cop = {(0b01100, 0): (2, 0), (0b01100, 1): (1, 0), (0b01101, 0): (0, 0), (0b01101, 1): (1, 1),
                   (0b01110, 0): (2, 1)}.get((opc, U))
            if cop is None:
                raise Unsupported('fcm zero')
            op, swap = cop
            if scalar:
                a, b = VecLit(VT, [V(SF, n)]), vzero(VT)
                if swap:
                    a, b = b, a
                return Assign(VFull(d), Cast(ut(2 + sz), Index(H(f'vcmp_{F}', CPU, dec(op), a, b), 0)))
            a, b = x, vzero(VT)
            if swap:
                a, b = b, a
            return VWr(VU, Q, d, H(f'vcmp_{F}', CPU, dec(op), a, b))
        if opc == 0b11111:
            if not a_:
                raise Unsupported('fp misc 11111')
            if U:
                if scalar:
                    raise Unsupported('scalar fsqrt')
                return svfop(F, 'FOP_SQRT', Q, d, x, x, vzero(VT))
            if not scalar:
                raise Unsupported('vector frecpx')
            return fpset(SET, d, H(f'recpx_{F}', CPU, V(SF, n)))
        if opc in (0b11000, 0b11001):  # FRINT*
            if scalar:
                raise Unsupported('scalar frint')
            rm = {(0, 0, 0): 0, (0, 0, 1): 2, (0, 1, 0): 1, (0, 1, 1): 3, (1, 0, 0): 4, (1, 0, 1): 5, (1, 1, 1): 6}.get(
                (U, a_, opc & 1))
            if rm is None:
                raise Unsupported('frint')
            return VWr(VT, Q, d, H(f'vfrint_{F}', CPU, x, dec(rm)))
        if opc in (0b11010, 0b11011) or (opc == 0b11100 and not a_):  # FCVT[NPMZA][SU]
            rm = {(0b11010, 0): 0, (0b11010, 1): 1, (0b11011, 0): 2, (0b11011, 1): 3, (0b11100, 0): 4}[(opc, a_)]
            if scalar:
                return Assign(VFull(d), Cast(ut(2 + sz), H(f'toint_{F}', CPU, V(SF, n), *ints(rm, 0, 32 << sz, U))))
            return VWr(VU, Q, d, H(f'vtoint_{F}', CPU, x, *ints(rm, 0, U)))
        if opc == 0b11100:  # URECPE / URSQRTE
            if scalar or sz:
                raise Unsupported('urecpe')
            return same(lop('URSQRTE' if U else 'URECPE'), 2, lanes(Q, 2), d, n)
        if opc == 0b11101:
            if not a_:  # SCVTF / UCVTF
                if scalar:
                    return fpset(SET, d, H(f'fromint_{F}', CPU, V(SU, n), *ints(32 << sz, U, 0)))
                src = VQ(VU, Q, n) if self.opt.fpsr else VR(VU, n)   # (options.fpsr: no flags from the upper half)
                return VWr(VT, Q, d, H(f'vfromint_{F}', CPU, src, *ints(0, U)))
            if scalar:  # FRECPE / FRSQRTE
                return fpset(SET, d, H(f'{"rsqrte" if U else "recpe"}_{F}', CPU, V(SF, n)))
            if self.opt.fpsr:   # the Q lanes only: a zero upper lane would raise DZC
                return VWr(VT, Q, d, H(f'v{"rsqrte" if U else "recpe"}q_{F}', CPU, x, dec(Q)))
            return VWr(VT, Q, d, H(f'v{"rsqrte" if U else "recpe"}_{F}', CPU, x))
        raise Unsupported('fp misc opcode')

    # ------------------------------------------------------------ across lanes / pairwise

    def across(self, w):
        Q, U, sz, opc, n, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc in (0b01100, 0b01111):
            if not U:
                raise Unsupported('fp16 across')
            if not Q or (sz & 1):
                raise Unsupported('fp across size')
            fop = {(0b01100, 0): 'FOP_MAXNM', (0b01100, 1): 'FOP_MINNM', (0b01111, 0): 'FOP_MAX',
                   (0b01111, 1): 'FOP_MIN'}[(opc, sz >> 1)]
            return Do(H('sv_fred_s', CPU, Sym(fop), *ints(d, n)))
        op = {0b00011: 1, 0b01010: 2, 0b11010: 3, 0b11011: 0}.get(opc)
        if op is None or (op == 0 and U) or sz == 3 or (sz == 2 and not Q):
            raise Unsupported('across')
        return Do(H('sl_across', CPU, *ints(op, U, Q, sz, d, n)))

    def scalar_pairwise(self, w):
        U, sz, opc, n, d = bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if not U:
            if opc == 0b11011 and sz == 3:
                return Assign(VFull(d), Cast('uint64_t', Bin('+', V('VS64', n), V('VHI64', n)), paren=True))
            raise Unsupported('scalar pairwise')
        fop = {(0b01100, 0): 'FOP_MAXNM', (0b01100, 1): 'FOP_MINNM', (0b01101, 0): 'FOP_ADD',
               (0b01111, 0): 'FOP_MAX', (0b01111, 1): 'FOP_MIN'}.get((opc, sz >> 1))
        if fop is None:
            raise Unsupported('scalar fp pairwise')
        F, VT, VU, T, SF, SU, SET = FT[sz & 1]
        return fpset(SET, d, H(f'pair_{F}', CPU, Sym(fop), Index(VR(VT, n), 0), Index(VR(VT, n), 1)))

    # ------------------------------------------------------------ modified immediate

    def modimm(self, w):
        Q, op, cmode, o2, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 12, 4), bits(w, 11, 1), bits(w, 0, 5)
        imm8 = (bits(w, 16, 3) << 5) | bits(w, 5, 5)
        if o2:
            raise Unsupported('fmov half imm')
        if cmode == 15 and op and not Q:
            raise Unsupported('fmov 1d')
        imm = simd_expand_imm(op, cmode, imm8)
        c4 = cmode
        if (c4 < 8 and c4 & 1) or (8 <= c4 < 12 and c4 & 1):  # ORR / BIC
            if op:
                imm = ~imm & ((1 << 64) - 1)
                return VWr('vu64', Q, d, Bin('&', VR('vu64', d), hxl(imm)))
            return VWr('vu64', Q, d, Bin('|', VR('vu64', d), hxl(imm)))
        if op and not (c4 == 14 or c4 == 15):  # MVNI
            imm = ~imm & ((1 << 64) - 1)
        v = imm | (imm << 64) if Q else imm
        return Assign(VFull(d), u128(v))

    # ------------------------------------------------------------ shift by immediate

    def shift_imm(self, w, scalar=False):
        Q, U, immh, immb, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 19, 4), bits(w, 16, 3), bits(w, 11, 5),
                                       bits(w, 5, 5), bits(w, 0, 5))
        if not immh:
            raise Unsupported('shift immh')
        sz = immh.bit_length() - 1
        es = 8 << sz
        ih = (immh << 3) | immb
        rsh, lsh = 2 * es - ih, ih - es
        if scalar:
            Q = 1
        ne = 1 if scalar else lanes(Q, sz)
        narrow = 0b10000 <= opc <= 0b10011
        if opc in (0b11100, 0b11111):  # fixed-point conversions
            if sz < 2:
                raise Unsupported('fp16 fixed')
            if sz == 3 and not Q:
                raise Unsupported('fixed 1d')
            F, VT, VU, T, SF, SU, SET = FT[sz - 2]
            fb = rsh
            if opc == 0b11100:
                if scalar:
                    return fpset(SET, d, H(f'fromint_{F}', CPU, V(SU, n), *ints(es, U, fb)))
                src = VQ(VU, Q, n) if self.opt.fpsr else VR(VU, n)
                return VWr(VT, Q, d, H(f'vfromint_{F}', CPU, src, *ints(fb, U)))
            if scalar:
                return Assign(VFull(d), Cast(ut(sz), H(f'toint_{F}', CPU, V(SF, n), *ints(3, fb, es, U))))
            return VWr(VU, Q, d, H(f'vtoint_{F}', CPU, VQ(VT, Q, n), *ints(3, fb, U)))
        if narrow:
            if sz == 3:
                raise Unsupported('narrow shift size')
            ne = 1 if scalar else 8 >> sz
            op = {(0b10000, 0): ('SHRN', 0), (0b10001, 0): ('RSHRN', 0), (0b10000, 1): ('QSHRUN', 0),
                  (0b10001, 1): ('QRSHRUN', 0), (0b10010, 0): ('QSHRN', 0), (0b10010, 1): ('QSHRN', 1),
                  (0b10011, 0): ('QRSHRN', 0), (0b10011, 1): ('QRSHRN', 1)}[(opc, U)]
            if scalar and op[0] in ('SHRN', 'RSHRN'):
                raise Unsupported('scalar shrn')
            part = 0 if scalar else Q
            return gen(lop(*op), sz, ne, d, sz, part * ne, part, n, sz + 1, 0, -1, 0, 0, -1, rsh)
        if opc == 0b10100:  # SSHLL / USHLL
            if scalar or sz == 3:
                raise Unsupported('sshll')
            ne = 8 >> sz
            return gen(lop('SHLLI', U), sz, ne, d, sz + 1, 0, 0, n, sz, Q * ne, -1, 0, 0, -1, lsh)
        if sz == 3 and not Q:
            raise Unsupported('shift 1d')
        if scalar and sz != 3 and opc not in (0b01100, 0b01110):
            raise Unsupported('scalar shift size')
        T, S = vu(sz), vs(sz)
        if opc in (0, 2):  # SSHR/USHR, SSRA/USRA
            if U:
                e = vzero(T) if rsh >= es else Bin('>>', VR(T, n), dec(rsh), paren=True)
            else:
                e = Cast(T, Bin('>>', VR(S, n), dec(min(rsh, es - 1))), paren=True)
            if opc == 2:
                e = Bin('+', VR(T, d), e)
            return VWr(T, Q, d, e) if not scalar else lane0(d, e)
        if opc in (4, 6):
            return same(lop('RSHRI' if opc == 4 else 'RSRAI', U), sz, ne, d, n, -1, rsh)
        if opc == 8:
            if not U:
                raise Unsupported('sri U')
            return same(lop('SRI'), sz, ne, d, n, -1, rsh)
        if opc == 10:
            if U:
                return same(lop('SLI'), sz, ne, d, n, -1, lsh)
            e = Bin('<<', VR(T, n), dec(lsh))
            return VWr(T, Q, d, e) if not scalar else lane0(d, e)
        if opc == 12:
            if not U:
                raise Unsupported('sqshlu U')
            return same(lop('QSHLUI'), sz, ne, d, n, -1, lsh)
        if opc == 14:
            return same(lop('QSHLI', U), sz, ne, d, n, -1, lsh)
        raise Unsupported('shift imm opcode')

    # ------------------------------------------------------------ indexed element

    @staticmethod
    def three_same_extra(w):
        """AdvSIMD three same (extra): UDOT/SDOT (ARMv8.2 DotProd, Grapnel nx2/insn.py dot) only; SQRDMLAH/SQRDMLSH,
        FCMLA/FCADD and the int8 matrix forms are not lifted (no game uses them)."""
        Q, U, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 11, 4),
                                  bits(w, 5, 5), bits(w, 0, 5))
        if opc == 2 and sz == 2:
            return Assign(VFull(d), H('simd_dot', VFull(d), VFull(n), VFull(m), *ints(1 - U, -1, Q)))
        raise Unsupported('simd three same extra')

    def indexed(self, w, scalar=False):
        Q, U, sz, L, M, rm, opc, H_, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 21, 1),
                                           bits(w, 20, 1), bits(w, 16, 4), bits(w, 12, 4), bits(w, 11, 1),
                                           bits(w, 5, 5), bits(w, 0, 5))
        if opc == 14 and sz == 2 and not scalar:   # UDOT/SDOT (by element): Vm's 4-byte group H:L
            return Assign(VFull(d), H('simd_dot', VFull(d), VFull(n), VFull((M << 4) | rm), *ints(1 - U, (H_ << 1) | L, Q)))
        fp = opc in (1, 5, 9) and not (U and opc != 9)
        if fp:
            if sz < 2:
                raise Unsupported('fp16 indexed')
            fsz = sz & 1
            if fsz:
                if L:
                    raise Unsupported('indexed L')
                idx = H_
            else:
                idx = (H_ << 1) | L
            m = (M << 4) | rm
            if not scalar and fsz and not Q:
                raise Unsupported('indexed 2d Q')
            F, VT, VU, T, SF, SU, SET = FT[fsz]
            if scalar:
                el = Index(VR(VT, m), idx)
                if opc == 9:
                    return fpset(SET, d, H(f'op_{F}', CPU, Sym('FOP_MULX' if U else 'FOP_MUL'), V(SF, n), el, dec(0)))
                x = V(SF, n) if opc == 1 else neg(F, V(SF, n))
                return fpset(SET, d, H(f'op_{F}', CPU, Sym('FOP_MADD'), V(SF, d), x, el))
            el = Call(f'vsplat_{F}', [VR(VT, m), dec(idx), dec(Q)], VEC[VT])
            if opc == 9:
                return svfop(F, 'FOP_MULX' if U else 'FOP_MUL', Q, d, VQ(VT, Q, n), el, vzero(VT))
            x = VQ(VT, Q, n) if opc == 1 else vneg(F, VQ(VT, Q, n))
            return svfop(F, 'FOP_MADD', Q, d, VQ(VT, Q, d), x, el)
        if sz == 1:
            idx, m = (H_ << 2) | (L << 1) | M, rm
        elif sz == 2:
            idx, m = (H_ << 1) | L, (M << 4) | rm
        else:
            raise Unsupported('indexed size')
        T = vu(sz)
        if scalar:
            op = {(0, 3): 'SQDMLAL', (0, 7): 'SQDMLSL', (0, 11): 'SQDMULL', (0, 12): 'SQDMULH',
                  (0, 13): 'SQRDMULH'}.get((U, opc))
            if op is None:
                raise Unsupported('scalar indexed')
            if op in ('SQDMULH', 'SQRDMULH'):
                return gen(lop(op), sz, 1, d, sz, 0, 0, n, sz, 0, m, sz, 0, idx)
            return gen(lop(op), sz, 1, d, sz + 1, 0, 0, n, sz, 0, m, sz, 0, idx)
        ne = lanes(Q, sz)
        el = shuf(T, VR(T, m), VR(T, m), [idx] * (16 >> sz))
        if (U, opc) == (0, 8):
            return VWr(T, Q, d, Bin('*', VR(T, n), el))
        if (U, opc) in ((1, 0), (1, 4)):
            return VWr(T, Q, d, Bin('+' if opc == 0 else '-', VR(T, d), Bin('*', VR(T, n), el)))
        if (U, opc) in ((0, 12), (0, 13)):
            return same(lop('SQDMULH' if opc == 12 else 'SQRDMULH'), sz, ne, d, n, m, 0, idx)
        lng = {2: 'MLAL', 6: 'MLSL', 10: 'MULL', 3: 'SQDMLAL', 7: 'SQDMLSL', 11: 'SQDMULL'}.get(opc)
        if lng is None or (U and lng.startswith('SQ')):
            raise Unsupported('indexed opcode')
        ne = 8 >> sz
        return gen(lop(lng, U if not lng.startswith('SQ') else 0), sz, ne, d, sz + 1, 0, 0, n, sz, Q * ne, m, sz, 0, idx)

    # ------------------------------------------------------------ scalar FP

    @staticmethod
    def _ftype(w):
        t = bits(w, 22, 2)
        if t > 1:
            raise Unsupported('fp type')
        return t

    def fp_dp3(self, w):
        t = self._ftype(w)
        o1, o0 = bits(w, 21, 1), bits(w, 15, 1)
        d, n, m, a = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 10, 5)
        F = FT[t][0]
        na, nn = o1, o1 ^ o0  # FMADD 00, FMSUB 01 (-n), FNMADD 10 (-a, -n), FNMSUB 11 (-a)
        return Do(H(f'fp_fma_{F}', CPU, *ints(na, nn, d, n, m, a)))

    def fp_dp2(self, w):
        t = self._ftype(w)
        opc, d, n, m = bits(w, 12, 4), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
        fop = ('FOP_MUL', 'FOP_DIV', 'FOP_ADD', 'FOP_SUB', 'FOP_MAX', 'FOP_MIN', 'FOP_MAXNM', 'FOP_MINNM',
               'FOP_NMUL')[opc] if opc <= 8 else None
        if fop is None:
            raise Unsupported('fp dp2')
        return Do(H(f'fp_op_{FT[t][0]}', CPU, Sym(fop), *ints(d, n, m)))

    def fp_dp1(self, w):
        t = bits(w, 22, 2)
        opc, d, n = bits(w, 15, 6), bits(w, 0, 5), bits(w, 5, 5)
        if t == 3:  # half source: only FCVT
            if opc == 4:
                return fpset('FP_SETS', d, H('simd_h2s', CPU, V('VS16', n)))
            if opc == 5:
                return fpset('FP_SETD', d, H('simd_h2d', CPU, V('VS16', n)))
            raise Unsupported('fp16 dp1')
        if t == 2:
            raise Unsupported('fp type')
        F, VT, VU, T, SF, SU, SET = FT[t]
        sign = SIGN[t]
        if opc == 0:
            return Assign(VFull(d), V(SU, n))
        if opc == 1:
            return Assign(VFull(d), Bin('&', V(SU, n), Un('~', sign)))
        if opc == 2:
            return Assign(VFull(d), Bin('^', V(SU, n), sign))
        if opc == 3:
            return Do(H(f'fp_op_{F}', CPU, Sym('FOP_SQRT'), *ints(d, n, n)))
        if opc in (4, 5, 7):
            to = {4: 0, 5: 1, 7: 3}[opc]
            if to == t:
                raise Unsupported('fcvt same')
            if to == 3:
                return Assign(VFull(d), H('simd_s2h' if not t else 'simd_dd2h', CPU, V(SF, n)))
            return fpset('FP_SETD', d, H('simd_s2d', CPU, V('VSF32', n))) if to else \
                fpset('FP_SETS', d, H('simd_d2s', CPU, V('VSF64', n)))
        rm = {8: 0, 9: 1, 10: 2, 11: 3, 12: 4, 14: 5, 15: 6}.get(opc)
        if rm is None:
            raise Unsupported('fp dp1 opcode')
        return fpset(SET, d, H(f'frint_{F}', CPU, V(SF, n), dec(rm)))

    def fp_cmp(self, w):
        t = self._ftype(w)
        if bits(w, 14, 2) or bits(w, 0, 3):
            raise Unsupported('fcmp op')
        F, VT, VU, T, SF, SU, SET = FT[t]
        n, m, zero = bits(w, 5, 5), bits(w, 16, 5), bits(w, 3, 1)
        b = dec(0) if zero else V(SF, m)
        if self.opt.fpsr and bits(w, 4, 1):   # FCMPE: IOC on a quiet NaN too (packed flags, flags.py)
            return Assign(Field('nzcv'), H(f'cmpe_{F}', CPU, V(SF, n), b))
        return Assign(Field('nzcv'), H(f'cmp_{F}', CPU, V(SF, n), b))

    def fp_ccmp(self, w):
        t = self._ftype(w)
        F, VT, VU, T, SF, SU, SET = FT[t]
        n, m, cnd, nzcv = bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4), bits(w, 0, 4)
        cmp = 'cmpe' if self.opt.fpsr and bits(w, 4, 1) else 'cmp'   # FCCMPE (options.fpsr)
        return Assign(Field('nzcv'), Select(cond(cnd), H(f'{cmp}_{F}', CPU, V(SF, n), V(SF, m)), hxl(nzcv << 28)))

    def fp_csel(self, w):
        t = self._ftype(w)
        SU = FT[t][5]
        d, n, m, cnd = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4)
        return Assign(VFull(d), Select(cond(cnd), V(SU, n), V(SU, m)))

    def fp_imm(self, w):
        t = self._ftype(w)
        if bits(w, 5, 5):
            raise Unsupported('fmov imm5')
        imm8, d = bits(w, 13, 8), bits(w, 0, 5)
        return Assign(VFull(d), hxl(vfp_expand_imm(imm8, 32 << t)))

    def fp_fixed(self, w):
        sf, t, rmode, opc, scale, n, d = (bits(w, 31, 1), bits(w, 22, 2), bits(w, 19, 2), bits(w, 16, 3), bits(w, 10, 6),
                                          bits(w, 5, 5), bits(w, 0, 5))
        if t > 1:
            raise Unsupported('fixed type')
        if not sf and scale < 32:
            raise Unsupported('fixed scale')
        F, VT, VU, T, SF, SU, SET = FT[t]
        fb, ib = 64 - scale, 64 if sf else 32
        if rmode == 0 and opc in (2, 3):
            src = X(n) if sf else W(n)
            return fpset(SET, d, H(f'fromint_{F}', CPU, src, *ints(ib, opc & 1, fb)))
        if rmode == 3 and opc in (0, 1):
            return set_reg(sf, d, H(f'toint_{F}', CPU, V(SF, n), *ints(3, fb, ib, opc)))
        raise Unsupported('fixed opcode')

    def fp_int(self, w):
        sf, t, rmode, opc, n, d = bits(w, 31, 1), bits(w, 22, 2), bits(w, 19, 2), bits(w, 16, 3), bits(w, 5, 5), bits(w, 0, 5)
        if opc in (6, 7):  # FMOV
            if t == 2 and sf and rmode == 1:
                return set_reg(1, d, V('VHI64', n)) if opc == 6 else Assign(V('VHI64', d), X(n))
            if rmode or t != sf or t > 1:
                raise Unsupported('fmov general')
            if opc == 6:
                return set_reg(sf, d, V('VS64' if sf else 'VS32', n))
            return Assign(VFull(d), X(n) if sf else W(n))
        if t > 1:
            raise Unsupported('fp int type')
        F, VT, VU, T, SF, SU, SET = FT[t]
        ib = 64 if sf else 32
        if opc in (2, 3):
            if rmode:
                raise Unsupported('cvtf rmode')
            return fpset(SET, d, H(f'fromint_{F}', CPU, X(n) if sf else W(n), *ints(ib, opc & 1, 0)))
        if opc in (4, 5):
            if rmode:
                raise Unsupported('fcvta rmode')
            rm = 4
        else:
            rm = (0, 1, 2, 3)[rmode]
        return set_reg(sf, d, H(f'toint_{F}', CPU, V(SF, n), *ints(rm, 0, ib, opc & 1)))

    # ------------------------------------------------------------ loads / stores

    def ldst(self, w, pc):
        rt = bits(w, 0, 5)
        if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0:  # literal
            opc = bits(w, 30, 2)
            if opc == 3:
                raise Unsupported('ldr literal opc')
            addr = (pc + sext(bits(w, 5, 19), 19) * 4) & ((1 << 64) - 1)
            return Assign(VFull(rt), Load((32, 64, 128)[opc], hxl(addr)))
        if bits(w, 31, 1) == 0 and bits(w, 24, 6) in (0b001100, 0b001101):
            return self.ldst_struct(w)
        if bits(w, 27, 3) == 0b101:
            return self.ldst_pair(w)
        if bits(w, 27, 3) == 0b111:
            return self.ldst_reg(w)
        raise Unsupported(f'ldst simd {w:08x}')

    def ldst_pair(self, w):
        opc, mode, L = bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1)
        imm7, rt2, rn, rt = sext(bits(w, 15, 7), 7), bits(w, 10, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc == 3:
            raise Unsupported('pair opc 3')
        scale = 2 + opc
        off = imm7 << scale
        base = XS(rn)
        post, wb = mode == 1, mode in (1, 3)
        nb = 8 << scale
        sz = 1 << scale
        lines = [Decl('uint64_t', [(EA, base if post else offset(base, off))])]
        if L:
            a, b = Var('a', U128), Var('b', U128)
            lines.append(Decl('u128', [(a, Load(nb, EA)), (b, Load(nb, Bin('+', EA, dec(sz))))]))
            lines += [Assign(VFull(rt), a), Assign(VFull(rt2), b)]
        else:
            v1, v2 = (VFull(rt), VFull(rt2)) if scale == 4 else (V(f'VS{nb}', rt), V(f'VS{nb}', rt2))
            lines += [guard_store(mark_node(self.opt, EA, 2 * sz, rn), Store(nb, EA, v1), Store(nb, Bin('+', EA, dec(sz)), v2))]
        if wb:
            lines.append(Assign(REGS[rn], offset(EA, off) if post else EA))
        return Block(lines)

    def ldst_reg(self, w):
        size, opc, rn, rt = bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5), bits(w, 0, 5)
        if opc & 2:
            if size:
                raise Unsupported('ldst simd size')
            scale = 4
        else:
            scale = size
        L = opc & 1
        base = XS(rn)
        wb = None
        indexed = False
        if bits(w, 24, 2) == 1:
            ea = Bin('+', base, hxl(bits(w, 10, 12) << scale))
        elif bits(w, 24, 2) == 0:
            kind = bits(w, 10, 2)
            if bits(w, 21, 1):
                if kind != 2:
                    raise Unsupported('ldst simd reg kind')
                rm, option, S = bits(w, 16, 5), bits(w, 13, 3), bits(w, 12, 1)
                if option not in (2, 3, 6, 7):
                    raise Unsupported('ldst simd reg option')
                indexed = True
                ea = Bin('+', base, extend_expr(rm, option, scale if S else 0))
            else:
                imm9 = sext(bits(w, 12, 9), 9)
                if kind == 0:
                    ea = offset(base, imm9)
                elif kind == 1:
                    ea, wb = base, offset(base, imm9)
                elif kind == 3:
                    ea, wb = offset(base, imm9), EA
                else:
                    raise Unsupported('ldst simd unprivileged')
        else:
            raise Unsupported('ldst simd')
        parts = [Decl('uint64_t', [(EA, ea)])]
        nb = 8 << scale
        if L:
            parts.append(Assign(VFull(rt), Load(nb, EA)))
        else:
            mark = mark_node(self.opt, EA, 1 << scale, None if indexed else rn)
            parts.append(guard_store(mark, Store(nb, EA, VFull(rt) if scale == 4 else V(f'VS{nb}', rt))))
        if wb:
            parts.append(Assign(REGS[rn], wb))
        return Block(parts)

    def ldst_struct(self, w):
        Q, L, post, rm, rn, rt, sz = (bits(w, 30, 1), bits(w, 22, 1), bits(w, 23, 1), bits(w, 16, 5), bits(w, 5, 5),
                                      bits(w, 0, 5), bits(w, 10, 2))
        if not post and rm:
            raise Unsupported('ldst struct rm')
        base = XS(rn)
        if bits(w, 24, 1) == 0:  # multiple structures
            if bits(w, 21, 1):
                raise Unsupported('ldst multiple bit21')
            opc = bits(w, 12, 4)
            sel = {0: (4, 1), 2: (1, 4), 4: (3, 1), 6: (1, 3), 7: (1, 1), 8: (2, 1), 10: (1, 2)}.get(opc)
            if sel is None:
                raise Unsupported('ldst multiple opcode')
            selem, rpt = sel
            if sz == 3 and not Q and selem > 1:
                raise Unsupported('ldst multiple 1d')
            total = (8 << Q) * selem * rpt
            if selem == 1:  # LD1/ST1: whole registers
                regs = [(rt + i) % 32 for i in range(rpt)]
                step = 16 if Q else 8
                nb = 128 if Q else 64
                if L:
                    acc = Seq([Assign(VFull(r), Load(nb, Bin('+', EA, dec(i * step)))) for i, r in enumerate(regs)])
                else:
                    acc = Seq([Store(nb, Bin('+', EA, dec(i * step)), VFull(r) if Q else V('VS64', r))
                               for i, r in enumerate(regs)])
            else:
                acc = Do(H(f'sl_{"ldm" if L else "stm"}', CPU, *ints(Q, sz, selem, rpt, rt), EA))
        else:  # single structure
            opc, S, R = bits(w, 13, 3), bits(w, 12, 1), bits(w, 21, 1)
            scale = opc >> 1
            selem = ((opc & 1) << 1 | R) + 1
            if scale == 3:
                if not L or S:
                    raise Unsupported('ldnr')
                total = selem << sz
                acc = Do(H('sl_ldr', CPU, *ints(Q, sz, selem, rt), EA))
            else:
                if scale == 0:
                    idx = (Q << 3) | (S << 2) | sz
                elif scale == 1:
                    if sz & 1:
                        raise Unsupported('ld1 h size')
                    idx = (Q << 2) | (S << 1) | (sz >> 1)
                else:
                    if sz & 2:
                        raise Unsupported('ld1 s size')
                    if sz & 1:
                        if S:
                            raise Unsupported('ld1 d S')
                        idx, scale = Q, 3
                    else:
                        idx = (Q << 1) | S
                total = selem << scale
                acc = Do(H(f'sl_{"lds" if L else "sts"}', CPU, *ints(scale, selem, idx, rt), EA))
        parts = [Decl('uint64_t', [(EA, base)]), acc if L else guard_store(mark_node(self.opt, EA, total, rn), acc)]
        if post:
            parts.append(Assign(REGS[rn], Bin('+', EA, dec(total) if rm == 31 else X(rm))))
        return Block(parts)

    # ------------------------------------------------------------ CRC32

    @staticmethod
    def crc(w):
        sf, rm, C, sz, rn, rd = bits(w, 31, 1), bits(w, 16, 5), bits(w, 12, 1), bits(w, 10, 2), bits(w, 5, 5), bits(w, 0, 5)
        if (sz == 3) != bool(sf):
            raise Unsupported('crc size')
        val = X(rm) if sz == 3 else W(rm)
        return set_reg(0, rd, Call('CRC32C' if C else 'CRC32', [W(rn), val, dec(1 << sz)], U32))

