#!/usr/bin/env python3
"""Writes a pack of hand-made Ampere ops for t_gpu_ampere_orin (CG_TEST_AMPERE_ORIN), in ampere_orin_pack.py's layout:
the instructions the Orin recordings do not have, each a small program in the recordings' form (thread t's W words at
shared word t * W, its inputs then its outputs) with the outputs computed here from the operation's definition, not
recorded on hardware: IEEE 754 for the doubles and the directed half conversions (exact rationals), PTX's atom.cas for
ATOMS.CAS, and for FLO's and VABSDIFF's predicates, VABSDIFF4, IMAD.WIDE / IMAD.HI and IDP with a negated C and
F2FP.SATFINITE the models
CUDA probes on an RTX 4060 (Ada) agreed with (rest on Ada alone: no Orin recording has them). A difference from these
is a difference from the definition, which the console follows for them. One more
op is a benchmark (CG_TEST_AMPERE_ORIN_REPEAT times its dispatch): 1,024 chained FMUL.RZ on 32,768 rows.

  python3 gfx/tests/ampere_extra_pack.py /Volumes/Working/tmp/cradlekit_extra.bin
  CG_TEST_AMPERE_ORIN=/Volumes/Working/tmp/cradlekit_extra.bin build/<target>/gfx/tests/t_gpu_ampere_orin

Encodings: Mesa NAK sm70_encode.rs (MIT) as the translator reads them (gfx/shader/eden/shader_recompiler/frontend/
ampere/); the rows are random with a fixed seed."""
import math
import random
import struct
import sys
from fractions import Fraction

G7 = 7 << 12   # guard PT
RZ = 255


def insn(lo, hi):
    return struct.pack('<QQ', lo, hi)


def s2r(rd, sr):
    return insn(0x919 | G7 | rd << 16, sr << 8)


def imad_imm(rd, ra, imm, rc):
    return insn(0x824 | G7 | rd << 16 | ra << 24 | imm << 32, rc | 7 << 17)


def lds(rd, ra, off):
    return insn(0x984 | G7 | rd << 16 | ra << 24 | off << 40, 4 << 9)


def sts(ra, rs, off):
    return insn(0x388 | G7 | ra << 24 | rs << 32 | off << 40, 4 << 9)


def exit_():
    return insn(0x94d | G7, 7 << 23)


def program(w, body):
    """R8 = the thread's row (bytes), then body, then EXIT"""
    return s2r(8, 33) + imad_imm(8, 8, 4 * w, RZ) + b''.join(body) + exit_()


# ---- references

def f64(u):
    return struct.unpack('<d', struct.pack('<Q', u))[0]


def bits64(d):
    return struct.unpack('<Q', struct.pack('<d', d))[0]


def round_fraction(x, mode, mant, emin, emax):
    """x (a Fraction, not zero) to the binary format with mant significand bits (with the leading one), exponents
    emin..emax, rounded by mode ('rn', 'rz', 'rm', 'rp'): (sign, magnitude as a Fraction) or None for infinity"""
    sign = x < 0
    a = -x if sign else x
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    e = max(e, emin)
    q = Fraction(2) ** (e - mant + 1)
    n = a / q
    k = math.floor(n)
    r = n - k
    if mode == 'rn':
        k += 1 if r > Fraction(1, 2) or (r == Fraction(1, 2) and k % 2) else 0
    elif (mode == 'rp' and not sign) or (mode == 'rm' and sign):
        k += 1 if r else 0
    v = k * q
    if v >= Fraction(2) ** (emax + 1):
        if mode == 'rz' or (mode == 'rp' and sign) or (mode == 'rm' and not sign):
            v = (Fraction(2) ** mant - 1) * Fraction(2) ** (emax - mant + 1)
        else:
            return sign, None
    return sign, v


def to_f64_bits(x, mode, zero_sign=False):
    if x == 0:
        return (1 << 63) if zero_sign else 0
    sign, v = round_fraction(x, mode, 53, -1022, 1023)
    d = math.inf if v is None else float(v)   # (v is exact in a double)
    return bits64(-d if sign else d)


def to_f16_bits(x, mode, zero_sign=False):
    if x == 0:
        return 0x8000 if zero_sign else 0
    sign, v = round_fraction(x, mode, 11, -14, 15)
    if v is None:
        h = 0x7c00
    elif v == 0:
        h = 0
    else:
        e = v.numerator.bit_length() - v.denominator.bit_length()
        if Fraction(2) ** e > v:
            e -= 1
        if e < -14:
            h = int(v / Fraction(2) ** -24)
        else:
            h = (e + 15) << 10 | int(v / Fraction(2) ** (e - 10)) - 1024
    return (0x8000 if sign else 0) | h


def rand_double(rng):
    """normal doubles across a moderate range, some of them repeated or negated to give exact cases"""
    m = rng.getrandbits(52)
    e = rng.randint(1023 - 60, 1023 + 60)
    return (rng.getrandbits(1) << 63) | (e << 52) | m


def rand_float(rng):
    special = [0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7f7fffff, 0xff7fffff, 0x477fe000, 0x477ff000,
               0x38800000, 0x33800000, 0x33000000, 0x387fc000, 0x3f800000]
    if rng.random() < 0.1:
        return rng.choice(special)
    return (rng.getrandbits(1) << 31) | rng.randint(0x30000000, 0x48000000)


def f32(u):
    return struct.unpack('<f', struct.pack('<I', u))[0]


# ---- the ops

def op_atoms_cas(rng, cast):
    # ins: the word (init), expected, new; outs: Rd (old, or 1 / 0 with .CAST), the word after
    w = 5
    code = program(w, [lds(4, 8, 4), lds(5, 8, 8),
                       insn(0x38d | G7 | 6 << 16 | 8 << 24 | 4 << 32, 5 | (1 << 23 if cast else 0)),   # (Rc R5 at 64; .CAST 87)
                       lds(7, 8, 0), sts(8, 6, 12), sts(8, 7, 16)])
    rows = []
    for _ in range(1024):
        init = rng.getrandbits(32)
        expected = init if rng.random() < 0.5 else rng.getrandbits(32)
        new = rng.getrandbits(32)
        swapped = expected == init
        rows.append([init, expected, new, (1 if swapped else 0) if cast else init, new if swapped else init])
    return ('atoms_cast' if cast else 'atoms_cas', 'shared', 'uuu', 'uu', code, rows)


def op_dfma(rng, rnd):
    # DFMA R4, R4, R6, R10 (pairs): ins a lo/hi, b lo/hi, c lo/hi; outs d lo/hi
    w = 8
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(6, 8, 8), lds(7, 8, 12), lds(10, 8, 16), lds(11, 8, 20),
                       insn(0x22b | G7 | 4 << 16 | 4 << 24 | 6 << 32, 10 | rnd << 14),
                       sts(8, 4, 24), sts(8, 5, 28)])
    mode = ['rn', 'rm', 'rp', 'rz'][rnd]
    rows = []
    for _ in range(1024):
        a, b = rand_double(rng), rand_double(rng)
        if rng.random() < 0.3:   # (c near -a * b: cancellation)
            c = bits64(-(f64(a) * f64(b))) ^ rng.getrandbits(8)
        else:
            c = rand_double(rng)
        x = Fraction(f64(a)) * Fraction(f64(b)) + Fraction(f64(c))
        prod_neg = (f64(a) < 0) != (f64(b) < 0)
        zero_sign = (prod_neg and f64(c) < 0) if x == 0 else False
        if x == 0 and mode == 'rm':
            zero_sign = True
        d = to_f64_bits(x, mode, zero_sign)
        rows.append([a & 0xffffffff, a >> 32, b & 0xffffffff, b >> 32, c & 0xffffffff, c >> 32,
                     d & 0xffffffff, d >> 32])
    return (f'dfma_{mode}', 'f64', 'uuuuuu', 'uu', code, rows)


def op_dsetp(rng, cmp, name, test):
    # DSETP P0, PT, R4, R6 (comparison cmp, AND PT); SEL R7, R9 (= 1), RZ, P0: outs 1 / 0
    w = 5
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(6, 8, 8), lds(7, 8, 12),
                       insn(0x810 | G7 | 9 << 16 | RZ << 24 | 1 << 32, RZ | 7 << 17 | 7 << 20 | 0xf << 23),
                       insn(0x22a | G7 | 4 << 24 | 6 << 32, cmp << 12 | 7 << 20 | 7 << 23),
                       insn(0x207 | G7 | 7 << 16 | 9 << 24 | RZ << 32, RZ),
                       sts(8, 7, 16)])
    rows = []
    nan = 0x7ff8000000000000
    for _ in range(1024):
        a = rand_double(rng)
        r = rng.random()
        b = a if r < 0.25 else (a ^ (1 << 63)) if r < 0.35 else nan if r < 0.45 else rand_double(rng)
        if rng.random() < 0.05:
            a = nan
        fa, fb = f64(a), f64(b)
        rows.append([a & 0xffffffff, a >> 32, b & 0xffffffff, b >> 32, 1 if test(fa, fb) else 0])
    return (name, 'f64', 'uuuu', 'u', code, rows)


def op_f2f_f16(rng, recorded_code, rnd):
    # the recorded F2F.F16.F32.RZ program with another rounding (78-79)
    code = bytearray(recorded_code)
    for at in range(0, len(code), 16):
        lo, hi = struct.unpack_from('<QQ', code, at)
        if lo & 0x1ff == 0x104:
            hi = (hi & ~(3 << 14)) | rnd << 14
            struct.pack_into('<QQ', code, at, lo, hi)
    mode = ['rn', 'rm', 'rp', 'rz'][rnd]
    rows = []
    for _ in range(1024):
        u = rand_float(rng)
        x = f32(u)
        if math.isinf(x):
            h = (0x8000 if x < 0 else 0) | 0x7c00
        else:
            h = to_f16_bits(Fraction(x), mode, u >> 31 == 1)
        rows.append([u, h])
    return (f'f2f_f16_{mode}', 'convert', 'f', 'h', bytes(code), rows)


def fmul_rz(x, y):
    """x * y rounded toward zero, both normal floats with a normal product (bits in, bits out)"""
    ma, mb = (x & 0x7fffff) | 0x800000, (y & 0x7fffff) | 0x800000
    e = ((x >> 23) & 0xff) + ((y >> 23) & 0xff) - 127
    m = ma * mb   # (47 or 48 bits)
    if m >> 47:
        m >>= 24
        e += 1
    else:
        m >>= 23
    return ((x ^ y) & 0x80000000) | (e << 23) | (m & 0x7fffff)


def op_bench_fmul_rz(rng, steps=1024, rows=32768):
    """A chain of FMUL.RZ R4, R4, R5 (the directed rounding the games' fragment programs use most: an interpolated
    attribute times a reciprocal), long enough to time; checked as the other ops are"""
    w = 3
    body = [lds(4, 8, 0), lds(5, 8, 4)]
    body += [insn(0x220 | G7 | 4 << 16 | 4 << 24 | 5 << 32, 3 << 14 | 4 << 20) for _ in range(steps)]
    body.append(sts(8, 4, 8))
    out = []
    for _ in range(rows):
        x = 0x3f800000 | rng.getrandbits(23)                               # [1, 2)
        y = (0x3f7e0000 + rng.getrandbits(18)) if rng.random() < 0.5 else (0x3f800000 | rng.getrandbits(16))
        v = x
        for _ in range(steps):
            v = fmul_rz(v, y)
        out.append([x, y, v])
    return (f'bench_fmul_rz_{steps}', 'bench', 'uu', 'u', program(w, body), out)


# ---- integer forms whose definitions come from CUDA probes on Ada (patched instructions in sm_89 kernels), not from
# the Orin recordings: FLO's and VABSDIFF's predicates, VABSDIFF4, IMAD.WIDE / IMAD.HI with a negated C pair, IDP's
# negated C

def mov1(rd):
    return insn(0x810 | G7 | rd << 16 | RZ << 24 | 1 << 32, RZ | 7 << 17 | 7 << 20 | 0xf << 23)   # IADD3 rd, RZ, 1, RZ


def sel_p0(rd, one):
    return insn(0x207 | G7 | rd << 16 | one << 24 | RZ << 32, RZ)   # SEL rd, one, RZ, P0


def edge_words(rng):
    r = rng.random()
    if r < 0.15:
        return rng.choice([0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0xfffffffe])
    if r < 0.3:
        return rng.getrandbits(rng.randrange(1, 32))
    return rng.getrandbits(32)


def op_flo(rng, signed, sh):
    # FLO R6, P0, R4 (73 signed, 74 .SH); outs: R6, P0 (1 / 0): P0 whether a bit was found
    w = 3
    code = program(w, [lds(4, 8, 0), mov1(9),
                       insn(0x300 | G7 | 6 << 16 | 4 << 32, signed << 9 | sh << 10),
                       sel_p0(7, 9), sts(8, 6, 4), sts(8, 7, 8)])
    rows = []
    for _ in range(1024):
        a = edge_words(rng)
        v = a - (1 << 32) if signed and a >> 31 else a
        if signed:
            m = a if v >= 0 else ~a & 0xffffffff
        else:
            m = a
        r = m.bit_length() - 1 if m else -1
        found = r >= 0
        if sh and found:
            r = 31 - r
        rows.append([a, r & 0xffffffff, 1 if found else 0])
    return (f'flo_{"s" if signed else "u"}{"_sh" if sh else ""}_pred', 'int', 'u', 'uu', code, rows)


def op_vabsdiff(rng, v4, signed, acc):
    # VABSDIFF(4) R6, P0, R4, R5, R10; outs: R6, P0 (the carry out of the accumulation)
    w = 5
    hi = 10 | (0 if signed else 1) << 9 | (acc << 11 if v4 else 0) if v4 else 10 | signed << 9
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(10, 8, 8), mov1(9),
                       insn((0x215 if v4 else 0x214) | G7 | 6 << 16 | 4 << 24 | 5 << 32, hi),
                       sel_p0(7, 9), sts(8, 6, 12), sts(8, 7, 16)])

    def sx(v, b):
        v &= (1 << b) - 1
        return v - (1 << b) if v >> (b - 1) else v
    rows = []
    for _ in range(1024):
        a, b, c = edge_words(rng), edge_words(rng), edge_words(rng)
        if v4:
            ds = [abs((sx(a >> 8 * i, 8) if signed else a >> 8 * i & 255) - (sx(b >> 8 * i, 8) if signed else b >> 8 * i & 255))
                  for i in range(4)]
            if acc:
                t = sum(ds) + c
                r, p = t & 0xffffffff, int(t >> 32 != 0)
            else:
                r, p = sum(d << 8 * i for i, d in enumerate(ds)), 0
        else:
            t = abs((sx(a, 32) if signed else a) - (sx(b, 32) if signed else b)) + c
            r, p = t & 0xffffffff, int(t >> 32 != 0)
        rows.append([a, b, c, r, p])
    name = ('vabsdiff4' if v4 else 'vabsdiff') + ('_s' if signed else '_u') + ('_acc' if v4 and acc else '')
    return (name, 'int', 'uuu', 'uu', code, rows)


def op_imad_negc(rng, hi_form, ex):
    # IMAD.WIDE.U32 R6, R4, R5, -R10 (pair) / IMAD.HI.U32 R6, R4, R5, -R10; .X (74) with no carry in (!PT): ~C
    w = 5 if hi_form else 6
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(10, 8, 8), lds(11, 8, 12),
                       insn((0x227 if hi_form else 0x225) | G7 | 6 << 16 | 4 << 24 | 5 << 32,
                            10 | 1 << 11 | ex << 10 | 7 << 17 | 0xf << 23),
                       sts(8, 6, 16)] + ([] if hi_form else [sts(8, 7, 20)]))
    m64 = (1 << 64) - 1
    rows = []
    for _ in range(1024):
        a, b, cl, ch = edge_words(rng), edge_words(rng), edge_words(rng), edge_words(rng)
        c = cl | ch << 32
        c = (~c & m64) if ex else (-c & m64)
        t = (a * b + c) & m64
        rows.append([a, b, cl, ch, t >> 32] if hi_form else [a, b, cl, ch, t & 0xffffffff, t >> 32])
    name = ('imad_hi' if hi_form else 'imad_wide') + ('_x_notc' if ex else '_negc')
    return (name, 'int', 'uuuu', 'u' if hi_form else 'uu', code, rows)


def op_idp_negc(rng):
    # IDP.4A.U8.U8 R6, R4, R5, -R10 (75): the bytes' dot product minus c
    w = 4
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(10, 8, 8),
                       insn(0x226 | G7 | 6 << 16 | 4 << 24 | 5 << 32, 10 | 1 << 11), sts(8, 6, 12)])
    rows = []
    for _ in range(1024):
        a, b, c = edge_words(rng), edge_words(rng), edge_words(rng)
        d = sum((a >> 8 * k & 255) * (b >> 8 * k & 255) for k in range(4))
        rows.append([a, b, c, (d - c) & 0xffffffff])
    return ('idp_4a_negc', 'int', 'uuu', 'u', code, rows)


def op_f2fp_satfinite(rng, bf16):
    # F2FP.SATFINITE(.BF16).F32.PACK_AB R6, R4, R5: a to the high half, b to the low one, nearest even, an infinite
    # result the largest finite one of its sign, NaN 0x7fff (the model CUDA probes on Ada agreed with)
    w = 3
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4),
                       insn(0x23e | G7 | 6 << 16 | 4 << 24 | 5 << 32, 1 << 13 | bf16 << 12), sts(8, 6, 8)])

    def half(u):
        if u & 0x7fffffff > 0x7f800000:
            return 0x7fff
        if bf16:
            h = ((u + 0x7fff + (u >> 16 & 1)) & 0xffffffff) >> 16
            return h - 1 if h & 0x7fff == 0x7f80 else h
        neg = u >> 31
        x = Fraction(f32(u & 0x7fffffff)) if u & 0x7fffffff != 0x7f800000 else None
        h = 0x7c00 if x is None else to_f16_bits(x, 'rn')
        h = 0x7bff if h == 0x7c00 else h
        return h | neg << 15
    rows = []
    for _ in range(1024):
        a, b = rand_float(rng), rand_float(rng)
        rows.append([a, b, half(a) << 16 | half(b)])
    return ('f2fp_satfinite_' + ('bf16' if bf16 else 'f16'), 'convert', 'uu', 'u', code, rows)


def op_i2ip(rng, size, sat, c_mode):
    # I2IP.<size>.S32(.SAT / .SATRELU) R6, R4, R5, R10 (76-78 size, 74 no saturation, 75 .SATRELU, 72-73 C's part)
    bits = [8, 8, 16, 16, 2, 2, 4, 4][size]
    signed = size & 1
    w = 4
    hi = 10 | size << 12 | (sat == 'nosat') << 10 | (sat == 'relu') << 11 | c_mode << 8
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(10, 8, 8), insn(0x239 | G7 | 6 << 16 | 4 << 24 | 5 << 32, hi),
                       sts(8, 6, 12)])
    lo_, hi_ = (-(1 << bits - 1), (1 << bits - 1) - 1) if signed else (0, (1 << bits) - 1)

    def conv(x):
        x = x - (1 << 32) if x >> 31 else x
        if sat == 'relu':
            x = max(x, 0)
        if sat != 'nosat':
            x = min(max(x, lo_), hi_)
        return x & ((1 << bits) - 1)
    rows = []
    for _ in range(1024):
        a, b, c = edge_words(rng), edge_words(rng), edge_words(rng)
        r = conv(a) << bits | conv(b)
        if bits != 16:
            r |= (c >> 16 << 16) if c_mode == 1 else (c << 2 * bits) & 0xffffffff
        rows.append([a, b, c, r & 0xffffffff])
    return (f'i2ip_{"usus"[signed]}{bits}_{sat}' + ('_h1' if c_mode == 1 else ''), 'int', 'uuu', 'u', code, rows)


def op_f2ip(rng, s8, relu, ntz, rz, h1):
    # F2IP.(U8|S8).F32 R6, R4, R5, R10: 76 S8, 75 .RELU, 74 .NTZ, 78-79 the rounding (0 nearest even, 3 toward zero),
    # 72 C's high half
    w = 4
    hi = 10 | h1 << 8 | ntz << 10 | relu << 11 | s8 << 12 | (3 if rz else 0) << 14
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(10, 8, 8), insn(0x243 | G7 | 6 << 16 | 4 << 24 | 5 << 32, hi),
                       sts(8, 6, 12)])

    def byte(u):
        x = f32(u)
        if math.isnan(x):
            return 0 if ntz or relu else 0x80
        if not math.isinf(x):
            x = math.trunc(x) if rz else round(x)
        lo_, hi_ = (0 if relu else -128, 127) if s8 else (0, 255)
        return int(min(max(x, lo_), hi_)) & 255
    rows = []
    for _ in range(1024):
        a, b = rand_float(rng) if rng.random() < 0.5 else rng.getrandbits(1) << 31 | rng.randint(0x3e000000, 0x43900000), \
            rand_float(rng) if rng.random() < 0.5 else rng.getrandbits(1) << 31 | rng.randint(0x3e000000, 0x43900000)
        if rng.random() < 0.05:
            a = 0x7fc00000
        c = rng.getrandbits(32)
        rows.append([a, b, c, (byte(a) << 8 | byte(b) | ((c >> 16 << 16) if h1 else (c << 16) & 0xffffffff))])
    name = 'f2ip_' + ('s8' if s8 else 'u8') + ('_relu' if relu else '') + ('_ntz' if ntz else '') + ('_rz' if rz else '') + \
        ('_h1' if h1 else '')
    return (name, 'convert', 'uuu', 'u', code, rows)


def op_hmnmx2_ftz(rng, nan_mode):
    # HMNMX2.FTZ R6, R4, R5, PT (the minimum): a subnormal lane its sign's zero first (halves)
    w = 3
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4),
                       insn(0x240 | G7 | 6 << 16 | 4 << 24 | 5 << 32, 1 << 16 | nan_mode << 17 | 7 << 23), sts(8, 6, 8)])

    def key(v):
        return 0xffff - v if v & 0x8000 else v | 0x8000

    def isnan(v):
        return (v & 0x7fff) > 0x7c00

    def lane(a, b):
        a = a & 0x8000 if a & 0x7c00 == 0 else a
        b = b & 0x8000 if b & 0x7c00 == 0 else b
        if isnan(a) or isnan(b):
            return 0x7fff if nan_mode or (isnan(a) and isnan(b)) else (b if isnan(a) else a)
        return a if key(a) < key(b) else b

    def h():
        r = rng.random()
        if r < 0.3:
            return rng.getrandbits(1) << 15 | rng.getrandbits(10)
        if r < 0.35:
            return rng.choice([0x7c00, 0xfc00, 0x7e00, 0x0000, 0x8000])
        return rng.getrandbits(16)
    rows = []
    for _ in range(1024):
        a, b = h() | h() << 16, h() | h() << 16
        rows.append([a, b, lane(a >> 16, b >> 16) << 16 | lane(a & 0xffff, b & 0xffff)])
    return ('hmnmx2_ftz' + ('_nan' if nan_mode else ''), 'f16x2', 'uu', 'u', code, rows)


def op_bfma2_h0nh1(rng):
    # HFMA2.BF16_V2 R6, R4, R5.H0_NH1, R10: the high lane a.hi * b.lo + c.hi, the low a.lo * -b.hi + c.lo, each rounded
    # once to bfloat16 (nearest even; NaN 0x7fff)
    w = 4
    code = program(w, [lds(4, 8, 0), lds(5, 8, 4), lds(10, 8, 8),
                       insn(0x231 | G7 | 6 << 16 | 4 << 24 | 5 << 32, 10 | 1 << 21 | 1 << 22), sts(8, 6, 12)])

    def val(h):
        e, m, s = h >> 7 & 0xff, h & 0x7f, -1 if h >> 15 else 1
        if e == 0xff:
            return None
        return s * (Fraction(m, 128) * Fraction(2) ** -126 if e == 0 else (1 + Fraction(m, 128)) * Fraction(2) ** (e - 127))

    def bf(x):
        if x == 0:
            return 0
        s, x = (0x8000 if x < 0 else 0), abs(x)
        e = x.numerator.bit_length() - x.denominator.bit_length()
        if Fraction(2) ** e > x:
            e -= 1
        e = max(e, -126)
        q = x / Fraction(2) ** (e - 7)
        n = int(q)
        if q - n > Fraction(1, 2) or (q - n == Fraction(1, 2) and n & 1):
            n += 1
        if n >= 256:
            n //= 2
            e += 1
        if e > 127:
            return s | 0x7f80
        return s | (n if n < 128 else (e + 127) << 7 | (n - 128))

    def lane(a, b, c):
        va, vb, vc = val(a), val(b), val(c)
        return None if None in (va, vb, vc) else bf(va * vb + vc)

    def h():   # (normal bfloat16s: a host flushing float subnormals, as the RTX 4060's Vulkan does, would differ)
        return rng.getrandbits(1) << 15 | rng.randint(0x3000, 0x4f7f)
    rows = []
    while len(rows) < 1024:
        a, b, c = h() | h() << 16, h() | h() << 16, h() | h() << 16
        hi = lane(a >> 16, b & 0xffff, c >> 16)
        lo = lane(a & 0xffff, b >> 16 ^ 0x8000, c & 0xffff)
        rows.append([a, b, c, hi << 16 | lo])
    return ('bfma2_h0_nh1', 'bf16x2', 'uuu', 'u', code, rows)


def op_atoms_cas64(rng, cast):
    # ATOMS.CAS.64 R10, [R8], R4 (the expected pair), R6 (the new pair) on the row's own first pair (size 73-75 = 2; with
    # .CAST, 87, R10 = 1 / 0 and R11 = 0). ins: the pair (init), expected, new; outs: R10, R11, the pair after. Needs
    # CgShaderHost.shared_int64_atomics (refused without it: the op is then not run)
    w = 10
    code = program(w, [lds(4, 8, 8), lds(5, 8, 12), lds(6, 8, 16), lds(7, 8, 20),
                       insn(0x38d | G7 | 10 << 16 | 8 << 24 | 4 << 32, 6 | 2 << 9 | (1 << 23 if cast else 0)),
                       lds(12, 8, 0), lds(13, 8, 4), sts(8, 10, 24), sts(8, 11, 28), sts(8, 12, 32), sts(8, 13, 36)])
    rows = []
    for _ in range(1024):
        init = rng.getrandbits(64)
        r = rng.random()
        expected = init if r < 0.4 else init ^ (rng.getrandbits(32) << 32) if r < 0.6 else rng.getrandbits(64)
        new = rng.getrandbits(64)
        swapped = expected == init
        after = new if swapped else init
        rd = (1 if swapped else 0) if cast else init
        rows.append([init & 0xffffffff, init >> 32, expected & 0xffffffff, expected >> 32, new & 0xffffffff, new >> 32,
                     rd & 0xffffffff, rd >> 32, after & 0xffffffff, after >> 32])
    return ('atoms_cast64' if cast else 'atoms_cas64', 'shared', 'uuuuuu', 'uuuu', code, rows)


def suatom64(rd, ra, rb, size, op, cas=False):
    # SUATOM.D.2D[.CAS].<size> Rd, [Ra], Rb, c[2][0x30] (the bound handle; dim 61-63 = 3, size 73-75, operation 87-90)
    return insn((0x595 if cas else 0x593) | G7 | rd << 16 | ra << 24 | rb << 32 | (0x30 // 4) << 40 | 2 << 54 | 3 << 61,
                size << 9 | 7 << 17 | (0 if cas else op << 23))


def op_suatom64(rng, size, op, cas=False):
    # 64-bit surface atomics on texel (workgroup * 32 + thread, 0) of a 1,024 x 1 R64_UINT image: EXCH sets it to init,
    # then the operation (U64: ADD, MIN, MAX, AND, OR, XOR, EXCH; S64: MIN, MAX; CAS.64: expected, new), then ADD 0 reads
    # it back. ins: init, value (CAS: expected, new); outs: the operation's old pair, the texel after. The models CUDA
    # probes on Ada agreed with (sured / suatom .u64 / .s64 patched to each operation). Needs
    # CgShaderHost.image_int64_atomics
    w = 10 if cas else 8
    body = [s2r(10, 37), s2r(11, 33), imad_imm(10, 10, 32, 11),
            insn(0x810 | G7 | 11 << 16 | RZ << 24, RZ | 7 << 17 | 7 << 20 | 0xf << 23),   # IADD3 R11, RZ, 0, RZ (y)
            lds(4, 8, 0), lds(5, 8, 4), lds(20, 8, 8), lds(21, 8, 12)]
    if cas:
        body += [lds(22, 8, 16), lds(23, 8, 20)]
    body += [suatom64(12, 10, 4, 2, 8)]
    body += [suatom64(14, 10, 20, 2, 0, cas=True)] if cas else [suatom64(14, 10, 20, size, op)]
    body += [suatom64(16, 10, RZ, 2, 0)]
    o = 24 if cas else 16
    body += [sts(8, 14, o), sts(8, 15, o + 4), sts(8, 16, o + 8), sts(8, 17, o + 12)]
    code = program(w, body)
    m = (1 << 64) - 1

    def sx(v):
        return v - (1 << 64) if v >> 63 else v
    rows = []
    for _ in range(1024):
        init, v = rng.getrandbits(64), rng.getrandbits(64)
        if rng.random() < 0.3:
            v = init ^ rng.getrandbits(8)
        if cas:
            new = rng.getrandbits(64)
            after = new if v == init else init
            rows.append([init & 0xffffffff, init >> 32, v & 0xffffffff, v >> 32, new & 0xffffffff, new >> 32,
                         init & 0xffffffff, init >> 32, after & 0xffffffff, after >> 32])
            continue
        if op == 0:
            after = (init + v) & m
        elif op in (1, 2):
            f = min if op == 1 else max
            after = (f(sx(init), sx(v)) & m) if size == 5 else f(init, v)
        else:
            after = {5: init & v, 6: init | v, 7: init ^ v, 8: v}[op]
        rows.append([init & 0xffffffff, init >> 32, v & 0xffffffff, v >> 32,
                     init & 0xffffffff, init >> 32, after & 0xffffffff, after >> 32])
    name = 'suatom64_cas' if cas else 'suatom64_%s_%s' % ({2: 'u', 5: 's'}[size], ['add', 'min', 'max', '', '', 'and', 'or', 'xor', 'exch'][op])
    return (name, 'image', 'uuuuuu' if cas else 'uuuu', 'uuuu', code, rows)


def recorded_program(orin_pack, name):
    """the program of one recorded op from the Orin pack (ampere_orin_pack.py's output)"""
    b = open(orin_pack, 'rb').read()
    at = 8
    (count,) = struct.unpack_from('<I', b, at)
    at += 4

    def s():
        nonlocal at
        (n,) = struct.unpack_from('<H', b, at)
        at += 2
        v = b[at:at + n].decode()
        at += n
        return v
    for _ in range(count):
        n, _, ins, outs, _ = s(), s(), s(), s(), s()
        _, cases, pb = struct.unpack_from('<III', b, at)
        at += 12
        prog = b[at:at + pb]
        at += pb + 4 * cases * (len(ins) + len(outs))
        if n == name:
            return prog
    sys.exit(f'{name} is not in {orin_pack}')


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit('usage: ampere_extra_pack.py OUT [ORIN_PACK (for the F2F programs)]')
    rng = random.Random(20261129)
    ops = [op_atoms_cas(rng, False), op_atoms_cas(rng, True), op_atoms_cas64(rng, False), op_atoms_cas64(rng, True)]
    for rnd in range(4):
        ops.append(op_dfma(rng, rnd))
    # (Maxwell's comparison numbers: 1 LT, 2 EQ, 5 NE, 8 NAN, 13 NEU)
    ops.append(op_dsetp(rng, 1, 'dsetp_lt', lambda a, b: a < b))
    ops.append(op_dsetp(rng, 2, 'dsetp_eq', lambda a, b: a == b))
    ops.append(op_dsetp(rng, 5, 'dsetp_ne', lambda a, b: a != b and not (math.isnan(a) or math.isnan(b))))
    ops.append(op_dsetp(rng, 8, 'dsetp_nan', lambda a, b: math.isnan(a) or math.isnan(b)))
    ops.append(op_dsetp(rng, 13, 'dsetp_neu', lambda a, b: a != b or math.isnan(a) or math.isnan(b)))
    ops.append(op_bench_fmul_rz(rng))
    for signed in (0, 1):
        for sh in (0, 1):
            ops.append(op_flo(rng, signed, sh))
    for signed in (0, 1):
        ops.append(op_vabsdiff(rng, False, signed, 0))
        for acc in (0, 1):
            ops.append(op_vabsdiff(rng, True, signed, acc))
    for hi_form in (0, 1):
        for ex in (0, 1):
            ops.append(op_imad_negc(rng, hi_form, ex))
    ops.append(op_idp_negc(rng))
    for bf16 in (0, 1):
        ops.append(op_f2fp_satfinite(rng, bf16))
    for size in range(8):
        for sat in ('sat', 'nosat', 'relu'):
            if sat == 'relu' and not size & 1:
                continue
            for c_mode in ((0, 1) if size < 2 else (0,) if size < 4 else (2,)):
                ops.append(op_i2ip(rng, size, sat, c_mode))
    for s8, relu, ntz, rz, h1 in ((0, 0, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 1, 1, 0), (0, 0, 0, 0, 1), (1, 0, 0, 0, 0),
                                  (1, 0, 1, 1, 0), (1, 1, 0, 0, 0), (1, 1, 1, 1, 0)):
        ops.append(op_f2ip(rng, s8, relu, ntz, rz, h1))
    for nan_mode in (0, 1):
        ops.append(op_hmnmx2_ftz(rng, nan_mode))
    ops.append(op_bfma2_h0nh1(rng))
    for size, op in ((2, 0), (2, 1), (2, 2), (2, 5), (2, 6), (2, 7), (2, 8), (5, 1), (5, 2)):
        ops.append(op_suatom64(rng, size, op))
    ops.append(op_suatom64(rng, 2, 0, cas=True))
    if len(sys.argv) == 3:
        rz = recorded_program(sys.argv[2], 'f2f_f16_rz')
        for rnd in (1, 2):
            ops.append(op_f2f_f16(rng, rz, rnd))
    parts = [b'CGAO', struct.pack('<II', 1, len(ops))]

    def s(v):
        e = v.encode()
        return struct.pack('<H', len(e)) + e
    for name, family, ins, outs, code, rows in ops:
        parts += [s(name), s(family), s(ins), s(outs), s('hand-made: the outputs from the definition'),
                  struct.pack('<III', 1, len(rows), len(code)), code]
        parts += [struct.pack(f'<{len(r)}I', *r) for r in rows]
    open(sys.argv[1], 'wb').write(b''.join(parts))
    print(f'{sys.argv[1]}: {len(ops)} ops')


if __name__ == '__main__':
    main()
