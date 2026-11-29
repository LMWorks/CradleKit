#!/usr/bin/env python3
"""Writes a pack of hand-made Ampere ops for t_gpu_ampere_orin (CG_TEST_AMPERE_ORIN), in ampere_orin_pack.py's layout:
the instructions the Orin recordings do not have, each a small program in the recordings' form (thread t's W words at
shared word t * W, its inputs then its outputs) with the outputs computed here from the operation's definition, not
recorded on hardware: IEEE 754 for the doubles and the directed half conversions (exact rationals), PTX's atom.cas for
ATOMS.CAS. A difference from these is a difference from the definition, which the console follows for them. One more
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
    ops = [op_atoms_cas(rng, False), op_atoms_cas(rng, True)]
    for rnd in range(4):
        ops.append(op_dfma(rng, rnd))
    # (Maxwell's comparison numbers: 1 LT, 2 EQ, 5 NE, 8 NAN, 13 NEU)
    ops.append(op_dsetp(rng, 1, 'dsetp_lt', lambda a, b: a < b))
    ops.append(op_dsetp(rng, 2, 'dsetp_eq', lambda a, b: a == b))
    ops.append(op_dsetp(rng, 5, 'dsetp_ne', lambda a, b: a != b and not (math.isnan(a) or math.isnan(b))))
    ops.append(op_dsetp(rng, 8, 'dsetp_nan', lambda a, b: math.isnan(a) or math.isnan(b)))
    ops.append(op_dsetp(rng, 13, 'dsetp_neu', lambda a, b: a != b or math.isnan(a) or math.isnan(b)))
    ops.append(op_bench_fmul_rz(rng))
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
