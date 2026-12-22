# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from LAS Recomp tools/lifter.py @ da35b83 (MIT, Copyright (c) 2026 Peiikai), through TotK Recomp, DKB Recomp
# (recomp/lifter.py @ 465a0f1) and Orbitals (recomp/lifter.py @ c7036a4); merged here.
"""AArch64 -> C static recompiler.

Integer, memory, and control flow are translated to C. FP/SIMD instructions (and CRC32) are
either re-emitted as inline assembly (simd='asm', AArch64 hosts), with guest V registers
loaded from / stored to the Cpu struct around each batch, so their semantics are
bit-exact by construction, or lowered to portable C (simd='c', cradlelift/simd_c.py + rt/simd.h).
Emitted behaviour that differs between games comes from an Options (cradlelift/options.py).

Each instruction's C is built as a cradlelift/sem.py tree (Insn.sem), which prints the C text (Insn.code, .cond and
.target stay that text) and which the LLVM IR backend (cradlelift/ir.py) lowers. simd_c.py still writes text, kept as
sem.Raw.
"""
from .options import Options
from .sem import (CPU, INT, REGS, SP, U32, U64, U128, ZERO32, ZERO64, AddrOf, Assign, Bin, Block, Call, Cast, Comment, Cond, Prestore,
                  Decl, Discard, Do, Expr, Field, Host, If, Lit, Load, Mark, Paren, Ptr, RawExpr, Reg, Select, Seq, Stmt,
                  Store, Sym, Un, Var, dec, hxl)

# Cpu struct offsets (must match rt/cpu.h)
OFF_X = 0
OFF_SP = 256
OFF_PC = 264
OFF_NZCV = 272
OFF_V = 512

COND_NAMES = ['eq', 'ne', 'cs', 'cc', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le', 'al', 'nv']
SCRATCH = [9, 10, 11, 12, 13, 14, 15, 16, 17]


class Unsupported(Exception):
    pass


def bits(w, lo, n):
    return (w >> lo) & ((1 << n) - 1)


def sext(v, n):
    return v - (1 << n) if v & (1 << (n - 1)) else v


def ones(n):
    return (1 << n) - 1


def ror(v, r, size):
    r %= size
    return ((v >> r) | (v << (size - r))) & ones(size) if r else v


def replicate(v, esize, size):
    out = 0
    for i in range(0, size, esize):
        out |= v << i
    return out


def decode_bit_masks(N, imms, immr, size, immediate):
    x = (N << 6) | (~imms & 0x3F)
    if x == 0:
        raise Unsupported('reserved bitmask')
    length = x.bit_length() - 1
    if length < 1:
        raise Unsupported('reserved bitmask')
    levels = ones(length)
    if immediate and (imms & levels) == levels:
        raise Unsupported('reserved bitmask')
    S = imms & levels
    R = immr & levels
    diff = (S - R) & 0x3F
    esize = 1 << length
    d = diff & ones(length)
    welem = ones(S + 1)
    telem = ones(d + 1)
    wmask = replicate(ror(welem, R, esize), esize, size)
    tmask = replicate(telem, esize, size)
    return wmask, tmask


def hx(v):
    return f'0x{v:x}ull'


# ---------------------------------------------------------------- register helpers

def X(r):
    return ZERO64 if r == 31 else REGS[r]


def XS(r):
    return REGS[r]   # REGS[31] is SP


WREGS = [Cast('uint32_t', REGS[r]) for r in range(31)] + [ZERO32]


def W(r):
    return WREGS[r]


def WS(r):
    return Cast('uint32_t', REGS[r])


def R(sf, r, sp=False):
    if sf:
        return XS(r) if sp else X(r)
    return WS(r) if sp else W(r)


def set_reg(sf, r, expr, sp=False):
    """Statement writing expr to Rd (zero-extending 32-bit results). expr: a sem expression, or C text (simd_c.py)."""
    if isinstance(expr, str):
        expr = RawExpr(expr)
    if r == 31 and not sp:
        return Discard(expr)
    return Assign(REGS[r], Cast('uint64_t' if sf else 'uint32_t', expr, paren=True))


def ty(sf):
    """The result type of a helper of the operation size."""
    return U64 if sf else U32


def uint(size):
    return f'uint{size}_t'


def shift_expr(sf, val, typ, amt):
    if amt == 0 and typ != 3:
        return val
    if typ == 0:
        return Bin('<<', val, dec(amt), paren=True)
    if typ == 1:
        return Bin('>>', val, dec(amt), paren=True)
    if typ == 2:
        s = 64 if sf else 32
        return Cast(uint(s), Bin('>>', Cast(f'int{s}_t', val), dec(amt), paren=True))
    return Call(f'ROR{64 if sf else 32}', [val, dec(amt)], ty(sf))


EXTEND = {0: ('uint8_t',), 1: ('uint16_t',), 2: ('uint32_t',), 4: ('int64_t', 'int8_t'), 5: ('int64_t', 'int16_t'),
          6: ('int64_t', 'int32_t')}


def extend_expr(r, option, shift):
    e = X(r)
    for spell in reversed(EXTEND.get(option, ())):
        e = Cast(spell, e)
    if option in EXTEND:
        e = Cast('uint64_t', e)
    return Bin('<<', e, dec(shift), paren=True) if shift else e


# ---------------------------------------------------------------- instruction classes

class Insn:
    """Result of lifting one instruction."""
    __slots__ = ('kind', 'code', 'target', 'cond', 'asm', 'sem')

    def __init__(self, kind, code='', target=None, cond=None, asm=None):
        self.kind = kind      # 'op', 'asm', 'b', 'bcond', 'bl', 'blr', 'br', 'ret', 'trap'
        # sem: the cradlelift/sem.py tree of code ('op', 'trap'), of cond ('bcond') or of the register target ('br',
        # 'blr'); None for text the tree does not model (simd_c.py, the asm path) and for direct branches.
        self.sem = None
        if isinstance(code, Stmt):
            self.sem, code = code, code.s
        if isinstance(cond, Expr):
            self.sem, cond = cond, cond.s
        if isinstance(target, Expr):
            self.sem, target = target, target.s
        self.code = code      # C statements (for 'op'), or condition expr for 'bcond'
        self.target = target  # branch target (int) or register expr
        self.cond = cond
        self.asm = asm        # AsmInsn for 'asm'


class AsmInsn:
    """An FP/SIMD instruction to pass through as inline asm."""
    __slots__ = ('word', 'vregs', 'gprs', 'flags', 'consts')

    def __init__(self, word, vregs, gprs, flags=False, consts=None):
        self.word = word
        self.vregs = vregs    # set of V register numbers touched
        self.gprs = gprs      # list of (bit position, guest reg or 'sp')
        self.flags = flags
        self.consts = consts or []  # list of (bit position, constant) loaded into scratch


def mark_text(opt, addr, n, rn=None):
    """Lifter.mark as text, for the FP/SIMD stores (simd_c.py) and gen.py's guard stores."""
    if not opt.dirty_marks or rn == 31 and opt.dirty_marks_skip != 'none':
        return ''
    return f' RT_MARK({addr}, {n});'


def mark_node(opt, addr, n, rn=None):
    """mark_text as a sem.Mark (None without one): addr an expression, n a byte count."""
    if not opt.dirty_marks or rn == 31 and opt.dirty_marks_skip != 'none':
        return None
    return Mark(addr, dec(n))


def guard_store(mark, *body):
    seq = Seq([*body, mark])
    return Prestore(mark, seq) if mark else seq


ORDER = {k: Sym(k) for k in ('__ATOMIC_RELAXED', '__ATOMIC_RELEASE', '__ATOMIC_ACQUIRE', '__ATOMIC_ACQ_REL',
                             '__ATOMIC_SEQ_CST')}
SEQ = ORDER['__ATOMIC_SEQ_CST']


def is_fp_simd_dp(w):
    return bits(w, 25, 3) == 0b111


def is_ldst(w):
    return bits(w, 25, 1) == 0 and bits(w, 27, 1) == 1


class Lifter:
    def __init__(self, base, simd='asm', options=None):
        self.base = base  # absolute load address of the module (guest == host)
        if simd not in ('asm', 'c'):
            raise ValueError(f'simd={simd!r}')
        self.opt = options or Options()
        self.sc = None
        if simd == 'c':
            # simd_c imports lifter at module level, so this import cannot move to the top.
            from .simd_c import SimdC
            self.sc = SimdC(self.opt)

    def host(self, addr):
        """The host pointer (as an integer) of the guest address expression addr: options.mem_base adds the memory
        base (rt/cpu.h RT_HOST); without one the text is the originals' cast."""
        return Host(addr, self.opt.mem_base)

    def mark(self, addr, n, rn=None):
        """options.dirty_marks: a statement marking the guest pages of an n-byte store at addr written (rt/cpu.h
        RT_MARK), placed after the store; None without marks, and for a constant-offset store through SP unless dirty_marks_skip is
        'none' (the guest stack: Grapnel's stack_stores, a quarter of the store sites). gen.py groups and drops marks
        further."""
        return mark_node(self.opt, addr, n, rn)

    def lift(self, w, pc):
        """pc is absolute. Returns an Insn."""
        op0 = bits(w, 25, 4)
        if (op0 & 0b1110) == 0b1000:
            return self.dp_imm(w, pc)
        if (op0 & 0b1110) == 0b1010:
            return self.branch_sys(w, pc)
        if (op0 & 0b0101) == 0b0100:
            return self.ldst(w, pc)
        if (op0 & 0b0111) == 0b0101:
            return self.dp_reg(w, pc)
        if (op0 & 0b0111) == 0b0111:
            return self.fp_simd(w, pc)
        # padding, trap words (e7ffdefe), header data: trap if ever executed
        return Insn('trap', Do(Call('rt_udf', [CPU, hxl(pc)], None)))

    # ------------------------------------------------------------ data processing (imm)

    def dp_imm(self, w, pc):
        op = bits(w, 23, 3)
        sf = bits(w, 31, 1)
        rd, rn = bits(w, 0, 5), bits(w, 5, 5)
        if op in (0, 1):  # PC-relative
            imm = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
            if bits(w, 31, 1):
                val = (pc & ~0xFFF) + (imm << 12)
            else:
                val = pc + imm
            return Insn('op', set_reg(1, rd, hxl(val & ones(64))))
        if op == 2:  # add/sub imm
            opc, S, sh = bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 1)
            imm = bits(w, 10, 12) << (12 if sh else 0)
            a = R(sf, rn, sp=True)
            if S:
                fn = ('subs' if opc else 'adds') + ('64' if sf else '32')
                return Insn('op', set_reg(sf, rd, Call(fn, [CPU, a, hxl(imm)], ty(sf))))
            return Insn('op', set_reg(sf, rd, Bin('-' if opc else '+', a, hxl(imm)), sp=True))
        if op == 4:  # logical imm
            opc, N = bits(w, 29, 2), bits(w, 22, 1)
            if not sf and N:
                raise Unsupported('logical imm N=1 32-bit')
            size = 64 if sf else 32
            imm, _ = decode_bit_masks(N, bits(w, 10, 6), bits(w, 16, 6), size, True)
            a = R(sf, rn)
            if opc < 3:
                return Insn('op', set_reg(sf, rd, Bin('&|^'[opc], a, hxl(imm)), sp=True))
            return Insn('op', set_reg(sf, rd, Call(f'logic{size}', [CPU, Bin('&', a, hxl(imm))], ty(sf))))
        if op == 5:  # move wide
            opc, hw = bits(w, 29, 2), bits(w, 21, 2)
            if not sf and hw > 1:
                raise Unsupported('movw hw')
            imm = bits(w, 5, 16) << (hw * 16)
            if opc == 0:
                return Insn('op', set_reg(sf, rd, hxl(~imm & ones(64 if sf else 32))))
            if opc == 2:
                return Insn('op', set_reg(sf, rd, hxl(imm)))
            if opc == 3:
                mask = ~(0xFFFF << (hw * 16)) & ones(64)
                return Insn('op', set_reg(sf, rd, Bin('|', Bin('&', X(rd), hxl(mask), paren=True), hxl(imm))))
            raise Unsupported('movw opc')
        if op == 6:  # bitfield
            opc, N = bits(w, 29, 2), bits(w, 22, 1)
            immr, imms = bits(w, 16, 6), bits(w, 10, 6)
            size = 64 if sf else 32
            if N != sf:
                raise Unsupported('bitfield N')
            if not sf and (immr >= 32 or imms >= 32):
                raise Unsupported('bitfield imm')
            wmask, tmask = decode_bit_masks(N, imms, immr, size, False)
            src = R(sf, rn)
            rot = Call(f'ROR{size}', [src, dec(immr)], ty(sf)) if immr else src
            if opc == 2:  # UBFM
                return Insn('op', set_reg(sf, rd, Bin('&', rot, hxl(wmask & tmask))))
            if opc == 0:  # SBFM
                bit = Bin('&', Bin('>>', src, dec(imms), paren=True), dec(1), paren=True)
                top = Cast(uint(size), Un('-', Cast(f'int{size}_t', bit)), paren=True)
                return Insn('op', set_reg(sf, rd, Bin('|', Bin('&', top, hxl(~tmask & ones(size)), paren=True),
                                                      Bin('&', rot, hxl(wmask & tmask), paren=True))))
            if opc == 1:  # BFM
                dst = R(sf, rd)
                bot = Bin('|', Bin('&', dst, hxl(~wmask & ones(size)), paren=True),
                          Bin('&', rot, hxl(wmask), paren=True), paren=True)
                return Insn('op', set_reg(sf, rd, Bin('|', Bin('&', dst, hxl(~tmask & ones(size)), paren=True),
                                                      Bin('&', bot, hxl(tmask), paren=True))))
            raise Unsupported('bitfield opc')
        if op == 7:  # EXTR
            rm, lsb = bits(w, 16, 5), bits(w, 10, 6)
            size = 64 if sf else 32
            if bits(w, 22, 1) != sf or bits(w, 21, 1) or (not sf and lsb >= 32):
                raise Unsupported('extr')
            if lsb == 0:
                return Insn('op', set_reg(sf, rd, R(sf, rm)))
            return Insn('op', set_reg(sf, rd, Bin('|', Bin('>>', R(sf, rm), dec(lsb), paren=True),
                                                  Bin('<<', Cast(uint(size), R(sf, rn)), dec(size - lsb), paren=True))))
        raise Unsupported(f'dp_imm {w:08x}')

    # ------------------------------------------------------------ branches / system

    def branch_sys(self, w, pc):
        if bits(w, 26, 5) == 0b00101:  # B / BL
            t = (pc + sext(bits(w, 0, 26), 26) * 4) & ones(64)
            return Insn('bl' if bits(w, 31, 1) else 'b', target=t)
        if bits(w, 25, 7) == 0b0101010 and not bits(w, 4, 1):  # B.cond
            t = pc + sext(bits(w, 5, 19), 19) * 4
            cond = bits(w, 0, 4)
            if cond >= 14:
                return Insn('b', target=t)
            return Insn('bcond', target=t, cond=Cond(cond))
        if bits(w, 25, 6) == 0b011010:  # CBZ/CBNZ
            sf, nz, rt = bits(w, 31, 1), bits(w, 24, 1), bits(w, 0, 5)
            t = pc + sext(bits(w, 5, 19), 19) * 4
            return Insn('bcond', target=t, cond=Bin('!=' if nz else '==', R(sf, rt), dec(0)))
        if bits(w, 25, 6) == 0b011011:  # TBZ/TBNZ
            b = (bits(w, 31, 1) << 5) | bits(w, 19, 5)
            nz, rt = bits(w, 24, 1), bits(w, 0, 5)
            t = pc + sext(bits(w, 5, 14), 14) * 4
            bit = Bin('&', Bin('>>', X(rt), dec(b), paren=True), dec(1), paren=True)
            return Insn('bcond', target=t, cond=Bin('!=' if nz else '==', bit, dec(0)))
        if bits(w, 25, 7) == 0b1101011:  # branch register
            opc, rn = bits(w, 21, 4), bits(w, 5, 5)
            op3 = bits(w, 10, 6)
            if self.opt.pac_branches == 'ret':
                # Orbitals' narrower coverage (options.pac_branches): RETAA/RETAB only.
                if opc == 2 and op3 in (2, 3) and rn == 31 and bits(w, 0, 5) == 31 and bits(w, 16, 5) == 31:
                    return Insn('ret')  # RETAA/RETAB: pointer authentication is the identity on the host
                if bits(w, 16, 5) != 31 or op3 or bits(w, 0, 5):
                    raise Unsupported('branch reg variant')
            elif bits(w, 16, 5) == 31 and op3 in (2, 3) and opc in (0, 1, 2, 8, 9):
                # Pointer authentication (ARMv8.3, Switch 2): BRA{A,B}[Z], BLRA{A,B}[Z], RETA{A,B}. The host never
                # signs pointers (PACIxSP and friends are hints, so NOPs), so these branch like BR/BLR/RET.
                opc &= 7
            elif bits(w, 16, 5) != 31 or op3 or bits(w, 0, 5):
                raise Unsupported('branch reg variant')
            if opc == 0:
                return Insn('br', target=X(rn))
            if opc == 1:
                return Insn('blr', target=X(rn))
            if opc == 2:
                if rn != 30 and not op3:   # RETAA/RETAB name X30 implicitly (Rn = 11111)
                    # RET Xn, n != 30: a jump to Xn. gen.py lifts `ret` as a C return to the caller, which is right
                    # only for X30; tests/diff/intops.py found the other registers returning there too. No game word
                    # in DKB 458752 or Orbitals 0.2.0 has this form.
                    return Insn('br', target=X(rn))
                return Insn('ret')
            raise Unsupported('branch reg opc')
        if bits(w, 24, 8) == 0b11010100:  # exception generation
            opc, ll, imm = bits(w, 21, 3), bits(w, 0, 5), bits(w, 5, 16)
            if opc == 0 and ll == 1:
                return Insn('op', Do(Call('rt_svc', [CPU, dec(imm), hxl(pc)], None)))
            if opc == 1 and ll == 0:
                return Insn('trap', Do(Call('rt_brk', [CPU, dec(imm), hxl(pc)], None)))
            raise Unsupported('exception')
        if bits(w, 22, 10) == 0b1101010100:
            return self.system(w, pc)
        raise Unsupported(f'branch_sys {w:08x}')

    def system(self, w, pc):
        L = bits(w, 21, 1)
        op0, op1, crn, crm, op2, rt = (bits(w, 19, 2), bits(w, 16, 3), bits(w, 12, 4),
                                       bits(w, 8, 4), bits(w, 5, 3), bits(w, 0, 5))
        if op0 == 0 and not L:
            if crn == 2 and op1 == 3 and rt == 31:  # hints
                return Insn('op', Comment('hint'))
            if crn == 3 and op1 == 3 and rt == 31:  # barriers
                if op2 == 2:
                    return Insn('op', Assign(Field('excl_addr'), Un('~', ZERO64)))
                if self.opt.barriers == 'typed':
                    # options.barriers: DMB/DSB by what they order (CRm's low bits: 1 loads, 2 stores, 3 or 0 all), ISB
                    # (no memory ordering) a compiler barrier
                    if op2 == 6:
                        return Insn('op', Do(Call('__atomic_signal_fence', [SEQ], None)))
                    if op2 in (4, 5) and crm & 3 == 1:
                        return Insn('op', Do(Call('__atomic_thread_fence', [ORDER['__ATOMIC_ACQUIRE']], None)))
                    if op2 in (4, 5) and crm & 3 == 2:
                        return Insn('op', Do(Call('__atomic_thread_fence', [ORDER['__ATOMIC_RELEASE']], None)))
                return Insn('op', Do(Call('__atomic_thread_fence', [SEQ], None)))
            raise Unsupported(f'pstate/system {w:08x}')
        if op0 == 1:  # SYS
            if not L and op1 == 3 and crn == 7 and crm == 4 and op2 == 1:  # DC ZVA
                a = Bin('&', X(rt), Un('~', Lit(63, '63ull', U64)))
                return Insn('op', guard_store(self.mark(a, 64), Do(Call('memset', [Ptr('void', self.host(a)), dec(0), dec(64)], None))))
            return Insn('op', Comment('cache maintenance'))
        key = (op0, op1, crn, crm, op2)
        if L:  # MRS
            src = {
                (3, 3, 13, 0, 3): Field('tpidrro'),
                (3, 3, 13, 0, 2): Field('tpidr'),
                # CNTFRQ_EL0: 19.2 MHz on Switch, 31.25 MHz on Switch 2 (options.cntfrq)
                (3, 3, 14, 0, 0): RawExpr(self.opt.cntfrq),
                (3, 3, 14, 0, 1): Call('rt_ticks', [], U64),
                (3, 3, 14, 0, 2): Call('rt_ticks', [], U64),
                (3, 3, 4, 2, 0): Field('nzcv'),
                (3, 3, 4, 4, 0): Field('fpcr') if self.sc else Call('rt_get_fpcr', [], U64),
                (3, 3, 4, 4, 1): Field('fpsr') if self.sc else Call('rt_get_fpsr', [], U64),
                (3, 3, 0, 0, 7): Lit(4, '4ull', U64),   # DCZID_EL0
                (3, 3, 0, 0, 1): Lit(0x8444c004, '0x8444c004ull', U64),   # CTR_EL0
            }.get(key)
            if src is None:
                raise Unsupported(f'mrs {key}')
            return Insn('op', set_reg(1, rt, src))
        v = X(rt)
        dst = {
            (3, 3, 13, 0, 2): lambda: Assign(Field('tpidr'), v),
            (3, 3, 4, 2, 0): lambda: Assign(Field('nzcv'), Bin('&', v, hxl(0xf0000000))),
            (3, 3, 4, 4, 0): (lambda: Seq([Assign(Field('fpcr'), Bin('&', v, hxl(0x7c00000))),
                                           Do(Call('rt_fpcr_sync', [CPU], None))])) if self.sc else
                             (lambda: Do(Call('rt_set_fpcr', [v], None))),
            (3, 3, 4, 4, 1): (lambda: Assign(Field('fpsr'), Bin('&', v, hxl(0xf800009f)))) if self.sc else
                             (lambda: Do(Call('rt_set_fpsr', [v], None))),
        }.get(key)
        if dst is None:
            raise Unsupported(f'msr {key}')
        return Insn('op', dst())

    # ------------------------------------------------------------ loads / stores

    def ldst(self, w, pc):
        V = bits(w, 26, 1)
        if V:
            if self.sc:
                return Insn('op', self.sc.ldst(w, pc))
            return self.ldst_simd(w, pc)
        if bits(w, 24, 6) == 0b001000:
            return self.ldst_excl(w, pc)
        if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0:  # literal
            opc, rt = bits(w, 30, 2), bits(w, 0, 5)
            addr = pc + sext(bits(w, 5, 19), 19) * 4
            if opc == 0:
                return Insn('op', set_reg(0, rt, Load(32, hxl(addr))))
            if opc == 1:
                return Insn('op', set_reg(1, rt, Load(64, hxl(addr))))
            if opc == 2:
                return Insn('op', set_reg(1, rt, Cast('int64_t', Cast('int32_t', Load(32, hxl(addr))))))
            return Insn('op', Comment('prfm'))
        if bits(w, 27, 3) == 0b101:
            return self.ldst_pair(w)
        if bits(w, 27, 3) == 0b111:
            return self.ldst_reg(w)
        if (w & 0xFFE00000) == 0xD9200000 and bits(w, 10, 2):
            return self.stg(w)
        raise Unsupported(f'ldst {w:08x}')

    def stg(self, w):
        """STG (post-index, signed offset, pre-index). Horizon runs without MTE, so storing an allocation tag
        changes no memory; only the base writeback remains (1.4.3 sdk+0x640050)."""
        mode, rn = bits(w, 10, 2), bits(w, 5, 5)
        if mode == 2:
            return Insn('op', Comment('stg'))
        off = sext(bits(w, 12, 9), 9) << 4
        return Insn('op', Seq([Assign(Reg(rn), Bin('+', XS(rn), hxl(off & 0xFFFFFFFFFFFFFFFF))), Comment('stg')]))

    def ldst_excl(self, w, pc):
        size, o2, L, o1, rs, o0, rn, rt = (bits(w, 30, 2), bits(w, 23, 1), bits(w, 22, 1), bits(w, 21, 1),
                                           bits(w, 16, 5), bits(w, 15, 1), bits(w, 5, 5), bits(w, 0, 5))
        nbits = 8 << size
        addr = XS(rn)
        if o1:
            if o2:
                return self.cas(size, rs, rt, addr, rn)
            if bits(w, 31, 1):
                return self.excl_pair(bits(w, 30, 1), L, rs, bits(w, 10, 5), rt, addr, rn)
            return self.casp(bits(w, 30, 1), rs, rt, addr, rn)
        if o2 == 0:
            if L:
                return Insn('op', set_reg(1, rt, Call(f'ldx{nbits}', [CPU, addr], U64)))
            return Insn('op', self.store_excl(Call(f'stx{nbits}', [CPU, addr, X(rt)], U32), addr, nbits // 8, rs, rn))
        if L:
            return Insn('op', set_reg(1, rt, Call(f'lda{nbits}', [addr], U64)))
        if self.opt.stlr == 'release':
            return Insn('op', guard_store(self.mark(addr, nbits // 8, rn), Do(Call(f'stl{nbits}', [addr, X(rt)], None))))
        # STLR: a sequentially consistent store, not a release one. ARM's STLR then LDAR stay in order (RCsc), which
        # C++ seq_cst atomics compiled for AArch64 rely on; x86 lets a release store (a plain mov) pass a later load,
        # so the pair did not order there. A seq_cst store is XCHG and orders it. Suspected of the rare corruption of
        # Unreal's render graph structures (a freed pointer read at 0x104 after the logos, 1 run in 3, with the GPU
        # write-backs, preemption, page freezing and the VRAM mirror each ruled out, Orbitals 17/11/2026).
        t = f'uint{nbits}_t'
        return Insn('op', guard_store(self.mark(addr, nbits // 8, rn),
                                           Do(Call('__atomic_store_n', [Ptr(t, self.host(addr)), Cast(t, X(rt)), SEQ], None))))

    def store_excl(self, st, addr, n, rs, rn):
        """{ uint32_t st = <store exclusive>; [mark when it succeeded] Ws = st; }"""
        v = Var('st', U32)
        mk = self.mark(addr, n, rn)
        if not mk:
            return Block([Decl('uint32_t', [(v, st)]), set_reg(0, rs, v)])
        complete = Assign(Var('rt_store_bytes', U32), dec(0))
        body = Seq([Decl('uint32_t', [(v, st)]), If(Un('!', v), mk, complete), set_reg(0, rs, v)])
        return Prestore(mk, body)

    def excl_pair(self, sz, L, rs, rt2, rt, addr, rn=None):
        """LDXP/LDAXP/STXP/STLXP. Two W registers form one 64-bit exclusive, two X registers one 128-bit."""
        if L:
            if sz:
                p = Var('p', U128)
                return Insn('op', Block([Decl('__uint128_t', [(p, Call('ldxp128', [CPU, addr], U128))]),
                                         set_reg(1, rt, Cast('uint64_t', p)),
                                         set_reg(1, rt2, Cast('uint64_t', Bin('>>', p, dec(64)), paren=True))]))
            p = Var('p', U64)
            return Insn('op', Block([Decl('uint64_t', [(p, Call('ldx64', [CPU, addr], U64))]),
                                     set_reg(0, rt, p), set_reg(0, rt2, Bin('>>', p, dec(32)))]))
        if sz:
            st = Call('stxp128', [CPU, addr, X(rt), X(rt2)], U32)
        else:
            st = Call('stx64', [CPU, addr, Bin('|', Cast('uint64_t', W(rt)),
                                               Bin('<<', Cast('uint64_t', W(rt2)), dec(32), paren=True))], U32)
        return Insn('op', self.store_excl(st, addr, 16 if sz else 8, rs, rn))

    def cas(self, size, rs, rt, addr, rn=None):
        """CAS{A}{L}{B,H}: Rs is the compare value and receives the old memory value."""
        t = f'uint{8 << size}_t'
        ma, e = Var('ma', U64), Var('e', (False, 8 << size))
        mk = self.mark(ma, 1 << size, rn)
        # (Rs may be the base: the mark uses the address before)
        return Insn('op', Block([Decl('uint64_t', [(ma, addr)]) if mk else None, Decl(t, [(e, Cast(t, X(rs)))]),
                                 self.cas_store(mk, self.cmpxchg(t, ma if mk else addr, e, Cast(t, X(rt)))),
                                 set_reg(size == 3, rs, e)]))

    def cas_store(self, mark, cmp):
        if not mark:
            return cmp
        completed = Assign(Var('rt_store_bytes', U32), Bin('*', cmp.e, mark.n))
        dirty = Bin('||', Un('!', Var('rt_store_mirror', INT)), Var('rt_store_bytes', U32))
        return Prestore(mark, Seq([completed, If(dirty, mark)]))

    def cmpxchg(self, t, addr, e, v):
        """__atomic_compare_exchange_n((T *)host, &e, v, 0, seq_cst, seq_cst): e receives the old value."""
        return Do(Call('__atomic_compare_exchange_n', [Ptr(t, self.host(addr)), AddrOf(e), v, dec(0), SEQ, SEQ], INT))

    def casp(self, sz, rs, rt, addr, rn=None):
        """CASP{A}{L}: register pairs (Rs, Rs+1) compared and (Rt, Rt+1) stored as one 64- or 128-bit access."""
        if rs & 1 or rt & 1:
            raise Unsupported('casp odd register')
        ma = Var('ma', U64)
        if sz:
            t = '__uint128_t'
            ev = Var('e', U128)
            e = Bin('|', Bin('<<', Cast(t, X(rs + 1)), dec(64), paren=True), X(rs))
            v = Bin('|', Bin('<<', Cast(t, X(rt + 1)), dec(64), paren=True), X(rt))
            lo = set_reg(1, rs, Cast('uint64_t', ev))
            hi = set_reg(1, rs + 1, Cast('uint64_t', Bin('>>', ev, dec(64)), paren=True))
        else:
            t = 'uint64_t'
            ev = Var('e', U64)
            e = Bin('|', Cast(t, W(rs)), Bin('<<', Cast(t, W(rs + 1)), dec(32), paren=True))
            v = Bin('|', Cast(t, W(rt)), Bin('<<', Cast(t, W(rt + 1)), dec(32), paren=True))
            lo, hi = set_reg(0, rs, ev), set_reg(0, rs + 1, Bin('>>', ev, dec(32)))
        mk = self.mark(ma, 16 if sz else 8, rn)
        return Insn('op', Block([Decl('uint64_t', [(ma, addr)]) if mk else None, Decl(t, [(ev, e)]),
                                 self.cas_store(mk, self.cmpxchg(t, ma if mk else addr, ev, v)), lo, hi]))

    def atomic(self, w):
        """LSE LD<op>{A}{L}{B,H} and SWP{A}{L}{B,H}: Rt receives the old memory value, Rs is the operand."""
        size, A, R, rs, o3, opc, rn, rt = (bits(w, 30, 2), bits(w, 23, 1), bits(w, 22, 1), bits(w, 16, 5),
                                           bits(w, 15, 1), bits(w, 12, 3), bits(w, 5, 5), bits(w, 0, 5))
        nbits = 8 << size
        t = f'uint{nbits}_t'
        tt = (False, nbits)
        ma = Var('ma', U64)
        mk = None if o3 and opc == 4 else self.mark(ma, nbits // 8, rn)   # (LDAPR stores nothing)
        base = ma if mk else XS(rn)   # (Rt may be the base: the mark uses the address before)
        p, v = Ptr(t, self.host(base)), Cast(t, X(rs))
        order = ORDER[('__ATOMIC_RELAXED', '__ATOMIC_RELEASE', '__ATOMIC_ACQUIRE', '__ATOMIC_ACQ_REL')[A << 1 | R]]
        if o3:
            if opc == 4 and A and not R and rs == 31:  # LDAPR{B,H} (RCpc, ARMv8.3): acquire load
                return Insn('op', set_reg(size == 3, rt, Call('__atomic_load_n', [p, ORDER['__ATOMIC_ACQUIRE']], tt)))
            if opc:
                raise Unsupported('ldapr')
            expr = Call('__atomic_exchange_n', [p, v, order], tt)
        elif opc < 4:
            fn, operand = (('add', v), ('and', Cast(t, Un('~', X(rs)))), ('xor', v), ('or', v))[opc]
            expr = Call(f'__atomic_fetch_{fn}', [p, operand, order], tt)
        else:
            fn = ('smax', 'smin', 'umax', 'umin')[opc - 4]
            expr = Call(f'atomic_{fn}{nbits}', [base, v], tt)
        if mk:
            return Insn('op', Block([Decl('uint64_t', [(ma, XS(rn))]), guard_store(mk, set_reg(size == 3, rt, expr))]))
        return Insn('op', set_reg(size == 3, rt, expr))

    def ldst_pair(self, w):
        opc, mode, L = bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1)
        imm7, rt2, rn, rt = sext(bits(w, 15, 7), 7), bits(w, 10, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc == 3:
            raise Unsupported('pair opc 3')
        stgp = opc == 1 and not L   # STGP: a pair of X registers, offset in 16-byte granules; no MTE, as in stg()
        if stgp and mode == 0:
            raise Unsupported('pair opc 1 without a mode')
        scale = 4 if stgp else 3 if opc == 2 else 2
        off = imm7 << scale
        base = XS(rn)
        post = mode == 1
        wb = mode in (1, 3)
        ea, a, b = EA, Var('a', U64), Var('b', U64)
        lines = [Decl('uint64_t', [(ea, base if post else offset(base, off))])]
        if L:
            n = 8 if opc == 2 else 4
            if opc == 1:  # LDPSW
                la, lb = (Cast('int64_t', Cast('int32_t', Load(32, x))) for x in (ea, Bin('+', ea, dec(4))))
            else:
                la, lb = Load(8 * n, ea), Load(8 * n, Bin('+', ea, dec(n)))
            lines.append(Decl('uint64_t', [(a, la), (b, lb)]))
        else:
            if opc == 2 or stgp:
                lines += [guard_store(self.mark(ea, 16, rn), Store(64, ea, X(rt)), Store(64, Bin('+', ea, dec(8)), X(rt2)))]
            else:
                lines += [guard_store(self.mark(ea, 8, rn), Store(32, ea, W(rt)), Store(32, Bin('+', ea, dec(4)), W(rt2)))]
        if wb:
            lines.append(Assign(Reg(rn), offset(ea, off) if post else ea))
        if L:
            lines.append(set_reg(1, rt, a))
            lines.append(set_reg(1, rt2, b))
        return Insn('op', Block(lines))

    def ldst_reg(self, w):
        size, opc, rn, rt = bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5), bits(w, 0, 5)
        base = XS(rn)
        wb = None
        indexed = False
        if bits(w, 24, 2) == 1:
            ea = Bin('+', base, hxl(bits(w, 10, 12) << size))
        else:
            kind = bits(w, 10, 2)
            if bits(w, 21, 1):
                if kind == 0:
                    return self.atomic(w)
                if kind != 2:
                    raise Unsupported('ldst reg pac')
                rm, option, S = bits(w, 16, 5), bits(w, 13, 3), bits(w, 12, 1)
                if option not in (2, 3, 6, 7):
                    raise Unsupported('ldst reg option')
                indexed = True
                ea = Bin('+', base, extend_expr(rm, option, size if S else 0))
            else:
                imm9 = sext(bits(w, 12, 9), 9)
                if kind in (0, 2):  # unscaled, unprivileged
                    ea = offset(base, imm9)
                elif kind == 1:  # post
                    ea = base
                    wb = offset(base, imm9)
                else:  # pre
                    ea = offset(base, imm9)
                    wb = EA
        nbits = 8 << size
        v = Var('v', U64)
        if opc == 0:
            mark = self.mark(EA, nbits // 8, None if indexed else rn)
            parts = [guard_store(mark, Store(nbits, EA, X(rt) if size == 3 else W(rt)))]
            load = None
        elif opc == 1:
            parts = [Decl('uint64_t', [(v, Load(nbits, EA))])]
            load = set_reg(1, rt, v)
        elif size == 3:
            return Insn('op', Comment('prfm'))
        elif size == 2 and opc == 3:
            raise Unsupported('ldst size2 opc3')
        else:
            parts = [Decl('uint64_t', [(v, Cast('uint64_t', Cast('int64_t', Cast(f'int{nbits}_t', Load(nbits, EA)))))])]
            load = set_reg(1 if opc == 2 else 0, rt, v)
        parts.insert(0, Decl('uint64_t', [(EA, ea)]))
        if wb:
            # writeback before the register load, so a load into rn wins
            parts.append(Assign(Reg(rn), wb))
        if load:
            parts.append(load)
        return Insn('op', Block(parts))

    def ldst_simd(self, w, pc):
        """FP/SIMD loads and stores are passed through as asm; GPR address regs are remapped."""
        rt = bits(w, 0, 5)
        if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0:  # literal -> LDR (imm, offset 0) via scratch
            opc = bits(w, 30, 2)
            size, o = {0: (2, 1), 1: (3, 1), 2: (0, 3)}[opc]
            addr = pc + sext(bits(w, 5, 19), 19) * 4
            new = (size << 30) | 0x3D000000 | (o << 22) | (31 << 5) | rt
            return Insn('asm', asm=AsmInsn(new, {rt}, [], consts=[(5, addr)]))
        if bits(w, 31, 1) == 0 and bits(w, 24, 6) in (0b001100, 0b001101):  # structures
            post = bits(w, 23, 1)
            rn, rm = bits(w, 5, 5), bits(w, 16, 5)
            if bits(w, 24, 1) == 0:
                n = {0: 4, 2: 4, 4: 3, 6: 3, 7: 1, 8: 2, 10: 2}.get(bits(w, 12, 4))
                if n is None:
                    raise Unsupported('ldst multiple opcode')
            else:
                n = ((bits(w, 13, 1) << 1) | bits(w, 21, 1)) + 1
            vregs = {(rt + i) % 32 for i in range(n)}
            gprs = [(5, 'sp' if rn == 31 else rn)]
            if post and rm != 31:
                gprs.append((16, rm))
            return Insn('asm', asm=AsmInsn(w, vregs, gprs))
        rn = bits(w, 5, 5)
        gprs = [(5, 'sp' if rn == 31 else rn)]
        vregs = {rt}
        if bits(w, 27, 3) == 0b101:  # pair
            vregs.add(bits(w, 10, 5))
        elif bits(w, 27, 3) == 0b111 and bits(w, 24, 2) == 0 and bits(w, 21, 1) and bits(w, 10, 2) == 2:
            rm = bits(w, 16, 5)
            if rm != 31:
                gprs.append((16, rm))
        return Insn('asm', asm=AsmInsn(w, vregs, gprs))

    # ------------------------------------------------------------ data processing (reg)

    def dp_reg(self, w, pc):
        sf = bits(w, 31, 1)
        rd, rn, rm = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
        size = 64 if sf else 32
        op1 = bits(w, 28, 1)
        if not op1:
            if bits(w, 24, 4) == 0b1010:  # logical shifted
                opc, sh, N, amt = bits(w, 29, 2), bits(w, 22, 2), bits(w, 21, 1), bits(w, 10, 6)
                if not sf and amt >= 32:
                    raise Unsupported('logical shift amount')
                b = shift_expr(sf, R(sf, rm), sh, amt)
                if N:
                    b = Cast(uint(size), Un('~', b))
                expr = Bin('&|^&'[opc], R(sf, rn), b)
                if opc == 3:
                    return Insn('op', set_reg(sf, rd, Call(f'logic{size}', [CPU, Cast(uint(size), expr, paren=True)],
                                                           ty(sf))))
                return Insn('op', set_reg(sf, rd, expr))
            if bits(w, 24, 4) == 0b1011:  # add/sub shifted or extended
                op, S = bits(w, 30, 1), bits(w, 29, 1)
                if bits(w, 21, 1) == 0:
                    sh, amt = bits(w, 22, 2), bits(w, 10, 6)
                    if sh == 3:
                        raise Unsupported('add shift ror')
                    if not sf and amt >= 32:
                        raise Unsupported('add shift amount')
                    a = R(sf, rn)
                    b = shift_expr(sf, R(sf, rm), sh, amt)
                    sp_ok = False
                else:
                    if bits(w, 22, 2):
                        raise Unsupported('add ext opt')
                    option, amt = bits(w, 13, 3), bits(w, 10, 3)
                    a = R(sf, rn, sp=True)
                    b = extend_expr(rm, option, amt)
                    if not sf:
                        b = Cast('uint32_t', b, paren=True)
                    sp_ok = not S
                if S:
                    fn = ('subs' if op else 'adds') + str(size)
                    return Insn('op', set_reg(sf, rd, Call(fn, [CPU, a, Cast(uint(size), b, paren=True)], ty(sf))))
                return Insn('op', set_reg(sf, rd, Bin('-' if op else '+', a, b), sp=sp_ok))
            raise Unsupported(f'dp_reg {w:08x}')
        op2 = bits(w, 21, 4)
        if bits(w, 24, 4) == 0b1011:  # 3-source
            op54, op31, o0, ra = bits(w, 29, 2), bits(w, 21, 3), bits(w, 15, 1), bits(w, 10, 5)
            if op54:
                raise Unsupported('dp3 op54')
            sgn = '-' if o0 else '+'
            if op31 == 0:
                return Insn('op', set_reg(sf, rd, Bin(sgn, R(sf, ra), Bin('*', R(sf, rn), R(sf, rm)))))
            if op31 == 1:
                n, m = (Cast('int64_t', Cast('int32_t', W(r))) for r in (rn, rm))
                return Insn('op', set_reg(1, rd, Bin(sgn, X(ra), Cast('uint64_t', Bin('*', n, m, paren=True)))))
            if op31 == 5:
                return Insn('op', set_reg(1, rd, Bin(sgn, X(ra), Bin('*', Cast('uint64_t', W(rn)),
                                                                     Cast('uint64_t', W(rm))))))
            if op31 == 2:
                n, m = (Cast('__int128', Cast('int64_t', X(r))) for r in (rn, rm))
                return Insn('op', set_reg(1, rd, Cast('uint64_t', Bin('>>', Bin('*', n, m, paren=True), dec(64),
                                                                      paren=True))))
            if op31 == 6:
                return Insn('op', set_reg(1, rd, Cast('uint64_t', Bin(
                    '>>', Bin('*', Cast('unsigned __int128', X(rn)), X(rm), paren=True), dec(64), paren=True))))
            raise Unsupported('dp3')
        if op2 == 0:  # add/sub with carry
            if bits(w, 10, 6):
                # RMIF, SETF8, SETF16 (ARMv8.4 FlagM) and unallocated: tests/diff/intops.py found them lifted as
                # ADC/ADCS. Neither console's CPU has FlagM; no game word in DKB 458752 or Orbitals 0.2.0 has them.
                raise Unsupported('flag manipulation')
            op, S = bits(w, 30, 1), bits(w, 29, 1)
            fn = ('sbc' if op else 'adc') + ('s' if S else '') + str(size)
            return Insn('op', set_reg(sf, rd, Call(fn, [CPU, R(sf, rn), R(sf, rm)], ty(sf))))
        if op2 == 2:  # conditional compare
            op, imm_form, cond, nzcv = bits(w, 30, 1), bits(w, 11, 1), bits(w, 12, 4), bits(w, 0, 4)
            b = hxl(rm) if imm_form else R(sf, rm)
            fn = ('subs' if op else 'adds') + str(size)
            return Insn('op', If(cond_expr(cond), Discard(Call(fn, [CPU, R(sf, rn), b], ty(sf)), paren=False),
                                 Assign(Field('nzcv'), hxl(nzcv << 28))))
        if op2 == 4:  # conditional select
            op, o2, cond = bits(w, 30, 1), bits(w, 10, 2), bits(w, 12, 4)
            b = R(sf, rm)
            alt = {(0, 0): lambda: b, (0, 1): lambda: Bin('+', b, dec(1)), (1, 0): lambda: Un('~', b),
                   (1, 1): lambda: Un('-', b)}.get((op, o2))
            if alt is None:
                raise Unsupported('csel variant')
            return Insn('op', set_reg(sf, rd, Select(Paren(cond_expr(cond)), R(sf, rn),
                                                     Cast(uint(size), alt(), paren=True))))
        if op2 == 6:
            opcode = bits(w, 10, 6)
            if bits(w, 30, 1):  # 1-source
                if bits(w, 16, 5) == 1 and sf and opcode <= 17:
                    # PAC*/AUT* (opcode 0-15) and XPAC{I,D} (16, 17): pointers are never signed on the host, so
                    # signing, authenticating and stripping all leave the register as it is.
                    return Insn('op', Comment('pac'))
                if bits(w, 16, 5):
                    raise Unsupported('dp1 opcode2')
                fn = {
                    0: f'rbit{size}',
                    1: f'rev16_{size}',
                    2: '__builtin_bswap32' if not sf else 'rev32_64',
                    3: '__builtin_bswap64' if sf else None,
                    4: f'clz{size}',
                    5: f'cls{size}',
                }.get(opcode)
                if fn is None:
                    raise Unsupported('dp1')
                return Insn('op', set_reg(sf, rd, Call(fn, [R(sf, rn)], ty(sf))))
            if 16 <= opcode <= 23:  # CRC32: host has the same instruction
                if self.sc:
                    return Insn('op', self.sc.crc(w))
                gprs = [(p, r) for p, r in ((0, rd), (5, rn), (16, rm)) if r != 31]
                return Insn('asm', asm=AsmInsn(w, set(), gprs))
            if opcode == 12 and sf and self.opt.pacga:  # PACGA Xd, Xn, Xm|SP: a 32-bit code in the top half, the low half 0
                # PAC* and AUT* are the identity here, so only the game's own use of the code matters: it compares one
                # with one computed again from the same values (Orbitals' 1.8.0 sdk, 58 sites); any fixed function of
                # both does (cpu.h rt_pacga).
                code = Call('rt_pacga', [R(1, rn), R(1, rm, sp=True)], U32)
                return Insn('op', set_reg(1, rd, Bin('<<', Cast('uint64_t', code), dec(32), paren=True)))
            a, b = R(sf, rn), R(sf, rm)
            if opcode in (2, 3):
                return Insn('op', set_reg(sf, rd, Call(f'{"us"[opcode - 2]}div{size}', [a, b], ty(sf))))
            if not 8 <= opcode <= 11:
                raise Unsupported('dp2')
            amt = Bin('&', b, dec(size - 1), paren=opcode != 11)
            if opcode == 10:
                expr = Cast(uint(size), Bin('>>', Cast(f'int{size}_t', a), amt, paren=True))
            elif opcode == 11:
                expr = Call(f'ROR{size}', [a, amt], ty(sf))
            else:
                expr = Bin('<<' if opcode == 8 else '>>', a, amt)
            return Insn('op', set_reg(sf, rd, expr))
        raise Unsupported(f'dp_reg {w:08x}')

    # ------------------------------------------------------------ FP / SIMD data processing

    def fp_simd(self, w, pc):
        if self.sc:
            return Insn('op', self.sc.dp(w, pc))
        rd, rn, rm, ra = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 10, 5)
        vregs = {rd, rn, rm, ra}
        gprs = []
        flags = False
        if (w & 0x5F20FC00) == 0x1E200000:  # FP <-> integer
            opcode = bits(w, 16, 3)
            if opcode in (0, 1, 4, 5, 6):
                gprs = [(0, rd)]
                vregs = {rn}
            else:
                gprs = [(5, rn)]
                vregs = {rd}
        elif (w & 0x5F200000) == 0x1E000000:  # FP <-> fixed point
            opcode = bits(w, 16, 3)
            if opcode in (0, 1):
                gprs = [(0, rd)]
                vregs = {rn}
            else:
                gprs = [(5, rn)]
                vregs = {rd}
        elif (w & 0x9FE08400) == 0x0E000400 and bits(w, 29, 1) == 0:  # AdvSIMD copy
            imm4 = bits(w, 11, 4)
            if imm4 in (1, 3):
                gprs = [(5, rn)]
                vregs = {rd}
            elif imm4 in (5, 7):
                gprs = [(0, rd)]
                vregs = {rn}
            else:
                vregs = {rd, rn}
        elif (w & 0xBFE08C00) == 0x0E000000:  # TBL/TBX
            n = bits(w, 13, 2) + 1
            vregs = {rd, rm} | {(rn + i) % 32 for i in range(n)}
        if (w & 0x5F203C00) == 0x1E202000 or (w & 0x5F200C00) in (0x1E200400, 0x1E200C00):
            flags = True
        gprs = [(p, r) for p, r in gprs if r != 31]  # register 31 is zr in these encodings
        return Insn('asm', asm=AsmInsn(w, vregs, gprs, flags))


def cond_expr(cond):
    return Cond(cond) if cond < 14 else dec(1)


EA = Var('ea', U64)   # the address temporary of a lifted load or store (gen.py reads `uint64_t ea = ...;`)


def offset(base, off):
    """base + off or base - |off|, off a decimal int."""
    return Bin('+', base, dec(off)) if off >= 0 else Bin('-', base, dec(-off))


def emit_asm_batch(batch):
    """Emit one inline-asm block for a run of FP/SIMD instructions."""
    vregs = set()
    gmap = {}
    flags = False
    consts = []
    words = []
    for a in batch:
        vregs |= a.vregs
        flags |= a.flags
        w = a.word
        for pos, g in a.gprs:
            if g not in gmap:
                if len(gmap) + len(consts) >= len(SCRATCH):
                    raise Unsupported('scratch exhausted')
                gmap[g] = SCRATCH[len(gmap) + len(consts)]
            w = (w & ~(31 << pos)) | (gmap[g] << pos)
        for pos, val in a.consts:
            s = SCRATCH[len(gmap) + len(consts)]
            consts.append((s, val))
            w = (w & ~(31 << pos)) | (s << pos)
        words.append(w)
    lines = []
    ins = ['"r"(c)']
    for g, s in gmap.items():
        off = OFF_SP if g == 'sp' else OFF_X + 8 * g
        lines.append(f'ldr x{s}, [%0, #{off}]')
    for i, (s, val) in enumerate(consts):
        ins.append(f'"r"({hx(val)})')
        lines.append(f'mov x{s}, %{len(ins) - 1}')
    for v in sorted(vregs):
        lines.append(f'ldr q{v}, [%0, #{OFF_V + 16 * v}]')
    if flags:
        lines.append(f'ldr x16, [%0, #{OFF_NZCV}]')
        lines.append('msr nzcv, x16')
    lines += [f'.inst 0x{x:08x}' for x in words]
    if flags:
        lines.append('mrs x16, nzcv')
        lines.append(f'str x16, [%0, #{OFF_NZCV}]')
    for v in sorted(vregs):
        lines.append(f'str q{v}, [%0, #{OFF_V + 16 * v}]')
    for g, s in gmap.items():
        off = OFF_SP if g == 'sp' else OFF_X + 8 * g
        lines.append(f'str x{s}, [%0, #{off}]')
    clob = [f'"v{v}"' for v in sorted(vregs)]
    clob += [f'"x{s}"' for s in sorted(set(gmap.values()) | {s for s, _ in consts} | ({16} if flags else set()))]
    clob += ['"cc"', '"memory"']
    body = '\\n\\t'.join(lines)
    return f'__asm__ volatile("{body}" :: {", ".join(ins)} : {", ".join(clob)});'
