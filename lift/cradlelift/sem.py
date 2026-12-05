# SPDX-License-Identifier: GPL-3.0-or-later
"""The lifter's backend-neutral form of an instruction's semantics: a small typed expression and statement tree.

Why: the lifter has two outputs, C (the baseline, cradlelift/gen.py) and LLVM IR (cradlelift/ir.py, the second
backend of shared-platform-plan.md 3.10). Each instruction's meaning is written once, in lifter.py, as a tree of these
nodes; the C backend prints it, the IR backend lowers it.

The C a node prints is the text the lifter wrote before the tree existed, byte for byte: every node class is one of
its text templates (an assignment, a cast written with or without parentheses around its operand, a binary operation
written with or without parentheses around it, a helper call...), and a node's text is computed once, when it is
built, from its children's texts (`str(node)`, also through f-strings, which is how simd_c.py still builds its text).
So C output cannot drift from the old output unless a template changes, and gen.py's analyses (regs.py, flags.py, the
loop barrier, the dirty-mark groups, the fast-float regions) keep reading the same text.

The semantics are C's, made explicit: every expression carries its C type (signedness and width) computed with C's
integer promotions and usual arithmetic conversions, which is what the IR backend needs to lower `a + b` exactly as
clang would compile the C. Helper calls (subs64, clz64, ldx32, ...) keep their rt/cpu.h names; ir.py knows what each
means. Text the tree does not model (the FP/SIMD lowering of simd_c.py, for now) is a Raw node: the C backend prints
it, the IR backend refuses the function, which then stays C (ir.py, "fallback").
"""

# ---- C types: (signed, bits). 'int' literals and comparison results are (True, 32).
INT = (True, 32)
U8, U16, U32, U64, U128 = (False, 8), (False, 16), (False, 32), (False, 64), (False, 128)
S8, S16, S32, S64, S128 = (True, 8), (True, 16), (True, 32), (True, 64), (True, 128)
# Floating-point scalars ('f', bits) and the vector types of rt/simd.h ('v', element type, lanes): the FP/SIMD
# lowering's (simd_c.py).
F32, F64 = ('f', 32), ('f', 64)


def vec(e, n):
    return ('v', e, n)


VEC = {'vu8': vec(U8, 16), 'vs8': vec(S8, 16), 'vu16': vec(U16, 8), 'vs16': vec(S16, 8), 'vu32': vec(U32, 4),
       'vs32': vec(S32, 4), 'vu64': vec(U64, 2), 'vs64': vec(S64, 2), 'vf32': vec(F32, 4), 'vf64': vec(F64, 2)}
SPELL = {
    'uint8_t': U8, 'uint16_t': U16, 'uint32_t': U32, 'uint64_t': U64, 'uintptr_t': U64,
    'int8_t': S8, 'int16_t': S16, 'int32_t': S32, 'int64_t': S64, 'int': INT,
    '__int128': S128, 'unsigned __int128': U128, '__uint128_t': U128, 'u128': U128,
    'sa16': U16, 'sa32': U32, 'sa64': U64, 'float': F32, 'double': F64, **VEC,
}


def is_vec(t):
    return t is not None and t[0] == 'v'


def is_float(t):
    return t is not None and t[0] == 'f'


def bits_of(t):
    """Width of a scalar or vector type in bits."""
    return t[1][1] * t[2] if t[0] == 'v' else t[1]


def spelling(t):
    """The C spelling of a type the lifter writes in declarations."""
    s, b = t
    return f'{"" if s else "u"}int{b}_t' if b < 128 else ('__int128' if s else '__uint128_t')


def promote(t):
    return INT if t[0] in (True, False) and t[1] < 32 else t


def arith(a, b):
    """C's usual arithmetic conversions of two types (a vector operand makes the vector type, as clang's vector
    extension does with a scalar operand; a float makes the float type)."""
    if is_vec(a) or is_vec(b):
        return a if is_vec(a) else b
    if is_float(a) or is_float(b):
        return max((x for x in (a, b) if is_float(x)), key=lambda x: x[1])
    a, b = promote(a), promote(b)
    if a == b:
        return a
    if a[0] == b[0]:
        return a if a[1] >= b[1] else b
    u, s = (a, b) if not a[0] else (b, a)
    return u if u[1] >= s[1] else s


# ---- expressions

class Expr:
    __slots__ = ('s', 't')

    def __str__(self):
        return self.s

    def __format__(self, spec):
        return self.s


class Lit(Expr):
    """An integer literal as the lifter writes it: hx() ('0x10ull'), decimal ('16'), '0u', '0ull'."""
    __slots__ = ('v',)

    def __init__(self, v, text, t):
        self.v, self.s, self.t = v, text, t


def hxl(v):
    """lifter.hx as a literal: 0x...ull, uint64_t."""
    return Lit(v, f'0x{v:x}ull', U64)


def dec(v):
    """A decimal int literal (offsets, shift counts, sizes)."""
    x = DEC.get(v)
    return x if x is not None else Lit(v, str(v), INT)


DEC = {v: Lit(v, str(v), INT) for v in range(-1, 257)}   # nodes are immutable: the common ones are shared
ZERO64 = Lit(0, '0ull', U64)
ZERO32 = Lit(0, '0u', U32)


class Sym(Expr):
    """A named constant the IR backend knows: __ATOMIC_* orders, CC_* conditions."""
    __slots__ = ()

    def __init__(self, name):
        self.s, self.t = name, INT


class Reg(Expr):
    """A guest general register X0-X30, or SP (r = 31), read or written as the 64-bit Cpu field."""
    __slots__ = ('r',)

    def __init__(self, r):
        self.r, self.t = r, U64
        self.s = 'c->sp' if r == 31 else f'c->x[{r}]'


SP = 31
REGS = [Reg(r) for r in range(32)]   # shared: lifter.X and friends return these


class Field(Expr):
    """Another Cpu field: tpidr, tpidrro, nzcv, fpcr, fpsr, excl_addr, pc."""
    __slots__ = ('name',)

    def __init__(self, name):
        self.name, self.s, self.t = name, f'c->{name}', U64


class Var(Expr):
    """A temporary declared by a Decl in the same instruction (ea, v, a, b, p, st, e, ma)."""
    __slots__ = ('name',)

    def __init__(self, name, t):
        self.name, self.s, self.t = name, name, t


class CpuArg(Expr):
    """The `c` passed to a helper."""
    __slots__ = ()

    def __init__(self):
        self.s, self.t = 'c', None


CPU = CpuArg()


class Cast(Expr):
    """(T)e, or (T)(e) with paren."""
    __slots__ = ('e', 'spell', 'paren')

    def __init__(self, spell, e, paren=False):
        self.e, self.spell, self.paren, self.t = e, spell, paren, SPELL[spell]
        self.s = f'({spell})({e.s})' if paren else f'({spell}){e.s}'


class Bin(Expr):
    """a op b, or (a op b) with paren. Arithmetic, bitwise, shifts, comparisons, && and ||."""
    __slots__ = ('op', 'a', 'b', 'paren')
    CMP = ('==', '!=', '<', '>', '<=', '>=', '&&', '||')

    def __init__(self, op, a, b, paren=False):
        self.op, self.a, self.b, self.paren = op, a, b, paren
        self.s = f'({a.s} {op} {b.s})' if paren else f'{a.s} {op} {b.s}'

    @property
    def t(self):   # (computed when asked: the C backend never asks, and lifting is the generator's hot path)
        if self.op in self.CMP:
            v = self.a.t if is_vec(self.a.t) else self.b.t
            if is_vec(v):   # a vector compare: lanes of -1 or 0, signed, of the operands' lane width
                return vec((True, v[1][1]), v[2])
            return INT
        if self.op in ('<<', '>>'):
            return promote(self.a.t)
        return arith(self.a.t, self.b.t)


class Un(Expr):
    """~e, -e, !e."""
    __slots__ = ('op', 'e')

    def __init__(self, op, e):
        self.op, self.e = op, e
        self.s = f'{op}{e.s}'

    @property
    def t(self):
        return INT if self.op == '!' else promote(self.e.t)


class Paren(Expr):
    """(e): only the text changes."""
    __slots__ = ('e',)

    def __init__(self, e):
        self.e, self.s = e, f'({e.s})'

    @property
    def t(self):
        return self.e.t


class Select(Expr):
    """cond ? a : b."""
    __slots__ = ('c', 'a', 'b')

    def __init__(self, c, a, b):
        self.c, self.a, self.b = c, a, b
        self.s = f'{c.s} ? {a.s} : {b.s}'

    @property
    def t(self):
        return arith(self.a.t, self.b.t)


class Call(Expr):
    """A helper of rt/ (cpu.h, simd.h) or the runtime, or a builtin, by its C name. t: its result type (None: void).
    ir.py maps each name to its meaning; flag helpers (subs64, logic32, adcs64, ...) are what flags.py rewrites."""
    __slots__ = ('name', 'args')

    def __init__(self, name, args, t):
        self.name, self.args, self.t = name, args, t
        self.s = f'{name}({", ".join(a.s for a in args)})'


class Cond(Expr):
    """COND_xx(c): a condition on the guest flags (cc: 0-13, lifter.COND_NAMES)."""
    __slots__ = ('cc',)
    NAMES = ['eq', 'ne', 'cs', 'cc', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le']

    def __init__(self, cc):
        self.cc, self.t = cc, INT
        self.s = f'COND_{self.NAMES[cc].upper()}(c)'


class Load(Expr):
    """LDn(a): an n-bit plain load of guest memory, zero-extended to its uint type."""
    __slots__ = ('n', 'a')

    def __init__(self, n, a):
        self.n, self.a, self.t = n, a, (False, n)
        self.s = f'LD{n}({a.s})'


class Host(Expr):
    """The host address of the guest address a, as an integer: (uintptr_t)(a), or RT_HOST(a) with options.mem_base."""
    __slots__ = ('a', 'base')

    def __init__(self, a, base):
        self.a, self.base, self.t = a, base, U64
        self.s = f'RT_HOST({a.s})' if base else f'(uintptr_t)({a.s})'


class TName(Expr):
    """A type name as a macro argument (VREG(vu32, 3))."""
    __slots__ = ('spell',)

    def __init__(self, spell):
        self.spell, self.s, self.t = spell, spell, None


class VecLit(Expr):
    """(T){e1, e2} or (T){}: a vector with its first lanes given and the others zero."""
    __slots__ = ('spell', 'items')

    def __init__(self, spell, items):
        self.spell, self.items, self.t = spell, items, SPELL[spell]
        self.s = f'({spell}){{{", ".join(e.s for e in items)}}}'


class Index(Expr):
    """e[i]: lane i of the vector e."""
    __slots__ = ('e', 'i')

    def __init__(self, e, i):
        self.e, self.i = e, i
        self.s = f'{e.s}[{i}]'

    @property
    def t(self):
        return self.e.t[1]


class VFull(Expr):
    """c->v[n]: the whole 128-bit V register n."""
    __slots__ = ('n',)

    def __init__(self, n):
        self.n, self.s, self.t = n, f'c->v[{n}]', U128


class Lane(Expr):
    """((P *)&c->v[n])[i]: lane i of V register n seen as an array of P (uint8_t, sa16, sa32, sa64)."""
    __slots__ = ('spell', 'n', 'i')

    def __init__(self, spell, n, i):
        self.spell, self.n, self.i, self.t = spell, n, i, SPELL[spell]
        self.s = f'(({spell} *)&c->v[{n}])[{i}]'


class Ptr(Expr):
    """(T *)h: a host address h as a pointer to T, for the __atomic builtins. (void*)h for memset."""
    __slots__ = ('spell', 'h')

    def __init__(self, spell, h):
        self.spell, self.h, self.t = spell, h, None
        self.s = f'(void*){h.s}' if spell == 'void' else f'({spell} *){h.s}'


class AddrOf(Expr):
    """&v of a temporary (the expected value of __atomic_compare_exchange_n)."""
    __slots__ = ('v',)

    def __init__(self, v):
        self.v, self.s, self.t = v, f'&{v.s}', None


class RawExpr(Expr):
    """A C expression the tree does not model, given as text (options.cntfrq: 'rt_tick_hz()', '19200000ull',
    'RT_TICK_HZ'). ir.py lowers an integer literal or a call of a function without arguments, nothing else."""
    __slots__ = ()

    def __init__(self, text, t=U64):
        self.s, self.t = text, t


# ---- statements

class Stmt:
    __slots__ = ('s',)

    def __str__(self):
        return self.s

    def __format__(self, spec):
        return self.s


class Assign(Stmt):
    """lhs = rhs; with C's conversion of rhs to the type of lhs (a Reg, Field or Var)."""
    __slots__ = ('lhs', 'rhs')

    def __init__(self, lhs, rhs):
        self.lhs, self.rhs = lhs, rhs
        self.s = f'{lhs.s} = {rhs.s};'


class Discard(Stmt):
    """(void)(e); or (void)e; with paren False: e for its side effects (a flag-setting result written to XZR)."""
    __slots__ = ('e', 'paren')

    def __init__(self, e, paren=True):
        self.e, self.paren = e, paren
        self.s = f'(void)({e.s});' if paren else f'(void){e.s};'


class Decl(Stmt):
    """T a = e1, b = e2; declaring temporaries of one type (spell) for the rest of the instruction's block."""
    __slots__ = ('spell', 'items')

    def __init__(self, spell, items):
        self.spell, self.items = spell, items   # [(Var, init)]
        self.s = f'{spell} ' + ', '.join(f'{v.s} = {e.s}' for v, e in items) + ';'


class Store(Stmt):
    """STn(a, v); a plain n-bit store of guest memory (v converted to uintn_t)."""
    __slots__ = ('n', 'a', 'v')

    def __init__(self, n, a, v):
        self.n, self.a, self.v = n, a, v
        self.s = f'ST{n}({a.s}, {v.s});'


class Mark(Stmt):
    """RT_MARK(a, n); options.dirty_marks: the pages of an n-byte guest store at a are written (rt/cpu.h)."""
    __slots__ = ('a', 'n')

    def __init__(self, a, n):
        self.a, self.n = a, n
        self.s = f'RT_MARK({a.s}, {n.s});'

class Prestore(Stmt):
    """Keep the effective address and the successful store inside one journal reservation."""
    __slots__ = ('a', 'n', 'body')

    def __init__(self, mark, body):
        self.a, self.n, self.body = mark.a, mark.n, body
        self.s = f'RT_PRESTORE({self.a.s}, {self.n.s}, {body.s});'


class Do(Stmt):
    """e; a call for its effect (rt_svc, stl32, rt_fpcr_sync, __atomic_store_n, memset, ...)."""
    __slots__ = ('e',)

    def __init__(self, e):
        self.e, self.s = e, f'{e.s};'


class If(Stmt):
    """if (c) then [else other], each a statement."""
    __slots__ = ('c', 'then', 'other')

    def __init__(self, c, then, other=None):
        self.c, self.then, self.other = c, then, other
        self.s = f'if ({c.s}) {then.s}' + (f' else {other.s}' if other is not None else '')


class Comment(Stmt):
    """/* text */: an instruction with no effect here (hints, cache maintenance, PAC, prefetch)."""
    __slots__ = ('text',)

    def __init__(self, text):
        self.text, self.s = text, f'/* {text} */'


class Seq(Stmt):
    """Statements one after another, joined by a space."""
    __slots__ = ('items',)

    def __init__(self, items):
        self.items = [i for i in items if i is not None]
        self.s = ' '.join(i.s for i in self.items)


class Block(Stmt):
    """{ statements }: the scope of the temporaries its Decls declare."""
    __slots__ = ('items',)

    def __init__(self, items):
        self.items = [i for i in items if i is not None]
        self.s = '{ ' + ' '.join(i.s for i in self.items) + ' }'


class Raw(Stmt):
    """C text the tree does not model (simd_c.py's FP/SIMD lowering, the inline-asm path). The C backend prints it;
    ir.py cannot lower it, and the function it is in stays C."""
    __slots__ = ()

    def __init__(self, text):
        self.s = text


def stmt(x):
    """x as a statement: a string becomes Raw."""
    return x if isinstance(x, Stmt) else Raw(x)


KIDS = {}   # class: the slots holding child nodes (or lists of nodes, or of (Var, init) pairs)


def kids(node):
    """The child nodes of a node, in order."""
    out = []
    for k in KIDS.get(type(node), ()):
        x = getattr(node, k)
        if isinstance(x, list):
            for y in x:
                out.extend(y if isinstance(y, tuple) else (y,))
        elif x is not None:
            out.append(x)
    return out


def walk(node):
    """Every node of a tree, parents before children."""
    todo = [node]
    while todo:
        n = todo.pop()
        yield n
        todo.extend(reversed(kids(n)))


KIDS.update({Cast: ('e',), Bin: ('a', 'b'), Un: ('e',), Paren: ('e',), Select: ('c', 'a', 'b'), Call: ('args',),
             Load: ('a',), Host: ('a',), Ptr: ('h',), AddrOf: ('v',), Assign: ('lhs', 'rhs'), Discard: ('e',),
             Decl: ('items',), Store: ('a', 'v'), Mark: ('a', 'n'), Do: ('e',), If: ('c', 'then', 'other'),
             Seq: ('items',), Block: ('items',), VecLit: ('items',), Index: ('e',)})
