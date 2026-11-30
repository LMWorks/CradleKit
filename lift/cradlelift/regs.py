# SPDX-License-Identifier: GPL-3.0-or-later
"""Function-local general registers for cradlelift/gen.py.

The lifter reads and writes the guest's X0-X30 and SP in the Cpu (c->x[n], c->sp), so every guest instruction loads
and stores memory, and the C compiler cannot keep a register in a host register across a guest store: guest stores go
through pointers that may alias the Cpu. A generated function instead copies the LOCALS registers it uses most into
locals at its entry (xN, sp_), works on those, and syncs with the Cpu only where something else reads or writes them:
before a call, an SVC, a trap, a return or a tail exit it stores the registers it changed since the last sync (spill),
and after an SVC it loads them all again (reload). The other registers stay in the Cpu.

After a call it reloads only X0-X18 and X30: AAPCS64 has the callee preserve X19-X29 and SP, so their locals still
hold what the Cpu holds. What would break that does not occur in TotK: main and subsdk0 import neither longjmp nor
the C++ unwinder, sdk's longjmp, __cxa_throw and _Unwind_* have no direct callers, and the runtime writes no register
above X3 of a running thread's Cpu except X30, which rt_call restores (runtime/hostfn.c). Guest fibers each run on a host fiber of their own with their own Cpu (runtime/kernel.c),
and ExitThread leaves by longjmp without returning. Bananza 3.2.0's main does import setjmp and longjmp: a guest
longjmp comes back either into the host setjmp gen.py puts at the setjmp call (options.setjmp = 'callsite', DKB),
which reloads every register after it, or into the function that called setjmp, which gen.py then builds without
register locals (options.setjmp = 'owner', Orbitals; the runtime's sjlj.c). options.callee_saved_trust = False
reloads those registers too.

Pinned ABI (options.abi = 'pinned'): the registers of pin (a prefix of PIN_ORDER) are also the function's arguments
(`uint64_t f(Cpu *c, px0, px30, psp, ...)`, rt_abi.h), every one of them a local, and X0 is the return value. At entry
the Cpu's copy of a pinned register may be stale (the caller passed it and did not store it), so the plan starts with
them dirty. Where a sync point stores registers depends on who reads the Cpu next:
- SPILL, a full sync (SVC, trap, poll, setjmp arming): every dirty local, pinned ones included; the runtime reads the
  Cpu there;
- SPILL_CALL, before a direct call, a tail call or rt_dispatch_p: the dirty locals that are not pinned (the callee
  takes the pinned ones as arguments);
- SPILL_RET, before `return x0`: the dirty locals that are not pinned, and the dirty pinned caller-saved ones but X0
  (the caller reloads X1-X18 from the Cpu after the call, RELOAD_CALL). Pinned callee-saved registers (X19-X29, SP)
  are not stored: the caller keeps its own copy in a local, which AAPCS64 says the callee left as it was
  (callee_saved_trust). Nor is a pinned X30: after the call it is the call's return address, which the caller sets. The Cpu's copy of one may then hold a value a callee stored at one of its sync points and
  later changed back: whoever enters lifted code from C (rt/dispatch.c rt_dispatch, an all-labels function around its
  calls) stores the values it passed back after the call (rt_abi.h RT_PIN_KS_SAVE / RT_PIN_KS_RESTORE).
After a call X0 is the returned value (dirty: not in the Cpu), X30 the return address and the pinned callee-saved
registers dirty (the Cpu's copy may be stale), and the rest equal the Cpu. ARGS stands for the pinned locals in argument order.

Only plain assignments write registers in the lifted C (`c->x[n] = ...`, `c->sp = ...`), and no code takes a
register's address, so the rewrite is textual. A register counts as dirty from a write until the next spill on some
path: plan() runs that forward over the function's control flow, so a call spills only what changed since the
previous call or the entry. Spilling a register that is not dirty is harmless (the local equals the Cpu), so where a
case is unclear the plan errs on spilling more.
"""
import re
from collections import Counter

REG = re.compile(r'c->x\[(\d+)\]|c->sp\b')
WRITE = re.compile(r'c->(?:x\[(\d+)\]|(sp))\s*=(?!=)')
# Lifted instructions that hand the Cpu to the runtime: SVCs return, BRK and undefined words do not.
ESCAPE = re.compile(r'\brt_(?:svc|brk|udf)\(c\b')
SP = 31   # index of SP in the register sets
# Markers gen.py puts where the Cpu must be current, resolved by Plan.resolve(): spill before; reload all, or reload
# what a call may change, after.
SPILL, RELOAD, RELOAD_CALL = '\x00S', '\x00R', '\x00C'
# options.abi = 'pinned' (module docstring, "Pinned ABI"): the spills before a call and before a return, and the
# pinned locals as arguments.
SPILL_CALL, SPILL_RET, ARGS = '\x00s', '\x00r', '\x00A'
SPILLS = (SPILL, SPILL_CALL, SPILL_RET)
CALLEE_SAVED = frozenset(range(19, 30)) | {SP}
# options.abi = 'pinned': the registers passed as arguments, most valuable first; options.abi_regs takes a prefix. X0 is
# first: it is also the return value. The order is the registers a function reads before it writes them (what an
# argument in a host register saves a load for), from 5,992 random functions of DKB's main (Bananza 458752), their entry
# blocks: X0 3,946, SP 2,842, X29 2,832, X30 2,831, X19 2,451, X1 1,836, X20 1,634, X21 1,094, X2 757, X22 739, X23 529,
# X24 396, X3 378; the scratch registers X8-X18 almost never (X8 is not among the first 20). After a call the caller
# reads X0 (6,040 of 15,562 calls) and nearly nothing else (X1 16 times): a pinned caller-saved register other than X0
# and X30 costs a store at every return, so the arguments X1-X7 come after the callee-saved registers they tie with.
PIN_ORDER = (0, 30, SP, 29, 19, 1, 20, 21, 2, 22, 23, 24, 3, 25, 28, 26, 27, 4, 5, 6, 7, 8, 9)
# Pinned registers a call leaves as they were (AAPCS64), or, for X30, at a value the caller knows: after a call returns,
# X30 is its return address (a lifted `ret` is `ret x30`, and returns there). These are not stored at a return.
KEEP_PIN = CALLEE_SAVED | {30}
# Locals per function: the most used registers. Past some count clang spills them to the stack and the syncs stay
# (300 hot TotK functions: fewest instructions and memory operands at 4-6). Bananza's hot job-worker functions are
# long (1.0.0 main's f_7000004180: 9,000 lines of C) and keep more registers busy: over six alternating 60 s runs of
# a player's save (tutorial-cave scenario) 10 gave 59.2 fps on average (58.3 to 59.6) against 58.8 at 6 (58.5 to
# 59.2). TotK and Orbitals are unmeasured at 10; options.reg_locals = 6 gives their output.
LOCALS = 10


def name(r):
    return 'sp_' if r == SP else f'x{r}'


def cpu(r):
    return 'c->sp' if r == SP else f'c->x[{r}]'


def param(r):
    """The argument a pinned register arrives in (rt_abi.h RT_PIN_PARAMS)."""
    return 'psp' if r == SP else f'px{r}'


def refs(text):
    """Registers text reads or writes, once per occurrence."""
    return [SP if m.group(0) == 'c->sp' else int(m.group(1)) for m in REG.finditer(text)]


def written(text):
    return {SP if m.group(2) else int(m.group(1)) for m in WRITE.finditer(text)}


class Plan:
    def __init__(self, regs, spill, kept, pin=()):
        self.regs = regs     # sorted registers the function keeps in locals
        self.local = set(regs)
        self.spill = spill   # per instruction: registers to store at its sync points
        self.kept = kept     # registers a call leaves as they were (CALLEE_SAVED, or none)
        self.pin = pin       # options.abi = 'pinned': the argument registers, in order (all of them locals)
        pinned = set(pin)
        # what SPILL_CALL and SPILL_RET leave out of an instruction's spill set
        self.no_call = pinned
        self.no_ret = (pinned & KEEP_PIN) | ({0} if pin else set())
        # the reloads depend on the function only: built once, not per instruction (a fifth of gen.py's time)
        self.reload = ''.join(f' {name(r)} = {cpu(r)};' for r in regs)
        # (pinned: X0 is the call's value, assigned by the call itself)
        self.reload_call = ''.join(f' {name(r)} = {cpu(r)};' for r in regs
                                   if r not in kept and not (pin and r == 0) and not (r == 30 and 30 in pinned))
        self.args = ', '.join(name(r) for r in pin)

    def decl(self):
        """Locals at the top of the function, loaded from the Cpu (pinned ones from their arguments)."""
        pinned = set(self.pin)
        return 'uint64_t ' + ', '.join(f'{name(r)} = {param(r) if r in pinned else cpu(r)}' for r in self.regs) + ';' \
            if self.regs else ''

    def resolve(self, i, text):
        """text of instruction i with its registers on the locals and its sync markers expanded."""
        def local(m):
            r = SP if m.group(0) == 'c->sp' else int(m.group(1))
            return name(r) if r in self.local else m.group(0)

        text = REG.sub(local, text)
        if '\x00' not in text:
            return text
        sp = self.spill[i]
        if SPILL in text:
            text = text.replace(SPILL, ''.join(f'{cpu(r)} = {name(r)}; ' for r in sorted(sp)))
        if SPILL_CALL in text:
            text = text.replace(SPILL_CALL, ''.join(f'{cpu(r)} = {name(r)}; ' for r in sorted(sp - self.no_call)))
        if SPILL_RET in text:
            text = text.replace(SPILL_RET, ''.join(f'{cpu(r)} = {name(r)}; ' for r in sorted(sp - self.no_ret)))
        return text.replace(RELOAD, self.reload).replace(RELOAD_CALL, self.reload_call).replace(ARGS, self.args)


def plan(texts, succ, clean, n_locals=LOCALS, kept=CALLEE_SAVED, pin=(), calls=frozenset()):
    """texts[i]: instruction i's C with markers; succ[i]: successor indices inside the function; clean: instructions
    after which every local equals the Cpu (a call or an SVC that spills and reloads on every path through it);
    n_locals: how many registers to keep in locals; kept: registers a call does not reload. pin (options.abi =
    'pinned'): the argument registers, in order, always locals and dirty at entry; calls: the instructions of clean
    that are calls, after which X0 and the pinned callee-saved registers stay dirty (module docstring)."""
    n = len(texts)
    uses = Counter(r for t in texts for r in refs(t))
    regs = {r for r, _ in sorted(uses.items(), key=lambda kv: (-kv[1], kv[0]))[:n_locals]} | set(pin)
    writes = [written(t) & regs for t in texts]
    entry = set(pin)
    after_call = ({0} | (entry & KEEP_PIN)) if pin else set()
    dirty = [set() for _ in range(n)]
    seen = [False] * n
    work = [0] if n else []
    if n:
        seen[0] = True
        dirty[0] = set(entry)
    while work:
        i = work.pop()
        out = (after_call if i in calls else set()) if i in clean else dirty[i] | writes[i]
        for s in succ[i]:
            if not seen[s] or not out <= dirty[s]:
                seen[s] = True
                dirty[s] |= out
                work.append(s)
    every = set().union(*writes) | entry if writes else set(entry)
    for i in range(n):
        if not seen[i]:   # not reached from the entry in the plan's flow: anything may be dirty
            dirty[i] = every
    # A sync point stores what was dirty on entry to its instruction and what the instruction wrote before it
    # (c->x[30] of a call): all the instruction's writes, which is at most a little more.
    return Plan(sorted(regs), [dirty[i] | writes[i] if any(m in texts[i] for m in SPILLS) else set()
                               for i in range(n)], kept, tuple(pin))
