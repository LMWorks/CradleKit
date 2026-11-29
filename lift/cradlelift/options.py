# SPDX-License-Identifier: GPL-3.0-or-later
"""The lifter's emit options: every choice of emitted behaviour on which DKB Recomp and Orbitals differed, and the slots
for what Grapnel's lifter does that this one does not do yet.

Why one place: the three games share one lifter, so a per-game difference must be a value in the game's profile
(cradlelift/profile.py), never a branch on the game in code. Each option says what each choice means and why it exists;
README.md has the table of which game needs which value.

Three kinds of option:
- real choices (stlr, cntfrq, setjmp, reg_locals, lazy_fcmp, ...): both values are correct for some runtime;
- fixes and coverage one lifter had and the other did not (loop_barrier, adrp_clobber_check, padded_prologues, pacga,
  fp16_sign, pac_branches): the default is the fix, for every game; the old value exists only so that the
  original output can be reproduced (tools/equiv.py) and a hunk of a diff can be traced to the fix that made it;
- Grapnel's (loop_poll, mem_base, dirty_marks, fpsr, fast_fp): named now so a profile can say what it will need, and
  refused with "not implemented yet" until a later step ports them. Their defaults are what this lifter does today.
"""
from dataclasses import dataclass, field, fields

# Grapnel's emit features (shared-platform-plan.md 3.4, 3.5, 3.10), ported in later steps. Option -> what it will do.
NOT_YET = {
    'loop_poll': 'a poll at every loop back-edge (Grapnel; the Eden-hosted build needs it)',
    'mem_base': 'a constant added to every guest access (the Eden-hosted build: the emulator\'s fast-memory base)',
    'dirty_marks': 'a software dirty mark per guest store (CradleKit plat_win_mark)',
    'fpsr': 'FPSR cumulative exception bits and QC',
    'fast_fp': 'Grapnel\'s fast FP path (MXCSR-based, x86-64 only)',
}


class OptionError(ValueError):
    pass


@dataclass(frozen=True)
class Options:
    # ---- real choices -------------------------------------------------------------------------------------------
    # Guest registers per function kept in C locals (regs.py). DKB measured 10 against 6 on Bananza (59.2 against
    # 58.8 fps, six alternating 60 s runs); 6 came from 300 hot TotK functions (fewest instructions at 4-6). Orbitals
    # still uses 6, unmeasured at 10.
    reg_locals: int = 10
    # Reload X19-X29 and SP after a call too (False), instead of trusting AAPCS64 (True). False is slower and only for
    # telling a broken callee from a generator bug.
    callee_saved_trust: bool = True
    # STLR as 'seq_cst' or 'release'. ARM orders STLR before a later LDAR (RCsc), which C++ seq_cst atomics compiled
    # for AArch64 rely on; a release store on x86-64 is a plain mov that a later load may pass. Orbitals made it
    # seq_cst (XCHG) after a rare corruption of Unreal's render graph; DKB still emits release (stlN in cpu.h). The
    # default is the fix: seq_cst. 'release' keeps DKB's exact output.
    stlr: str = 'seq_cst'
    # CNTFRQ_EL0, as a C expression. The counter runs at 19.2 MHz on Switch and 31.25 MHz on Switch 2. DKB emits the
    # constant 19200000ull for both of its games (its runtime's rt_tick_hz() says 31.25 MHz for Bananza, so a
    # Bananza read of CNTFRQ_EL0 disagrees with GetSystemTickFrequency); Orbitals emits RT_TICK_HZ. The default asks
    # the runtime, which knows its guest.
    cntfrq: str = 'rt_tick_hz()'
    # How a call to setjmp is lifted, so that a guest longjmp can come back:
    # 'owner'    (Orbitals) every function that calls setjmp (imported through a PLT stub, or exported, and sigsetjmp)
    #            is built with every instruction a label and entered through rt_sj_owner(c, fb, lo, hi), which keeps a
    #            host setjmp point per live call; rt_dispatch's slow path calls rt_sj_resume for a pc it cannot find.
    # 'callsite' (DKB) each `bl setjmp` through an imported PLT stub gets a host jmp_buf in the calling frame, armed by
    #            rt_setjmp_arm; a setjmp call in a function with an unresolved computed br is refused.
    # 'none'     setjmp is an ordinary call (a guest longjmp then cannot come back into lifted code).
    # Default 'owner': it covers exported setjmp and sigsetjmp too, and has no restriction on the calling function.
    setjmp: str = 'owner'
    # FCMP flags kept as the operands in F (fa/fb, da/db) and compared at the reader, instead of packed at once (DKB).
    # Functions that execute MSR FPCR keep packed flags anyway (MXCSR.DAZ may change between). Off reproduces
    # Orbitals' output.
    lazy_fcmp: bool = True
    # ---- fixes and coverage (default: on; off only reproduces an old output) ---------------------------------------
    # A compiler barrier on every back-edge of a loop without calls: without it clang hoists a load another thread
    # changes out of the loop and leaves a jmp to itself (Orbitals main+0x27ebb20). Orbitals has it, DKB does not.
    loop_barrier: bool = True
    # Which call-free loops get the barrier (gen.py loop_reads_exit): 'all' (Orbitals' rule); 'exit_load': a loop whose
    # way out depends on a load at an address it does not move (the compiler may hoist that load); 'wait': of those,
    # the waits only: the exit depends on nothing else that changes from pass to pass (hoisting could make it endless),
    # or the loop stores nothing (a spin with a pass limit, which would otherwise always run out). A loop that ends on
    # a count while it works keeps the optimisations the barrier forbids. Anything not followed gets the barrier.
    loop_barrier_scope: str = 'wait'
    # ADRP+ADD pairing in discovery stops at an instruction that writes the ADRP's register in between (Orbitals issue
    # #40: a false function start split a switch). DKB lacks it.
    adrp_clobber_check: bool = True
    # A PACIBSP, PACIASP or BTI c right after a zero word (the linker's padding) is a function start (Orbitals: a
    # function reached only through a C++ member-function pointer). DKB lacks it.
    padded_prologues: bool = True
    # PAC branches: 'all' lifts BRA{A,B}[Z], BLRA{A,B}[Z] and RETA{A,B} as BR, BLR and RET (DKB); 'ret' only RETAA and
    # RETAB (Orbitals), the others becoming traps.
    pac_branches: str = 'all'
    # PACGA as a fixed mix of its operands (cpu.h rt_pacga; Orbitals). Off: a trap, as DKB.
    pacga: bool = True
    # FP16 FABS and FNEG (vector), the sign bit of each lane (Orbitals). Off: a trap, as DKB.
    fp16_sign: bool = True
    # ---- output naming --------------------------------------------------------------------------------------------
    # Written into every generated file: a commit check can refuse anything carrying it (game-derived code).
    marker: str = 'CRADLELIFT_' + 'GENERATED_FROM_GAME_CODE'
    # The folder the header line of every generated file names the generator in: "<tool_name>/gen.py",
    # "<tool_name>/layout.py" ("recomp" in both originals).
    tool_name: str = 'cradlelift'
    # Prefix every run-time switch of a code mod must carry (patches.load_mods).
    env_prefix: str = 'CRADLE_'
    # Code mods (Orbitals): <mod>/mod.json "patches" merged into the table, --image bytes lifted in place, and the
    # RT_IMAGE_PATCHES macros in patches.h. Orbitals removed the mods page on 27/11/2026 but kept these until its next
    # generator change.
    code_mods: bool = False
    # ---- Grapnel's, not implemented yet (NOT_YET) -------------------------------------------------------------------
    loop_poll: bool = False
    mem_base: int = 0
    dirty_marks: bool = False
    fpsr: bool = False
    fast_fp: bool = False

    def __post_init__(self):
        if self.stlr not in ('seq_cst', 'release'):
            raise OptionError(f'stlr = {self.stlr!r}: seq_cst or release')
        if self.setjmp not in ('owner', 'callsite', 'none'):
            raise OptionError(f'setjmp = {self.setjmp!r}: owner, callsite or none')
        if self.pac_branches not in ('all', 'ret'):
            raise OptionError(f'pac_branches = {self.pac_branches!r}: all or ret')
        if not 0 <= self.reg_locals <= 32:
            raise OptionError(f'reg_locals = {self.reg_locals}: 0 to 32')
        if not self.cntfrq.strip():
            raise OptionError('cntfrq is empty')
        for name, what in NOT_YET.items():
            if getattr(self, name) != DEFAULTS[name]:
                raise OptionError(f'{name}: not implemented yet ({what})')

    @classmethod
    def from_dict(cls, d, where='options'):
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise OptionError(f'{where}: unknown option(s) {", ".join(sorted(unknown))}')
        types = {f.name: type(DEFAULTS[f.name]) for f in fields(cls)}
        for k, v in d.items():
            if types[k] is bool and not isinstance(v, bool) or types[k] is not bool and not isinstance(v, types[k]):
                raise OptionError(f'{where}: {k} = {v!r} is not a {types[k].__name__}')
        o = cls(**d)
        if o.loop_barrier_scope not in ('all', 'exit_load', 'wait'):
            raise OptionError(f"{where}: loop_barrier_scope = {o.loop_barrier_scope!r}: 'all', 'exit_load' or 'wait'")
        return o

    def changed(self):
        """{name: value} of the options that differ from the defaults (for the manifest)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) != DEFAULTS[f.name]}


DEFAULTS = {f.name: f.default for f in fields(Options)}
