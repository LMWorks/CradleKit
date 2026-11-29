# SPDX-License-Identifier: GPL-3.0-or-later
"""options.loop_barrier_scope = 'exit_load': which call-free loops gen.py's loop_reads_exit gives the barrier. A loop
needs it when its way out depends on a load at an address that stays the same every pass (the compiler may hoist it
and the loop never sees another thread's write); a loop ending on a count, or reading through a pointer it moves,
does not. The instructions are written as the lifter's C before register locals (c->x[n], LD*, subs64(c, ...))."""
import unittest
from types import SimpleNamespace as I

from cradlelift.gen import call_free_loop, loop_body, loop_reads_exit

ENTRY = 0x1000


def op(code):
    return I(kind='op', code=code, cond=None, target=None)


def bcond(cond, target_index):
    return I(kind='bcond', code=None, cond=cond, target=ENTRY + 4 * target_index)


def b(target_index):
    return I(kind='b', code=None, cond=None, target=ENTRY + 4 * target_index)


def ret():
    return I(kind='ret', code=None, cond=None, target=None)


def load(dst, ea):
    return op(f'{{ uint64_t ea = {ea}; uint64_t v = LD32(ea); c->x[{dst}] = (uint64_t)(v); }}')


def why(insns, head=0, back=None, scope='exit_load'):
    return loop_reads_exit(insns, head, len(insns) - 1 if back is None else back, ENTRY, {}, {}, scope)


class LoopBarrier(unittest.TestCase):
    def test_spin_on_a_flag(self):
        # 0: ldr w0, [x1]   1: cbz w0, 0  -- waits for another thread: barrier
        self.assertEqual(why([load(0, 'c->x[1] + 0'), bcond('(uint32_t)c->x[0] == 0', 0)]), 'load_invariant')

    def test_spin_through_a_pointer_reloaded_each_pass(self):
        # ldr x8, [x19]; ldr w9, [x8, #4]; cbz w9, loop: x8 is rewritten every pass but always to the same value
        self.assertEqual(why([load(8, 'c->x[19] + 0'), load(9, 'c->x[8] + 0x4ull'),
                              bcond('(uint32_t)c->x[9] == 0', 0)]), 'load_invariant')

    def test_spin_on_the_stack(self):
        self.assertEqual(why([load(0, 'c->sp + 0x10ull'), bcond('(uint32_t)c->x[0] == 0', 0)]), 'load_sp')

    def test_counted_loop(self):
        # add x2, x2, #1; cmp x2, x3; b.ne loop  (x3 not loaded in the loop): no barrier
        self.assertFalse(why([op('c->x[2] = c->x[2] + 0x1ull;'), op('subs64(c, c->x[2], c->x[3]);'),
                              bcond('COND_NE(c)', 0)]))

    def test_bound_loaded_from_memory(self):
        # ldr x3, [x19, #8]; add x2, x2, #1; cmp x2, x3; b.lo loop: the bound's load is hoistable: barrier
        self.assertEqual(why([load(3, 'c->x[19] + 0x8ull'), op('c->x[2] = c->x[2] + 0x1ull;'),
                              op('subs64(c, c->x[2], c->x[3]);'), bcond('COND_CC(c)', 0)]), 'load_invariant')

    def test_walk_with_a_moving_pointer(self):
        # ldrb w0, [x1], #1; cbnz w0, loop  (strlen): a new address each pass, nothing to hoist
        self.assertFalse(why([op('{ uint64_t ea = c->x[1] + 0; uint64_t v = LD8(ea); c->x[0] = (uint64_t)(v); '
                                 'c->x[1] = ea + 0x1ull; }'),
                              bcond('(uint32_t)c->x[0] != 0', 0)]))

    def test_return_inside_the_loop_is_an_exit(self):
        # cmp x2, x3; b.eq out (a return); add x2, x2, #1; b loop
        self.assertFalse(why([op('subs64(c, c->x[2], c->x[3]);'), bcond('COND_EQ(c)', 4),
                              op('c->x[2] = c->x[2] + 0x1ull;'), b(0), ret()], back=3))

    def test_flag_exit_through_a_return(self):
        # ldr w0, [x1]; cbnz w0, out; b loop; out: ret  -- the way out is the return, decided by a hoistable load
        self.assertEqual(why([load(0, 'c->x[1] + 0'), bcond('(uint32_t)c->x[0] != 0', 3), b(0), ret()], back=2),
                         'load_invariant')

    def test_jump_table_index_is_followed(self):
        # ldr x8, [x1]; br x8 (a jump table whose cases loop back): the index comes from a hoistable load
        self.assertEqual(why([load(8, 'c->x[1] + 0'), I(kind='br', code=None, cond=None, target='c->x[8]'), b(0)]),
                         'load_invariant')
        # the index counts up: nothing to hoist
        self.assertFalse(why([op('c->x[8] = c->x[8] + 0x1ull;'), I(kind='br', code=None, cond=None,
                                                                    target='c->x[8]'), b(0)]))

    def test_fp_compare_follows_vector_registers(self):
        # ldr s0, [x1]; fcmp s0, s2; b.mi loop: the compared value is loaded from a fixed address
        fl = [op('{ uint64_t ea = c->x[1] + 0; c->v[0] = LD32(ea); }'),
              op('c->nzcv = cmp_s(c, VSF32(0), VSF32(2));'), bcond('COND_MI(c)', 0)]
        self.assertEqual(why(fl), 'load_invariant')
        # the value counts up in a vector register: no load decides the exit
        self.assertFalse(why([op('c->v[0] = simd_add(VSF32(0), VSF32(3));'),
                              op('c->nzcv = cmp_s(c, VSF32(0), VSF32(2));'), bcond('COND_MI(c)', 0)]))

    def test_vector_helper_is_kept_conservative(self):
        # a helper writes vector registers by number: the slice cannot be trusted
        self.assertEqual(why([op('fp_fma_s(c, 0, 1, 2, 3);'), op('c->nzcv = cmp_s(c, VSF32(0), VSF32(2));'),
                              bcond('COND_MI(c)', 0)]), 'untracked')

    def test_wait_scope(self):
        flag = [load(0, 'c->x[1] + 0'), bcond('(uint32_t)c->x[0] == 0', 0)]
        self.assertEqual(why(flag, scope='wait'), 'load_invariant_pure')
        # a spin with a pass limit, storing nothing: still a wait
        spin_limit = [load(0, 'c->x[1] + 0'), op('c->x[2] = c->x[2] + 0x1ull;'),
                      op('subs64(c, c->x[2], c->x[3]);'), bcond('COND_CS(c)', 5),
                      bcond('(uint32_t)c->x[0] == 0', 0), ret()]
        self.assertEqual(why(spin_limit, back=4, scope='wait'), 'load_invariant_nostore')
        # a counted loop that works (stores) with a bound loaded every pass: not a wait
        work = [load(3, 'c->x[19] + 0x8ull'),
                op('{ uint64_t ea = c->x[4] + (c->x[2] << 2); ST32(ea, (uint32_t)c->x[5]); }'),
                op('c->x[2] = c->x[2] + 0x1ull;'), op('subs64(c, c->x[2], c->x[3]);'), bcond('COND_CC(c)', 0)]
        self.assertFalse(why(work, scope='wait'))
        self.assertEqual(why(work, scope='exit_load'), 'load_invariant')


class LoopBody(unittest.TestCase):
    def test_call_off_the_path_is_not_in_the_loop(self):
        # 0: head  1: cbnz -> 4 (leaves)  2: ...  3: b 0 (back-edge)  4: bl (outside the loop)  5: ret
        succ = [[1], [4, 2], [3], [0], [5], []]
        self.assertEqual(loop_body(succ, 0, 3), [0, 1, 2, 3])

    def test_inner_branches_stay_in(self):
        # 0: head  1: b.eq -> 3  2: op  3: b.ne -> 0 (back-edge)  4: after
        succ = [[1], [3, 2], [3], [0, 4], []]
        self.assertEqual(loop_body(succ, 0, 3), [0, 1, 2, 3])


class EnteredMidBody(unittest.TestCase):
    """A spin wait entered at its load, after the yield at its head (Orbitals main+0x377aa0):
    0: yield (head)  1: ldrb w8, [x26, #0x500]  2: tbnz w8, #0 -> 0 (back-edge)  3: b 5
    4: swpab  -> 1 (the other entry: tbnz into the loop's middle)  5: bl  6: b 4"""
    KINDS = ['op', 'op', 'bcond', 'b', 'bcond', 'bl', 'b']
    SUCC = [[1], [2], [0, 3], [5], [1, 5], [6], [4], []]

    def test_call_free_loop(self):
        # loop_body walks back from the back-edge out through the other entry, up to the call; the call-free cycle
        # through the back-edge is the three instructions
        self.assertIn(5, loop_body(self.SUCC, 0, 2))
        self.assertEqual(call_free_loop(self.SUCC, self.KINDS, 0, 2), [0, 1, 2])

    def test_every_cycle_calls(self):
        # 0: head  1: bl  2: b.ne -> 0: no call-free cycle through the back-edge
        self.assertIsNone(call_free_loop([[1], [2], [0, 3], []], ['op', 'bl', 'bcond'], 0, 2))

    def test_exit_load(self):
        insns = [op('/* hint */'), I(kind='op', code='{ uint64_t ea = c->x[26] + 0x500ull; uint64_t v = LD8(ea); '
                                         'c->x[8] = (uint64_t)(v); }', cond=None, target=None),
                 bcond('((c->x[8] >> 0) & 1) != 0', 0)]
        self.assertEqual(loop_reads_exit(insns, 0, 2, ENTRY, {}, {}, 'wait', [0, 1, 2]), 'load_invariant_pure')


if __name__ == '__main__':
    unittest.main()
