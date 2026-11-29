// SPDX-License-Identifier: GPL-3.0-or-later
// (cradlekit) Ampere's warp-cooperative matrix instructions: HMMA, LDSM, MOVM. A fragment is spread over the warp's 32
// lanes as PTX documents it (mma.m16n8k16, ldmatrix, movmatrix): lane L holds row L / 4 (and L / 4 + 8) at columns
// 2 (L % 4), + 1. HMMA.16816.F16 is Grapnel's MatrixMulAddF16 (a subgroup matrix multiply on the host's cooperative
// matrices) where the host has them; otherwise, and for the other shapes, each lane gathers what it needs with
// shuffles and computes its own part (nxnative's Ryujinx AHmma), as Grapnel's EDEN_NX2_TENSOR expansion did.
// Encodings and the per-lane forms: nxnative's Ryujinx InstEmitAmpereTensor.cs (AHmma, ALdsm, LdsmLane, AMovm; MIT),
// Mesa NAK sm70_encode.rs (OpHmma, OpLdsm, OpMovm; MIT); the subgroup barriers around LDSM: Grapnel's lowering after
// nxnative (LDSM reads rows that other lanes stored).
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "shader_recompiler/frontend/ampere/translate.h"
#include "shader_recompiler/frontend/ampere/translate/visitor.h"

namespace Shader::Ampere {
namespace {

bool EnvOn(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

IR::F32 HalfOf(IR::IREmitter& ir, const IR::U32& packed, u32 half) {
    return IR::F32{ir.CompositeExtract(ir.UnpackHalf2x16(packed), half)};
}

IR::U32 Shuffle(IR::IREmitter& ir, const IR::U32& value, const IR::U32& lane) {
    return ir.ShuffleIndex(value, lane, ir.Imm32(31u), ir.Imm32(0u));
}

} // Anonymous namespace

void Visitor::Tensor() {
    const u32 op{x.Opcode()};
    if (op == 0x23a) {   // MOVM.16.MT88 Rd, Ra: the 8 x 8 matrix of halves the warp holds, transposed into the same layout
        if (x.Bits(78, 2) != 0) {
            Fail("MOVM mode");
        }
        const IR::U32 lane{ir.LaneId()};
        const IR::U32 r{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
        const IR::U32 src{R(x.Ra())};
        IR::U32 h[2];
        for (u32 j = 0; j < 2; ++j) {
            // out (r, c = 2t + j) = in (c, r): held by lane 4c + r / 2, half r % 2
            const IR::U32 c{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(j))};
            const IR::U32 v{Shuffle(ir, src, ir.IAdd(ir.ShiftLeftLogical(c, ir.Imm32(2u)), ir.ShiftRightLogical(r, ir.Imm32(1u))))};
            h[j] = ir.BitFieldExtract(v, ir.ShiftLeftLogical(ir.BitwiseAnd(r, ir.Imm32(1u)), ir.Imm32(4u)), ir.Imm32(16u));
        }
        SetR(x.Rd(), ir.BitwiseOr(h[0], ir.ShiftLeftLogical(h[1], ir.Imm32(16u))));
        return;
    }
    if (op == 0x83b) {   // LDSM.16.M88.n / .MT88.n Rd, [Ra + UR + offset]: n (72-73: 1, 2, 4) matrices; .MT88 (78-79 = 1)
        const u32 count{1u << x.Bits(72, 2)};
        const u32 mode{x.Bits(78, 2)};
        if (count > 4 || mode > 1) {
            Fail("LDSM mode");
        }
        IR::U32 addr{x.Ra() == RZ ? ir.Imm32(0u) : R(x.Ra())};
        if (x.Bit(91) && x.Bits(32, 6) != URZ) {
            addr = ir.IAdd(addr, UR(x.Bits(32, 6)));
        }
        addr = ir.IAdd(addr, ir.Imm32(static_cast<s32>(x.SBits(40, 24))));
        static const bool barrier{!EnvOn("RX_VK_MMA_NO_LDSM_BARRIER")};
        if (barrier) {
            ir.SubgroupBarrier();
        }
        const IR::U32 lane{ir.LaneId()};
        const IR::U32 g{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
        IR::U32 results[4];
        for (u32 m = 0; m < count; ++m) {
            if (mode == 0) {
                const IR::U32 row{Shuffle(ir, addr, ir.IAdd(g, ir.Imm32(8 * m)))};
                results[m] = IR::U32{ir.LoadShared(32, false, ir.IAdd(row, ir.ShiftLeftLogical(t, ir.Imm32(2u))))};
                continue;
            }
            IR::U32 h[2];
            for (u32 j = 0; j < 2; ++j) {
                const IR::U32 row{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(j))};
                const IR::U32 row_addr{Shuffle(ir, addr, ir.IAdd(row, ir.Imm32(8 * m)))};
                h[j] = IR::U32{ir.LoadShared(16, false, ir.IAdd(row_addr, ir.ShiftLeftLogical(g, ir.Imm32(1u))))};
            }
            results[m] = ir.BitwiseOr(h[0], ir.ShiftLeftLogical(h[1], ir.Imm32(16u)));
        }
        for (u32 m = 0; m < count && x.Rd() != RZ; ++m) {
            SetR(x.Rd() + m, results[m]);
        }
        if (barrier) {
            ir.SubgroupBarrier();
        }
        return;
    }
    if (op == 0x237) {
        return Imma();
    }
    // HMMA.16816 / .1688 Rd, Ra, Rb, Rc: D (16 x 8) = A (16 x k) * B (k x 8) + C. Size 75 / 78 (0 m16n8k8, 1 m16n8k16),
    // F32 accumulator and result (76; else packed halves), source type 82-83 (0 f16, 1 bf16, 2 tf32: NAK's OpHmma and the
    // recorded HMMA.16816.F32.BF16 / HMMA.1688.F32.TF32)
    const u32 size{x.Bits(75, 1) | (x.Bits(78, 1) << 1)};
    const bool f32{x.Bit(76)};
    const u32 type{x.Bits(82, 2)};
    if (size > 1 || type == 3 || (type != 0 && !f32) || (type == 2 && size != 0)) {
        Fail("HMMA size or source type");
    }
    // (a register tuple past R254 names RZ or nothing: refused rather than read or written)
    for (const auto [reg, count] : {std::pair{x.Rd(), f32 ? 4u : 2u}, std::pair{x.Ra(), size == 1 || type == 2 ? 4u : 2u},
                                    std::pair{x.Rb(), size == 1 || type == 2 ? 2u : 1u}, std::pair{x.Rc(), f32 ? 4u : 2u}}) {
        if (reg != RZ && reg + count > RZ) {
            Fail("HMMA register tuple past R254");
        }
    }
    static const bool expand{EnvOn("EDEN_NX2_TENSOR")};
    if (size == 1 && !f32 && type == 0 && cooperative_matrix && !expand && env.ShaderStage() == Stage::Compute) {
        const auto r = [&](u32 base, u32 i) { return base == RZ ? ir.Imm32(0u) : R(base + i); };
        const IR::Value a{ir.CompositeConstruct(r(x.Ra(), 0), r(x.Ra(), 1), r(x.Ra(), 2), r(x.Ra(), 3))};
        const IR::Value b{ir.CompositeConstruct(r(x.Rb(), 0), r(x.Rb(), 1))};
        const IR::Value c{ir.CompositeConstruct(r(x.Rc(), 0), r(x.Rc(), 1))};
        const IR::Value d{ir.MatrixMulAddF16(a, b, c)};
        if (x.Rd() != RZ) {
            SetR(x.Rd(), IR::U32{ir.CompositeExtract(d, 0)});
            SetR(x.Rd() + 1, IR::U32{ir.CompositeExtract(d, 1)});
        }
        return;
    }
    HmmaPerLane(size == 1 ? 16u : 8u, f32, type);
}

namespace {

// The tensor core's sum of one block of exact products and the accumulator: each term is truncated toward zero to a
// multiple of 2^(e - 24), e the largest of the products' exponents before normalisation (the operands' exponents
// added: a product of significands in [2, 4) counts one less than its own) and the accumulator's, the truncated terms
// summed exactly, and the sum rounded once to the accumulator's type: a half to nearest even, a float toward zero.
// Found with single-product mma.sync probes on an RTX 4060 (Ada), whose HMMA gave the Orin's results on all 12,288
// recorded f32-accumulator words; the rule gives every recorded word of the five HMMA forms (f16, bf16, tf32 sources,
// f16 and f32 accumulators). Terms are floats here (products of halves, bfloat16s and tf32s are exact in one); their
// sum as an integer number of 2^(e - 24) steps (each below 2^26, nine of them below 2^30). exps: each term's e, biased
IR::F32 TensorBlockSum(IR::IREmitter& ir, const std::vector<IR::F32>& terms, const std::vector<IR::U32>& exps,
                       bool half_result) {
    IR::U32 emax{ir.Imm32(24u)};   // (biased; at least 24, which keeps the scale a normal float)
    IR::U1 special{ir.Imm1(false)};
    for (size_t i = 0; i < terms.size(); ++i) {
        const IR::U32 e{ir.BitFieldExtract(ir.BitCast<IR::U32>(terms[i]), ir.Imm32(23u), ir.Imm32(8u))};
        emax = ir.UMax(emax, exps[i]);
        special = ir.LogicalOr(special, ir.IEqual(e, ir.Imm32(255u)));
    }
    emax = ir.UMin(emax, ir.Imm32(254u));
    // scale 2^(24 - (emax - 127)) and its inverse, as float bits
    const IR::F32 scale{ir.BitCast<IR::F32>(IR::U32{ir.ShiftLeftLogical(ir.ISub(ir.Imm32(278u), emax), ir.Imm32(23u))})};
    const IR::F32 step{ir.BitCast<IR::F32>(IR::U32{ir.ShiftLeftLogical(ir.ISub(emax, ir.Imm32(24u)), ir.Imm32(23u))})};
    IR::U32 sum{ir.Imm32(0u)};
    IR::F32 plain{ir.Imm32(0.0f)};
    for (const IR::F32& t : terms) {
        sum = ir.IAdd(sum, IR::U32{ir.ConvertFToI(32, true, ir.FPMul(t, scale))});
        plain = ir.FPAdd(plain, t);
    }
    const IR::U1 negative{ir.ILessThan(sum, ir.Imm32(0u), true)};
    const IR::U32 m{ir.Select(negative, ir.INeg(sum), sum)};
    const IR::U32 msb{ir.FindUMsb(m)};   // (-1 for a zero sum: then every shift below is 0 or the result 0)
    IR::F32 value;
    if (half_result) {
        // to nearest even on the integer, at the half's last place: 10 bits below the leading one, or 2^-24 for a
        // subnormal half (the sum is m * 2^e, e = emax - 151). Not as a float rounded through a half and back: a
        // driver may remove that round trip (mma_software.h), and then no rounding happens between the blocks
        const IR::U32 e{ir.ISub(emax, ir.Imm32(151u))};
        const IR::U32 normal_shift{ir.ISub(msb, ir.Imm32(10u))};
        const IR::U32 subnormal_shift{ir.ISub(ir.Imm32(static_cast<u32>(-24)), e)};
        IR::U32 shift{ir.SMax(normal_shift, subnormal_shift)};
        shift = ir.SMin(ir.SMax(shift, ir.Imm32(0u)), ir.Imm32(31u));
        const IR::U32 r0{ir.ShiftRightLogical(m, shift)};
        const IR::U32 rem{ir.BitwiseAnd(m, ir.ISub(ir.ShiftLeftLogical(ir.Imm32(1u), shift), ir.Imm32(1u)))};
        const IR::U32 half{ir.ShiftRightLogical(ir.ShiftLeftLogical(ir.Imm32(1u), shift), ir.Imm32(1u))};
        const IR::U1 up{ir.LogicalAnd(ir.INotEqual(shift, ir.Imm32(0u)),
                                      ir.LogicalOr(ir.IGreaterThan(rem, half, false),
                                                   ir.LogicalAnd(ir.IEqual(rem, half),
                                                                 ir.INotEqual(ir.BitwiseAnd(r0, ir.Imm32(1u)), ir.Imm32(0u)))))};
        const IR::U32 r{ir.Select(up, ir.IAdd(r0, ir.Imm32(1u)), r0)};
        // r * 2^(shift + e), shift + e >= -24: exact in a float; 2^16 or more is past the half's range
        const IR::F32 place{ir.BitCast<IR::F32>(IR::U32{ir.ShiftLeftLogical(ir.IAdd(ir.IAdd(shift, e), ir.Imm32(127u)), ir.Imm32(23u))})};
        value = ir.FPMul(IR::F32{ir.ConvertIToF(32, 32, false, r)}, place);
        value = IR::F32{ir.Select(ir.FPGreaterThanEqual(value, ir.Imm32(65536.0f)),
                                  ir.Imm32(std::numeric_limits<f32>::infinity()), value)};
    } else {
        // toward zero at 24 significant bits
        const IR::U32 k{ir.Select(ir.IGreaterThan(msb, ir.Imm32(23u), true), ir.ISub(msb, ir.Imm32(23u)), ir.Imm32(0u))};
        const IR::U32 kept{ir.ShiftLeftLogical(ir.ShiftRightLogical(m, k), k)};
        value = ir.FPMul(IR::F32{ir.ConvertIToF(32, 32, false, kept)}, step);
    }
    value = IR::F32{ir.Select(negative, ir.FPNeg(value), value)};
    // (an infinite or NaN term: the plain float sum, which is infinite or NaN as IEEE says)
    value = IR::F32{ir.Select(special, plain, value)};
    return value;
}

} // Anonymous namespace

// The per-lane form of HMMA: each lane gathers its rows of A and columns of B from the lanes holding them (PTX
// mma.m16n8k16 / .m16n8k8 fragment layouts; tf32's m16n8k8: a0 (g, t), a1 (g + 8, t), a2 (g, t + 4), a3 (g + 8, t + 4),
// b0 (t, g), b1 (t + 4, g)) and sums its four elements by blocks of 8 products (4 for tf32), each block with the
// accumulator in TensorBlockSum: bit for bit the Orin's in every recorded word (per-product FMAs had matched 34 %, 67 %
// and 47 % of the f32 accumulator's words)
void Visitor::HmmaPerLane(u32 k, bool f32, u32 type) {
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 g{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
    const auto gpr = [&](u32 base, u32 i) { return base == RZ ? ir.Imm32(0u) : R(base + i); };
    // a[row][kk], b[col][kk] as floats
    std::vector<IR::F32> a[2], b[2];
    for (u32 i = 0; i < 2; ++i) {
        a[i].resize(k);
        b[i].resize(k);
    }
    if (type == 2) {   // tf32: a word an element, its low 13 bits ignored
        const auto tf32 = [&](const IR::U32& v) { return ir.BitCast<IR::F32>(ir.BitwiseAnd(v, ir.Imm32(0xffffe000u))); };
        for (u32 j = 0; j < 4; ++j) {
            const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(g, ir.Imm32(2u)), ir.Imm32(j))};
            for (u32 reg = 0; reg < 4; ++reg) {
                a[reg & 1][j + 4 * (reg >> 1)] = tf32(Shuffle(ir, gpr(x.Ra(), reg), src));
            }
        }
        for (u32 c = 0; c < 2; ++c) {
            const IR::U32 col{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(c))};
            for (u32 j = 0; j < 4; ++j) {
                const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(col, ir.Imm32(2u)), ir.Imm32(j))};
                for (u32 reg = 0; reg < 2; ++reg) {
                    b[c][j + 4 * reg] = tf32(Shuffle(ir, gpr(x.Rb(), reg), src));
                }
            }
        }
    } else {
        const auto half = [&](const IR::U32& v, u32 h) -> IR::F32 {
            if (type == 1) {   // bfloat16: a float's high half
                return ir.BitCast<IR::F32>(h == 0 ? IR::U32{ir.ShiftLeftLogical(v, ir.Imm32(16u))}
                                                  : IR::U32{ir.BitwiseAnd(v, ir.Imm32(0xffff0000u))});
            }
            return HalfOf(ir, v, h);
        };
        const u32 a_regs{k / 4}, b_regs{k / 8};
        for (u32 j = 0; j < 4; ++j) {   // A rows g, g + 8 from lanes 4g + j (k = 2j, 2j + 1, + 8)
            const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(g, ir.Imm32(2u)), ir.Imm32(j))};
            for (u32 reg = 0; reg < a_regs; ++reg) {
                const IR::U32 v{Shuffle(ir, gpr(x.Ra(), reg), src)};
                const u32 row{reg & 1}, kb{(reg >> 1) * 8 + 2 * j};
                a[row][kb] = half(v, 0);
                a[row][kb + 1] = half(v, 1);
            }
        }
        for (u32 c = 0; c < 2; ++c) {   // B columns 2t, 2t + 1 from lanes 4 col + j
            const IR::U32 col{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(c))};
            for (u32 j = 0; j < 4; ++j) {
                const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(col, ir.Imm32(2u)), ir.Imm32(j))};
                for (u32 reg = 0; reg < b_regs; ++reg) {
                    const IR::U32 v{Shuffle(ir, gpr(x.Rb(), reg), src)};
                    const u32 kb{reg * 8 + 2 * j};
                    b[c][kb] = half(v, 0);
                    b[c][kb + 1] = half(v, 1);
                }
            }
        }
    }
    const u32 block{type == 2 ? 4u : 8u};
    const IR::FpControl exact{.no_contraction = true};
    IR::F32 acc[4];
    for (u32 i = 0; i < 4; ++i) {
        const u32 row{i >> 1}, c{i & 1};
        acc[i] = f32 ? ir.BitCast<IR::F32>(gpr(x.Rc(), i)) : HalfOf(ir, gpr(x.Rc(), row), c);
        for (u32 k0 = 0; k0 < k; k0 += block) {
            std::vector<IR::F32> terms;
            std::vector<IR::U32> exps;
            const auto field = [&](const IR::F32& v) {
                return ir.BitFieldExtract(ir.BitCast<IR::U32>(v), ir.Imm32(23u), ir.Imm32(8u));
            };
            for (u32 kk = k0; kk < k0 + block; ++kk) {
                const IR::F32 p{ir.FPMul(a[row][kk], b[c][kk], exact)};
                terms.push_back(p);
                // (the exponent fields added less the bias, at most 254; a zero product none)
                const IR::U32 sum{ir.SMin(ir.ISub(ir.IAdd(field(a[row][kk]), field(b[c][kk])), ir.Imm32(127u)), ir.Imm32(254u))};
                exps.push_back(IR::U32{ir.Select(ir.FPEqual(p, ir.Imm32(0.0f)), ir.Imm32(0u), ir.SMax(sum, ir.Imm32(0u)))});
            }
            terms.push_back(acc[i]);
            exps.push_back(field(acc[i]));
            acc[i] = TensorBlockSum(ir, terms, exps, !f32);
        }
    }
    if (x.Rd() == RZ) {
        return;
    }
    if (f32) {
        for (u32 i = 0; i < 4; ++i) SetRF(x.Rd() + i, acc[i]);
    } else {
        for (u32 row = 0; row < 2; ++row) {
            SetR(x.Rd() + row, ir.PackHalf2x16(ir.CompositeConstruct(acc[row * 2], acc[row * 2 + 1])));
        }
    }
}

// IMMA.16832 / .8816 / .16816 Rd, Ra.ROW, Rb.COL, Rc: D (s32) = A * B + C on 8-bit integers, per lane (PTX
// mma.m16n8k32 .s8 / .u8: a lane's A word r holds row g (+ 8 for odd r) at k = 4t .. 4t + 3 (+ 16 for r >= 2), its B
// word r column g at k = 4t .. 4t + 3 (+ 16 r)). Size 75 | 85-86 << 1 (NAK's ImmaSize: 4 m16n8k16, 5 m16n8k32), A
// signed 76, B signed 78, .SAT 82, 4-bit sources 83 / 84 (refused). The sum wraps, .SAT clamps it
void Visitor::Imma() {
    const u32 size{x.Bits(75, 1) | (x.Bits(85, 2) << 1)};
    if ((size != 4 && size != 5) || x.Bit(83) || x.Bit(84) || !x.Bit(74)) {
        Fail("IMMA shape or source type");
    }
    const u32 k{size == 5 ? 32u : 16u};
    const bool a_signed{x.Bit(76)}, b_signed{x.Bit(78)}, sat{x.Bit(82)};
    const IR::U32 lane{ir.LaneId()};
    const IR::U32 g{ir.ShiftRightLogical(lane, ir.Imm32(2u))}, t{ir.BitwiseAnd(lane, ir.Imm32(3u))};
    const auto gpr = [&](u32 base, u32 i) { return base == RZ ? ir.Imm32(0u) : R(base + i); };
    const u32 a_regs{k / 8}, b_regs{k / 16};
    std::vector<IR::U32> a[2], b[2];
    for (u32 i = 0; i < 2; ++i) {
        a[i].resize(k);
        b[i].resize(k);
    }
    const auto byte = [&](const IR::U32& v, u32 n, bool is_signed) {
        return ir.BitFieldExtract(v, ir.Imm32(8 * n), ir.Imm32(8u), is_signed);
    };
    for (u32 j = 0; j < 4; ++j) {
        const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(g, ir.Imm32(2u)), ir.Imm32(j))};
        for (u32 reg = 0; reg < a_regs; ++reg) {
            const IR::U32 v{Shuffle(ir, gpr(x.Ra(), reg), src)};
            for (u32 n = 0; n < 4; ++n) a[reg & 1][4 * j + 16 * (reg >> 1) + n] = byte(v, n, a_signed);
        }
    }
    for (u32 c = 0; c < 2; ++c) {
        const IR::U32 col{ir.IAdd(ir.ShiftLeftLogical(t, ir.Imm32(1u)), ir.Imm32(c))};
        for (u32 j = 0; j < 4; ++j) {
            const IR::U32 src{ir.IAdd(ir.ShiftLeftLogical(col, ir.Imm32(2u)), ir.Imm32(j))};
            for (u32 reg = 0; reg < b_regs; ++reg) {
                const IR::U32 v{Shuffle(ir, gpr(x.Rb(), reg), src)};
                for (u32 n = 0; n < 4; ++n) b[c][4 * j + 16 * reg + n] = byte(v, n, b_signed);
            }
        }
    }
    if (x.Rd() == RZ) {
        return;
    }
    IR::U32 d[4];
    for (u32 i = 0; i < 4; ++i) {
        const u32 row{i >> 1}, c{i & 1};
        IR::U32 dot{ir.Imm32(0u)};
        for (u32 kk = 0; kk < k; ++kk) {
            dot = ir.IAdd(dot, ir.IMul(a[row][kk], b[c][kk]));
        }
        const IR::U32 acc{gpr(x.Rc(), i)};
        IR::U32 sum{ir.IAdd(acc, dot)};
        if (sat) {   // (the dot product fits in 32 bits; the addition's signed overflow clamps)
            const IR::U1 overflow{ir.ILessThan(ir.BitwiseAnd(ir.BitwiseNot(ir.BitwiseXor(acc, dot)), ir.BitwiseXor(acc, sum)),
                                               ir.Imm32(0u), true)};
            const IR::U32 limit{ir.Select(ir.ILessThan(acc, ir.Imm32(0u), true), ir.Imm32(0x80000000u), ir.Imm32(0x7fffffffu))};
            sum = IR::U32{ir.Select(overflow, limit, sum)};
        }
        d[i] = sum;
    }
    for (u32 i = 0; i < 4; ++i) SetR(x.Rd() + i, d[i]);
}

} // namespace Shader::Ampere
