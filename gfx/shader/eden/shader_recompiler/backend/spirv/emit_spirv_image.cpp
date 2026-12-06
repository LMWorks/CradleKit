// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <boost/container/static_vector.hpp>

#include "common/settings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/mma_layout.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/frontend/ir/modifiers.h"

namespace Shader::Backend::SPIRV {
namespace {

enum class NonUniformKind {
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
};

[[nodiscard]] bool IsNonUniformSupported(const Profile& profile, NonUniformKind kind) noexcept {
    switch (kind) {
    case NonUniformKind::SampledImage:
        return profile.support_sampled_image_array_nonuniform_indexing;
    case NonUniformKind::StorageImage:
        return profile.support_storage_image_array_nonuniform_indexing;
    case NonUniformKind::UniformTexelBuffer:
        return profile.support_uniform_texel_buffer_array_nonuniform_indexing;
    case NonUniformKind::StorageTexelBuffer:
        return profile.support_storage_texel_buffer_array_nonuniform_indexing;
    }
    return false;
}

void DecorateNonUniform(EmitContext& ctx, Id object) {
    if (ctx.non_uniform_ids.contains(object.value)) {
        return;
    }
    ctx.Decorate(object, spv::Decoration::NonUniform);
    ctx.non_uniform_ids.insert(object.value);
}

[[nodiscard]] bool MarkNonUniform(EmitContext& ctx, Id idx, const IR::Value& index,
                                  NonUniformKind kind) {
    if (index.IsImmediate() || !IsNonUniformSupported(ctx.profile, kind)) {
        return false;
    }
    DecorateNonUniform(ctx, idx);
    switch (kind) {
    case NonUniformKind::SampledImage:
        ctx.uses_nonuniform_sampled_image = true;
        break;
    case NonUniformKind::StorageImage:
        ctx.uses_nonuniform_storage_image = true;
        break;
    case NonUniformKind::UniformTexelBuffer:
        ctx.uses_nonuniform_uniform_texel_buffer = true;
        break;
    case NonUniformKind::StorageTexelBuffer:
        ctx.uses_nonuniform_storage_texel_buffer = true;
        break;
    }
    return true;
}

class ImageOperands {
public:
    [[maybe_unused]] static constexpr bool ImageSampleOffsetAllowed = false;
    [[maybe_unused]] static constexpr bool ImageGatherOffsetAllowed = true;
    [[maybe_unused]] static constexpr bool ImageFetchOffsetAllowed = false;
    [[maybe_unused]] static constexpr bool ImageGradientOffsetAllowed = false;

    explicit ImageOperands(EmitContext& ctx, bool has_bias, bool has_lod, bool has_lod_clamp,
                           Id lod, const IR::Value& offset) {
        if (has_bias) {
            const Id bias{has_lod_clamp ? ctx.OpCompositeExtract(ctx.F32[1], lod, 0) : lod};
            Add(spv::ImageOperandsMask::Bias, bias);
        }
        if (has_lod) {
            const Id lod_value{has_lod_clamp ? ctx.OpCompositeExtract(ctx.F32[1], lod, 0) : lod};
            Add(spv::ImageOperandsMask::Lod, lod_value);
        }
        AddOffset(ctx, offset, ImageSampleOffsetAllowed);
        if (has_lod_clamp) {
            const Id lod_clamp{has_bias ? ctx.OpCompositeExtract(ctx.F32[1], lod, 1) : lod};
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }

    explicit ImageOperands(EmitContext& ctx, const IR::Value& offset, const IR::Value& offset2) {
        if (offset2.IsEmpty()) {
            AddOffset(ctx, offset, ImageGatherOffsetAllowed);
            return;
        }
        const std::array values{offset.InstRecursive(), offset2.InstRecursive()};
        if (!values[0]->AreAllArgsImmediates() || !values[1]->AreAllArgsImmediates()) {
            LOG_WARNING(Shader_SPIRV, "Not all arguments in PTP are immediate, ignoring");
            return;
        }
        const IR::Opcode opcode{values[0]->GetOpcode()};
        if (opcode != values[1]->GetOpcode() || opcode != IR::Opcode::CompositeConstructU32x4) {
            throw LogicError("Invalid PTP arguments");
        }
        auto read{[&](unsigned int a, unsigned int b) { return static_cast<s32>(values[a]->Arg(b).U32()); }};

        const Id offsets{ctx.ConstantComposite(
            ctx.TypeArray(ctx.S32[2], ctx.Const(4U)), ctx.SConst(read(0, 0), read(0, 1)),
            ctx.SConst(read(0, 2), read(0, 3)), ctx.SConst(read(1, 0), read(1, 1)),
            ctx.SConst(read(1, 2), read(1, 3)))};
        Add(spv::ImageOperandsMask::ConstOffsets, offsets);
    }

    explicit ImageOperands(Id lod, Id ms) {
        if (Sirit::ValidId(lod)) {
            Add(spv::ImageOperandsMask::Lod, lod);
        }
        if (Sirit::ValidId(ms)) {
            Add(spv::ImageOperandsMask::Sample, ms);
        }
    }

    explicit ImageOperands(EmitContext& ctx, bool has_lod_clamp, Id derivatives,
                           u32 num_derivatives, const IR::Value& offset, Id lod_clamp) {
        if (!Sirit::ValidId(derivatives)) {
            throw LogicError("Derivatives must be present");
        }
        boost::container::static_vector<Id, 3> deriv_x_accum;
        boost::container::static_vector<Id, 3> deriv_y_accum;
        for (u32 i = 0; i < num_derivatives; ++i) {
            deriv_x_accum.push_back(ctx.OpCompositeExtract(ctx.F32[1], derivatives, i * 2));
            deriv_y_accum.push_back(ctx.OpCompositeExtract(ctx.F32[1], derivatives, i * 2 + 1));
        }
        const Id derivatives_X{ctx.OpCompositeConstruct(
            ctx.F32[num_derivatives], std::span{deriv_x_accum.data(), deriv_x_accum.size()})};
        const Id derivatives_Y{ctx.OpCompositeConstruct(
            ctx.F32[num_derivatives], std::span{deriv_y_accum.data(), deriv_y_accum.size()})};
        Add(spv::ImageOperandsMask::Grad, derivatives_X, derivatives_Y);
        AddOffset(ctx, offset, ImageGradientOffsetAllowed);
        if (has_lod_clamp) {
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }

    explicit ImageOperands(EmitContext& ctx, bool has_lod_clamp, Id derivatives_1, Id derivatives_2,
                           const IR::Value& offset, Id lod_clamp) {
        if (!Sirit::ValidId(derivatives_1) || !Sirit::ValidId(derivatives_2)) {
            throw LogicError("Derivatives must be present");
        }
        boost::container::static_vector<Id, 3> deriv_1_accum{
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 0),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 2),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_2, 0),
        };
        boost::container::static_vector<Id, 3> deriv_2_accum{
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 1),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_1, 3),
            ctx.OpCompositeExtract(ctx.F32[1], derivatives_2, 1),
        };
        const Id derivatives_id1{ctx.OpCompositeConstruct(
            ctx.F32[3], std::span{deriv_1_accum.data(), deriv_1_accum.size()})};
        const Id derivatives_id2{ctx.OpCompositeConstruct(
            ctx.F32[3], std::span{deriv_2_accum.data(), deriv_2_accum.size()})};
        Add(spv::ImageOperandsMask::Grad, derivatives_id1, derivatives_id2);
        AddOffset(ctx, offset, ImageGradientOffsetAllowed);
        if (has_lod_clamp) {
            Add(spv::ImageOperandsMask::MinLod, lod_clamp);
        }
    }

    std::span<const Id> Span() const noexcept {
        return std::span{operands.data(), operands.size()};
    }

    std::optional<spv::ImageOperandsMask> MaskOptional() const noexcept {
        return mask != spv::ImageOperandsMask{} ? std::make_optional(mask) : std::nullopt;
    }

    spv::ImageOperandsMask Mask() const noexcept {
        return mask;
    }

private:
    void AddOffset(EmitContext& ctx, const IR::Value& offset, bool runtime_offset_allowed) {
        if (offset.IsEmpty()) {
            return;
        }
        if (offset.IsImmediate()) {
            Add(spv::ImageOperandsMask::ConstOffset, ctx.SConst(static_cast<s32>(offset.U32())));
            return;
        }
        IR::Inst* const inst{offset.InstRecursive()};
        if (inst->AreAllArgsImmediates()) {
            switch (inst->GetOpcode()) {
            case IR::Opcode::CompositeConstructU32x2:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.SConst(static_cast<s32>(inst->Arg(0).U32()),
                               static_cast<s32>(inst->Arg(1).U32())));
                return;
            case IR::Opcode::CompositeConstructU32x3:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.SConst(static_cast<s32>(inst->Arg(0).U32()),
                               static_cast<s32>(inst->Arg(1).U32()),
                               static_cast<s32>(inst->Arg(2).U32())));
                return;
            case IR::Opcode::CompositeConstructU32x4:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.SConst(static_cast<s32>(inst->Arg(0).U32()),
                               static_cast<s32>(inst->Arg(1).U32()),
                               static_cast<s32>(inst->Arg(2).U32()),
                               static_cast<s32>(inst->Arg(3).U32())));
                return;
            default:
                break;
            }
        }
        if (runtime_offset_allowed) {
            Add(spv::ImageOperandsMask::Offset, ctx.Def(offset));
        }
    }

    void Add(spv::ImageOperandsMask new_mask, Id value) {
        mask = static_cast<spv::ImageOperandsMask>(static_cast<unsigned>(mask) |
                                                   static_cast<unsigned>(new_mask));
        operands.push_back(value);
    }

    void Add(spv::ImageOperandsMask new_mask, Id value_1, Id value_2) {
        mask = static_cast<spv::ImageOperandsMask>(static_cast<unsigned>(mask) |
                                                   static_cast<unsigned>(new_mask));
        operands.push_back(value_1);
        operands.push_back(value_2);
    }

    boost::container::static_vector<Id, 4> operands;
    spv::ImageOperandsMask mask{};
};

// (cradlekit) descriptor pools (Profile::texture_pools): element id of a pool's runtime array, id the handle's texture
// id (low 20 bits) or, sampler, its sampler id (the next 12). Nonuniform: the handle may differ between invocations
Id PoolElement(EmitContext& ctx, Id array, Id pointer_type, Id type, const IR::Value& handle, bool sampler,
               NonUniformKind kind) {
    const Id h{handle.IsImmediate() ? ctx.Const(handle.U32()) : ctx.Def(handle)};
    const Id id{sampler ? ctx.OpShiftRightLogical(ctx.U32[1], h, ctx.Const(20U))
                        : ctx.CheckedPoolIndex(ctx.OpBitwiseAnd(ctx.U32[1], h, ctx.Const(0xfffffU)))};
    const bool non_uniform{MarkNonUniform(ctx, id, handle, kind)};
    const Id pointer{ctx.OpAccessChain(pointer_type, array, id)};
    const Id object{ctx.OpLoad(type, pointer)};
    if (non_uniform) {
        DecorateNonUniform(ctx, pointer);
        DecorateNonUniform(ctx, object);
    }
    return object;
}

Id Texture(EmitContext& ctx, IR::TextureInstInfo info, [[maybe_unused]] const IR::Value& index) {
    const TextureDefinition& def{ctx.textures.at(info.descriptor_index)};
    if (def.pooled) {
        const Id image{PoolElement(ctx, def.id, def.pointer_type, def.image_type, index, false,
                                   NonUniformKind::SampledImage)};
        const Id sampler{PoolElement(ctx, ctx.pool_samplers, ctx.pool_sampler_pointer, ctx.pool_sampler_type, index,
                                     true, NonUniformKind::SampledImage)};
        const Id sampled{ctx.OpSampledImage(def.sampled_type, image, sampler)};
        if (!index.IsImmediate() && IsNonUniformSupported(ctx.profile, NonUniformKind::SampledImage)) {
            DecorateNonUniform(ctx, sampled);
        }
        return sampled;
    }
    if (def.count > 1) {
        auto const idx = index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
        const bool non_uniform{MarkNonUniform(ctx, idx, index, NonUniformKind::SampledImage)};
        const Id pointer{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
        const Id object{ctx.OpLoad(def.sampled_type, pointer)};
        if (non_uniform) {
            DecorateNonUniform(ctx, pointer);
            DecorateNonUniform(ctx, object);
        }
        return object;
    } else {
        return ctx.OpLoad(def.sampled_type, def.id);
    }
}

Id TextureImage(EmitContext& ctx, IR::TextureInstInfo info, const IR::Value& index) {
    if (info.type == TextureType::Buffer) {
        const TextureBufferDefinition& def{ctx.texture_buffers.at(info.descriptor_index)};
        if (def.pooled) {
            return PoolElement(ctx, def.id, def.pointer_type, def.image_type, index, false,
                               NonUniformKind::UniformTexelBuffer);
        }
        if (def.count > 1) {
            const Id idx{index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index)};
            const bool non_uniform{
                MarkNonUniform(ctx, idx, index, NonUniformKind::UniformTexelBuffer)};
            const Id ptr{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
            const Id object{ctx.OpLoad(def.image_type, ptr)};
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, object);
            }
            return object;
        }
        return ctx.OpLoad(def.image_type, def.id);
    } else {
        const TextureDefinition& def{ctx.textures.at(info.descriptor_index)};
        if (def.pooled) {
            return PoolElement(ctx, def.id, def.pointer_type, def.image_type, index, false,
                               NonUniformKind::SampledImage);
        }
        if (def.count > 1) {
            auto const idx = index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
            const bool non_uniform{MarkNonUniform(ctx, idx, index, NonUniformKind::SampledImage)};
            const Id ptr = ctx.OpAccessChain(def.pointer_type, def.id, idx);
            const Id object = ctx.OpLoad(def.sampled_type, ptr);
            const Id image = ctx.OpImage(def.image_type, object);
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, object);
                DecorateNonUniform(ctx, image);
            }
            return image;
        }
        return ctx.OpImage(def.image_type, ctx.OpLoad(def.sampled_type, def.id));
    }
}

std::pair<Id, bool> Image(EmitContext& ctx, const IR::Value& index, IR::TextureInstInfo info) {
    if (info.type == TextureType::Buffer) {
        const ImageBufferDefinition def{ctx.image_buffers.at(info.descriptor_index)};
        if (def.pooled) {
            return {PoolElement(ctx, def.id, def.pointer_type, def.image_type, index, false,
                                NonUniformKind::StorageTexelBuffer),
                    def.is_integer};
        }
        if (def.count > 1) {
            const Id idx{index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index)};
            const bool non_uniform{
                MarkNonUniform(ctx, idx, index, NonUniformKind::StorageTexelBuffer)};
            const Id ptr{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
            const Id image{ctx.OpLoad(def.image_type, ptr)};
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, image);
            }
            return {image, def.is_integer};
        }
        return {ctx.OpLoad(def.image_type, def.id), def.is_integer};
    } else {
        const ImageDefinition def{ctx.images.at(info.descriptor_index)};
        if (def.pooled) {
            return {PoolElement(ctx, def.id, def.pointer_type, def.image_type, index, false,
                                NonUniformKind::StorageImage),
                    def.is_integer};
        }
        if (def.count > 1) {
            const Id idx{index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index)};
            const bool non_uniform{MarkNonUniform(ctx, idx, index, NonUniformKind::StorageImage)};
            const Id ptr{ctx.OpAccessChain(def.pointer_type, def.id, idx)};
            const Id image{ctx.OpLoad(def.image_type, ptr)};
            if (non_uniform) {
                DecorateNonUniform(ctx, ptr);
                DecorateNonUniform(ctx, image);
            }
            return {image, def.is_integer};
        }
        return {ctx.OpLoad(def.image_type, def.id), def.is_integer};
    }
}

bool IsTextureMsaa(EmitContext& ctx, const IR::TextureInstInfo& info) {
    if (info.type == TextureType::Buffer) {
        return false;
    }
    return ctx.textures.at(info.descriptor_index).is_multisample;
}

bool IsTextureInteger(EmitContext& ctx, const IR::TextureInstInfo& info) {
    if (info.type == TextureType::Buffer) {
        return false;
    }
    return ctx.textures.at(info.descriptor_index).is_integer;
}

Id Decorate(EmitContext& ctx, IR::Inst* inst, Id sample) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (info.relaxed_precision != 0) {
        ctx.Decorate(sample, spv::Decoration::RelaxedPrecision);
    }
    return sample;
}

template <typename MethodPtrType, typename... Args>
Id Emit(MethodPtrType sparse_ptr, MethodPtrType non_sparse_ptr, EmitContext& ctx, IR::Inst* inst,
        Id result_type, Args&&... args) {
    IR::Inst* const sparse{inst->GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp)};
    if (!sparse) {
        return Decorate(ctx, inst, (ctx.*non_sparse_ptr)(result_type, std::forward<Args>(args)...));
    }
    const Id struct_type{ctx.TypeStruct(ctx.U32[1], result_type)};
    const Id sample{(ctx.*sparse_ptr)(struct_type, std::forward<Args>(args)...)};
    const Id resident_code{ctx.OpCompositeExtract(ctx.U32[1], sample, 0U)};
    sparse->SetDefinition(ctx.OpImageSparseTexelsResident(ctx.U1, resident_code));
    sparse->Invalidate();
    Decorate(ctx, inst, sample);
    return ctx.OpCompositeExtract(result_type, sample, 1U);
}

bool GatherOffsetInRange(const Profile& profile, s32 v) {
    return v >= profile.min_gather_offset && v <= profile.max_gather_offset;
}

bool GatherSupportsCoordShift(const IR::TextureInstInfo& info) {
    return info.type == TextureType::Color2D || info.type == TextureType::ColorArray2D ||
           info.type == TextureType::Color2DRect;
}

// (cradlekit) Base texture size as F32[2] for shifting normalized gather coordinates by offset / size
// (for devices whose gather offset range is narrower than Ampere's -32..31, e.g. Metal's -8..7:
// nxnative shaders.md, "Runtime per-texel gathers wrap wide offsets on Metal").
Id GatherSizeF32(EmitContext& ctx, const IR::TextureInstInfo& info, Id image) {
    switch (info.type) {
    case TextureType::Color2D: {
        const Id sz{ctx.OpImageQuerySizeLod(ctx.U32[2], image, ctx.u32_zero_value)};
        return ctx.OpConvertUToF(ctx.F32[2], sz);
    }
    case TextureType::ColorArray2D: {
        const Id sz{ctx.OpImageQuerySizeLod(ctx.U32[3], image, ctx.u32_zero_value)};
        const Id sz2{ctx.OpVectorShuffle(ctx.U32[2], sz, sz, 0, 1)};
        return ctx.OpConvertUToF(ctx.F32[2], sz2);
    }
    case TextureType::Color2DRect:
        return ctx.ConstantComposite(ctx.F32[2], ctx.Const(1.0f), ctx.Const(1.0f));
    default:
        return Id{};
    }
}

Id ShiftGatherCoords(EmitContext& ctx, const IR::TextureInstInfo& info, Id coords, Id size_f,
                     Id offset_s32) {
    const Id delta{ctx.OpFDiv(ctx.F32[2], ctx.OpConvertSToF(ctx.F32[2], offset_s32), size_f)};
    if (info.type == TextureType::ColorArray2D) {
        const Id uv{ctx.OpVectorShuffle(ctx.F32[2], coords, coords, 0, 1)};
        const Id moved{ctx.OpFAdd(ctx.F32[2], uv, delta)};
        return ctx.OpCompositeConstruct(ctx.F32[3], ctx.OpCompositeExtract(ctx.F32[1], moved, 0),
                                        ctx.OpCompositeExtract(ctx.F32[1], moved, 1),
                                        ctx.OpCompositeExtract(ctx.F32[1], coords, 2));
    }
    return ctx.OpFAdd(ctx.F32[2], coords, delta);
}

// True when a per-tap gather (PTP) must be lowered to four per-tap gathers: either its offsets are
// not constant (ConstOffsets requires constants), or a constant offset exceeds the device's range.
bool NeedsPerTapGather(const Profile& profile, IR::Inst* inst, const IR::Value& offset,
                       const IR::Value& offset2) {
    if (offset2.IsEmpty() || offset.IsEmpty() ||
        inst->GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp)) {
        return false;
    }
    const auto constant{[](const IR::Value& value) {
        return value.IsImmediate() || value.InstRecursive()->AreAllArgsImmediates();
    }};
    if (!constant(offset) || !constant(offset2)) {
        return true;
    }
    const std::array values{offset.InstRecursive(), offset2.InstRecursive()};
    if (values[0]->GetOpcode() != IR::Opcode::CompositeConstructU32x4 ||
        values[1]->GetOpcode() != IR::Opcode::CompositeConstructU32x4) {
        return false;
    }
    for (const IR::Inst* v : values) {
        for (u32 i = 0; i < 4; ++i) {
            if (!GatherOffsetInRange(profile, static_cast<s32>(v->Arg(i).U32()))) {
                return true;
            }
        }
    }
    return false;
}

// Per-tap offsets (runtime, or constant outside the device's gather offset range): one gather per
// tap, keeping the i0,j0 texel (w) of each footprint, which is the texel a per-tap gather returns.
template <typename GatherFn>
Id GatherPerTap(EmitContext& ctx, bool is_integer, Id result_type, const IR::Value& offset,
                const IR::Value& offset2, GatherFn&& gather) {
    const std::array vals{offset, offset2};
    const Id component_type{is_integer ? ctx.U32[1] : ctx.F32[1]};
    std::array<Id, 4> texels;
    for (u32 tap = 0; tap < 4; ++tap) {
        const IR::Value& src{vals[tap / 2]};
        const u32 first{(tap % 2) * 2};
        Id tap_offset;
        IR::Inst* const src_inst{src.IsImmediate() ? nullptr : src.InstRecursive()};
        if (src_inst && src_inst->AreAllArgsImmediates() &&
            src_inst->GetOpcode() == IR::Opcode::CompositeConstructU32x4) {
            tap_offset = ctx.SConst(static_cast<s32>(src_inst->Arg(first).U32()),
                                    static_cast<s32>(src_inst->Arg(first + 1).U32()));
        } else {
            const Id vector{ctx.Def(src)};
            const Id x{ctx.OpBitcast(ctx.S32[1], ctx.OpCompositeExtract(ctx.U32[1], vector, first))};
            const Id y{ctx.OpBitcast(ctx.S32[1], ctx.OpCompositeExtract(ctx.U32[1], vector, first + 1))};
            tap_offset = ctx.OpCompositeConstruct(ctx.S32[2], x, y);
        }
        texels[tap] = ctx.OpCompositeExtract(component_type, gather(tap_offset), 3U);
    }
    return ctx.OpCompositeConstruct(result_type, std::span<const Id>{texels.data(), texels.size()});
}

// (cradlekit) Lower a single gather offset (AOFFI) to a coordinate shift when the offset is outside
// the device's gather offset range, or runtime on a device narrower than Ampere's -32..31.
bool LowerSingleGatherOffset(EmitContext& ctx, const IR::TextureInstInfo& info,
                             const IR::Value& index, Id& coords, const IR::Value& offset) {
    if (offset.IsEmpty() || !GatherSupportsCoordShift(info)) {
        return false;
    }
    const bool narrow{ctx.profile.min_gather_offset > -32 || ctx.profile.max_gather_offset < 31};
    IR::Inst* const inst{offset.IsImmediate() ? nullptr : offset.InstRecursive()};
    if (inst && inst->AreAllArgsImmediates() &&
        inst->GetOpcode() == IR::Opcode::CompositeConstructU32x2) {
        const s32 ox{static_cast<s32>(inst->Arg(0).U32())};
        const s32 oy{static_cast<s32>(inst->Arg(1).U32())};
        if (GatherOffsetInRange(ctx.profile, ox) && GatherOffsetInRange(ctx.profile, oy)) {
            return false;
        }
        const Id size_f{GatherSizeF32(ctx, info, TextureImage(ctx, info, index))};
        coords = ShiftGatherCoords(ctx, info, coords, size_f, ctx.SConst(ox, oy));
        return true;
    }
    if (!narrow) {
        return false;
    }
    const Id size_f{GatherSizeF32(ctx, info, TextureImage(ctx, info, index))};
    const Id off_s32{ctx.OpBitcast(ctx.S32[2], ctx.Def(offset))};
    coords = ShiftGatherCoords(ctx, info, coords, size_f, off_s32);
    return true;
}

Id IsScaled(EmitContext& ctx, const IR::Value& index, Id member_index, u32 base_index) {
    const Id push_constant_u32{ctx.TypePointer(spv::StorageClass::PushConstant, ctx.U32[1])};
    Id bit{};
    if (index.IsImmediate()) {
        // Use BitwiseAnd instead of BitfieldExtract for better codegen on Nvidia OpenGL.
        // LOP32I.NZ is used to set the predicate rather than BFE+ISETP.
        const u32 index_value{index.U32() + base_index};
        const Id word_index{ctx.Const(index_value / 32)};
        const Id bit_index_mask{ctx.Const(1u << (index_value % 32))};
        const Id pointer{ctx.OpAccessChain(push_constant_u32, ctx.rescaling_push_constants,
                                           member_index, word_index)};
        const Id word{ctx.OpLoad(ctx.U32[1], pointer)};
        bit = ctx.OpBitwiseAnd(ctx.U32[1], word, bit_index_mask);
    } else {
        Id index_value{ctx.Def(index)};
        if (base_index != 0) {
            index_value = ctx.OpIAdd(ctx.U32[1], index_value, ctx.Const(base_index));
        }
        const Id word_index{ctx.OpShiftRightLogical(ctx.U32[1], index_value, ctx.Const(5u))};
        const Id bit_index{ctx.OpBitwiseAnd(ctx.U32[1], index_value, ctx.Const(31u))};
        const Id pointer{ctx.OpAccessChain(push_constant_u32, ctx.rescaling_push_constants,
                                           member_index, word_index)};
        const Id word{ctx.OpLoad(ctx.U32[1], pointer)};
        const Id bit_index_mask{ctx.OpShiftLeftLogical(ctx.U32[1], ctx.Const(1u), bit_index)};
        bit = ctx.OpBitwiseAnd(ctx.U32[1], word, bit_index_mask);
    }
    return ctx.OpINotEqual(ctx.U1, bit, ctx.u32_zero_value);
}

Id BitTest(EmitContext& ctx, Id mask, Id bit) {
    const Id shifted{ctx.OpShiftRightLogical(ctx.U32[1], mask, bit)};
    const Id bit_value{ctx.OpBitwiseAnd(ctx.U32[1], shifted, ctx.Const(1u))};
    return ctx.OpINotEqual(ctx.U1, bit_value, ctx.u32_zero_value);
}

Id ImageGatherSubpixelOffset(EmitContext& ctx, const IR::TextureInstInfo& info, Id texture,
                             Id coords) {
    // Apply a subpixel offset of 1/512 the texel size of the texture to ensure same rounding on
    // AMD hardware as on Maxwell or other Nvidia architectures.
    const auto calculate_coords{[&](size_t dim) {
        const Id nudge{ctx.Const(0x1p-9f)};
        const Id image_size{ctx.OpImageQuerySizeLod(ctx.U32[dim], texture, ctx.u32_zero_value)};
        Id offset{dim == 2 ? ctx.ConstantComposite(ctx.F32[dim], nudge, nudge)
                           : ctx.ConstantComposite(ctx.F32[dim], nudge, nudge, ctx.f32_zero_value)};
        offset = ctx.OpFDiv(ctx.F32[dim], offset, ctx.OpConvertUToF(ctx.F32[dim], image_size));
        return ctx.OpFAdd(ctx.F32[dim], coords, offset);
    }};
    switch (info.type) {
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        return calculate_coords(2);
    case TextureType::ColorArray2D:
        return calculate_coords(3);
    default:
        // (longshot) a cube's coordinates are a direction: no texel to nudge by, and its size query has two components, not
        // three (the cube case here made invalid SPIR-V: OpImageQuerySizeLod's result of three components on a cube)
        return coords;
    }
}

void AddOffsetToCoordinates(EmitContext& ctx, const IR::TextureInstInfo& info, Id& coords,
                            Id offset) {
    if (!Sirit::ValidId(offset)) {
        return;
    }

    Id result_type{};
    switch (info.type) {
    case TextureType::Buffer:
    case TextureType::Color1D: {
        result_type = ctx.U32[1];
        break;
    }
    case TextureType::ColorArray1D:
        offset = ctx.OpCompositeConstruct(ctx.U32[2], offset, ctx.u32_zero_value);
        [[fallthrough]];
    case TextureType::Color2D:
    case TextureType::Color2DRect: {
        result_type = ctx.U32[2];
        break;
    }
    case TextureType::ColorArray2D:
        offset = ctx.OpCompositeConstruct(ctx.U32[3], ctx.OpCompositeExtract(ctx.U32[1], offset, 0),
                                          ctx.OpCompositeExtract(ctx.U32[1], offset, 1),
                                          ctx.u32_zero_value);
        [[fallthrough]];
    case TextureType::Color3D: {
        result_type = ctx.U32[3];
        break;
    }
    case TextureType::ColorCube:
    case TextureType::ColorArrayCube:
        return;
    }
    coords = ctx.OpIAdd(result_type, coords, offset);
}
// (longshot, mma_layout.h fetch_bounds) Whether a texel fetch of image at coords (with its level, or its sample, when it has one)
// is inside the image, as U1; coords, lod and sample are made ones that are (a coordinate out of range 0, a level or sample past
// the last 0), so that the fetch itself never leaves the image, and the caller answers zero for it. NVIDIA's GPUs answer an
// out-of-bounds fetch with zero (measured on an RTX 3090 with robustness off: every texture type, past each edge, past the last
// level and the last sample; the alpha of a format without one is 1 there, as in range, and 0 here: the translation does not
// know the format). Vulkan leaves such a fetch undefined without robustImageAccess, and on AMD the ground fog's depth reads at
// points projected off screen took the other branch: a pale box at the screen's edges (found by Ocarina of Lain's author on
// an RX 9070). Id{}: a type left as it was: a texel buffer while robustBufferAccess2 is on (on by default: the Robust buffers
// row), which answers its out-of-bounds reads with zero already (fetch_bounds_buffers), and the cube types, which no fetch reads
Id FetchInBounds(EmitContext& ctx, const IR::TextureInstInfo& info, Id image, Id& coords, Id& lod, Id& sample) {
    u32 dims{};
    switch (info.type) {
    case TextureType::Buffer:
        if (!fetch_bounds_buffers) {
            return Id{};
        }
        dims = 1;
        break;
    case TextureType::Color1D:
        dims = 1;
        break;
    case TextureType::ColorArray1D:
    case TextureType::Color2D:
    case TextureType::Color2DRect:
        dims = 2;
        break;
    case TextureType::ColorArray2D:
    case TextureType::Color3D:
        dims = 3;
        break;
    default:
        return Id{};
    }
    const Id size_type{ctx.U32[dims]};
    Id level_ok{};
    Id size{};
    if (Sirit::ValidId(lod)) {
        const Id levels{ctx.OpImageQueryLevels(ctx.U32[1], image)};
        level_ok = ctx.OpULessThan(ctx.U1, lod, levels);
        lod = ctx.OpSelect(ctx.U32[1], level_ok, lod, ctx.u32_zero_value);
        size = ctx.OpImageQuerySizeLod(size_type, image, lod);
    } else {
        size = ctx.OpImageQuerySize(size_type, image);   // (a texel buffer, or a multisampled image)
    }
    // (unsigned: a negative coordinate is past the end too)
    const Id inside{ctx.OpULessThan(dims == 1 ? ctx.U1 : ctx.TypeVector(ctx.U1, dims), coords, size)};
    coords = ctx.OpSelect(size_type, inside, coords, ctx.ConstantNull(size_type));
    Id in_bounds{dims == 1 ? inside : ctx.OpAll(ctx.U1, inside)};
    if (Sirit::ValidId(level_ok)) {
        in_bounds = ctx.OpLogicalAnd(ctx.U1, in_bounds, level_ok);
    }
    if (Sirit::ValidId(sample)) {
        const Id sample_ok{ctx.OpULessThan(ctx.U1, sample, ctx.OpImageQuerySamples(ctx.U32[1], image))};
        sample = ctx.OpSelect(ctx.U32[1], sample_ok, sample, ctx.u32_zero_value);
        in_bounds = ctx.OpLogicalAnd(ctx.U1, in_bounds, sample_ok);
    }
    return in_bounds;
}
} // Anonymous namespace

Id EmitBindlessImageSampleImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageSampleExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageSampleDrefImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageSampleDrefExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageGather(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageGatherDref(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageFetch(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageQueryDimensions(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageQueryLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageQuerySamples(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageGradient(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageRead(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBindlessImageWrite(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleDrefImplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageSampleDrefExplicitLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageGather(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageGatherDref(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageFetch(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageQueryDimensions(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageQueryLod(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageQuerySamples(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageGradient(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageRead(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitBoundImageWrite(EmitContext&) {
    throw LogicError("Unreachable instruction");
}

Id EmitImageSampleImplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                              Id bias_lc, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    Id color;
    if (ctx.stage == Stage::Fragment) {
        const ImageOperands operands(ctx, info.has_bias != 0, false, info.has_lod_clamp != 0,
                                     bias_lc, offset);
        color = Emit(&EmitContext::OpImageSparseSampleImplicitLod,
                    &EmitContext::OpImageSampleImplicitLod, ctx, inst, result_type,
                    Texture(ctx, info, index), coords, operands.MaskOptional(), operands.Span());
    } else {
        // We can't use implicit lods on non-fragment stages on SPIR-V. Maxwell hardware behaves as
        // if the lod was explicitly zero.  This may change on Turing with implicit compute
        // derivatives
        const Id lod{ctx.Const(0.0f)};
        const ImageOperands operands(ctx, false, true, info.has_lod_clamp != 0, lod, offset);
        color = Emit(&EmitContext::OpImageSparseSampleExplicitLod,
                    &EmitContext::OpImageSampleExplicitLod, ctx, inst, result_type,
                    Texture(ctx, info, index), coords, operands.Mask(), operands.Span());
    }
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageSampleExplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                              Id lod, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const ImageOperands operands(ctx, false, true, false, lod, offset);

    Id result = Emit(&EmitContext::OpImageSparseSampleExplicitLod,
                     &EmitContext::OpImageSampleExplicitLod, ctx, inst, result_type,
                     Texture(ctx, info, index), coords, operands.Mask(), operands.Span());
#ifdef __ANDROID__
    if (!is_integer && Settings::values.fix_bloom_effects.GetValue()) {
        result = ctx.OpVectorTimesScalar(ctx.F32[4], result, ctx.Const(0.98f));
    }
#endif
    return is_integer ? ctx.OpBitcast(ctx.F32[4], result) : result;
}

Id EmitImageSampleDrefImplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index,
                                  Id coords, Id dref, Id bias_lc, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (ctx.stage == Stage::Fragment) {
        const ImageOperands operands(ctx, info.has_bias != 0, false, info.has_lod_clamp != 0,
                                     bias_lc, offset);
        return Emit(&EmitContext::OpImageSparseSampleDrefImplicitLod,
                    &EmitContext::OpImageSampleDrefImplicitLod, ctx, inst, ctx.F32[1],
                    Texture(ctx, info, index), coords, dref, operands.MaskOptional(),
                    operands.Span());
    } else {
        // Implicit lods in compute behave on hardware as if sampling from LOD 0.
        // This check is to ensure all drivers behave this way.
        const Id lod{ctx.Const(0.0f)};
        const ImageOperands operands(ctx, false, true, false, lod, offset);
        return Emit(&EmitContext::OpImageSparseSampleDrefExplicitLod,
                    &EmitContext::OpImageSampleDrefExplicitLod, ctx, inst, ctx.F32[1],
                    Texture(ctx, info, index), coords, dref, operands.Mask(), operands.Span());
    }
}

Id EmitImageSampleDrefExplicitLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index,
                                  Id coords, Id dref, Id lod, const IR::Value& offset) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const ImageOperands operands(ctx, false, true, false, lod, offset);
    return Emit(&EmitContext::OpImageSparseSampleDrefExplicitLod,
                &EmitContext::OpImageSampleDrefExplicitLod, ctx, inst, ctx.F32[1],
                Texture(ctx, info, index), coords, dref, operands.Mask(), operands.Span());
}

Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                   const IR::Value& offset, const IR::Value& offset2) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    if (ctx.profile.need_gather_subpixel_offset) {
        coords = ImageGatherSubpixelOffset(ctx, info, TextureImage(ctx, info, index), coords);
    }
    if (NeedsPerTapGather(ctx.profile, inst, offset, offset2)) {
        const Id texture{Texture(ctx, info, index)};
        const Id component{ctx.Const(info.gather_component)};
        const bool shift{
            (ctx.profile.min_gather_offset > -32 || ctx.profile.max_gather_offset < 31) &&
            GatherSupportsCoordShift(info)};
        const Id size_f{shift ? GatherSizeF32(ctx, info, TextureImage(ctx, info, index)) : Id{}};
        const Id color{GatherPerTap(ctx, is_integer, result_type, offset, offset2, [&](Id tap_offset) {
            if (shift) {
                const Id tap_coords{ShiftGatherCoords(ctx, info, coords, size_f, tap_offset)};
                return Decorate(ctx, inst, ctx.OpImageGather(result_type, texture, tap_coords, component));
            }
            return Decorate(ctx, inst,
                            ctx.OpImageGather(result_type, texture, coords, component,
                                              spv::ImageOperandsMask::Offset,
                                              std::span<const Id>{&tap_offset, 1}));
        })};
        return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
    }
    const bool shifted{offset2.IsEmpty() && LowerSingleGatherOffset(ctx, info, index, coords, offset)};
    const ImageOperands operands(ctx, shifted ? IR::Value{} : offset, offset2);
    const Id color{Emit(&EmitContext::OpImageSparseGather, &EmitContext::OpImageGather, ctx, inst,
                        result_type, Texture(ctx, info, index), coords,
                        ctx.Const(info.gather_component), operands.MaskOptional(),
                        operands.Span())};
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageGatherDref(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                       const IR::Value& offset, const IR::Value& offset2, Id dref) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    if (ctx.profile.need_gather_subpixel_offset) {
        coords = ImageGatherSubpixelOffset(ctx, info, TextureImage(ctx, info, index), coords);
    }
    if (NeedsPerTapGather(ctx.profile, inst, offset, offset2)) {
        const Id texture{Texture(ctx, info, index)};
        const bool shift{
            (ctx.profile.min_gather_offset > -32 || ctx.profile.max_gather_offset < 31) &&
            GatherSupportsCoordShift(info)};
        const Id size_f{shift ? GatherSizeF32(ctx, info, TextureImage(ctx, info, index)) : Id{}};
        const Id color{GatherPerTap(ctx, is_integer, result_type, offset, offset2, [&](Id tap_offset) {
            if (shift) {
                const Id tap_coords{ShiftGatherCoords(ctx, info, coords, size_f, tap_offset)};
                return Decorate(ctx, inst, ctx.OpImageDrefGather(result_type, texture, tap_coords, dref));
            }
            return Decorate(ctx, inst,
                            ctx.OpImageDrefGather(result_type, texture, coords, dref,
                                                  spv::ImageOperandsMask::Offset,
                                                  std::span<const Id>{&tap_offset, 1}));
        })};
        return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
    }
    const bool shifted{offset2.IsEmpty() && LowerSingleGatherOffset(ctx, info, index, coords, offset)};
    const ImageOperands operands(ctx, shifted ? IR::Value{} : offset, offset2);
    const Id color{Emit(&EmitContext::OpImageSparseDrefGather, &EmitContext::OpImageDrefGather,
                        ctx, inst, result_type, Texture(ctx, info, index), coords, dref,
                        operands.MaskOptional(), operands.Span())};
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageFetch(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords, Id offset,
                  Id lod, Id ms) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const Id result_type = info.type == TextureType::Buffer ? ctx.texture_buffers.at(info.descriptor_index).result_type
                         : IsTextureInteger(ctx, info) ? ctx.U32[4] : ctx.F32[4];
    const bool is_integer = result_type.value != ctx.F32[4].value;
    AddOffsetToCoordinates(ctx, info, coords, offset);
    if (info.type == TextureType::Buffer) {
        if (ctx.texture_buffers.at(info.descriptor_index).dynamic_type) {
            const Id handle = index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
            if (auto* sparse = inst->GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp)) {
                const Id pair = ctx.OpFunctionCall(ctx.TypeStruct(ctx.U32[1], ctx.F32[4]), ctx.pooled_texel_sparse, handle, coords);
                sparse->SetDefinition(ctx.OpImageSparseTexelsResident(ctx.U1, ctx.OpCompositeExtract(ctx.U32[1], pair, 0U)));
                sparse->Invalidate();
                return ctx.OpCompositeExtract(ctx.F32[4], pair, 1U);
            }
            return ctx.OpFunctionCall(ctx.F32[4], ctx.pooled_texel_fetch, handle, coords);
        }
        lod = Id{};
    }
    if (Sirit::ValidId(ms)) {
        // This image is multisampled, lod must be implicit
        lod = Id{};
    }
    if (fetch_bounds) {   // (longshot: FetchInBounds)
        const Id image{TextureImage(ctx, info, index)};
        const Id in_bounds{FetchInBounds(ctx, info, image, coords, lod, ms)};
        const ImageOperands operands(lod, ms);
        Id color{Emit(&EmitContext::OpImageSparseFetch, &EmitContext::OpImageFetch, ctx, inst,
                      result_type, image, coords, operands.MaskOptional(), operands.Span())};
        if (Sirit::ValidId(in_bounds)) {
            color = ctx.OpSelect(result_type, in_bounds, color, ctx.ConstantNull(result_type));
        }
        return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
    }
    const ImageOperands operands(lod, ms);
    const Id color{Emit(&EmitContext::OpImageSparseFetch, &EmitContext::OpImageFetch, ctx, inst,
                        result_type, TextureImage(ctx, info, index), coords,
                        operands.MaskOptional(), operands.Span())};
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageQueryDimensions(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id lod,
                            const IR::Value& skip_mips_val) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (info.type == TextureType::Buffer && ctx.texture_buffers.at(info.descriptor_index).dynamic_type) {
        const Id handle = index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
        const Id width = ctx.OpFunctionCall(ctx.U32[1], ctx.pooled_texel_size, handle);
        return ctx.OpCompositeConstruct(ctx.U32[4], width, ctx.u32_zero_value, ctx.u32_zero_value,
                                        ctx.Const(skip_mips_val.U1() ? 0U : 1U));
    }
    const Id image{TextureImage(ctx, info, index)};
    const Id zero{ctx.u32_zero_value};
    const bool skip_mips{skip_mips_val.U1()};
    const auto mips{[&] { return skip_mips ? zero : ctx.OpImageQueryLevels(ctx.U32[1], image); }};
    const bool is_msaa{IsTextureMsaa(ctx, info)};
    const bool uses_lod{!is_msaa && info.type != TextureType::Buffer};
    const auto query{[&](Id type) {
        return uses_lod ? ctx.OpImageQuerySizeLod(type, image, lod)
                        : ctx.OpImageQuerySize(type, image);
    }};
    switch (info.type) {
    case TextureType::Color1D:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[1]), zero, zero, mips());
    case TextureType::ColorArray1D:
    case TextureType::Color2D:
    case TextureType::ColorCube:
    case TextureType::Color2DRect:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[2]), zero, mips());
    case TextureType::ColorArray2D:
    case TextureType::Color3D:
    case TextureType::ColorArrayCube:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[3]), mips());
    case TextureType::Buffer:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[1]), zero, zero, ctx.Const(skip_mips ? 0U : 1U));
    }
    throw LogicError("Unspecified image type {}", info.type.Value());
}

// (cradlekit) TXQ's sample count: a multisampled texture's, 1 for any other (the descriptor is multisampled when the
// texture pass found the query on a 2D texture)
Id EmitImageQuerySamples(EmitContext& ctx, IR::Inst* inst, const IR::Value& index) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (!IsTextureMsaa(ctx, info)) {
        return ctx.Const(1U);
    }
    return ctx.OpImageQuerySamples(ctx.U32[1], TextureImage(ctx, info, index));
}

Id EmitImageQueryLod(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const Id zero{ctx.f32_zero_value};
    const Id sampler{Texture(ctx, info, index)};
    return ctx.OpCompositeConstruct(ctx.F32[4], ctx.OpImageQueryLod(ctx.F32[2], sampler, coords),
                                    zero, zero);
}

Id EmitImageGradient(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords,
                     Id derivatives, const IR::Value& offset, Id lod_clamp) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    const bool is_integer{IsTextureInteger(ctx, info)};
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    const auto operands = info.num_derivatives == 3
                              ? ImageOperands(ctx, info.has_lod_clamp != 0, derivatives,
                                              ctx.Def(offset), {}, lod_clamp)
                              : ImageOperands(ctx, info.has_lod_clamp != 0, derivatives,
                                              info.num_derivatives, offset, lod_clamp);
    const Id color{Emit(&EmitContext::OpImageSparseSampleExplicitLod,
                        &EmitContext::OpImageSampleExplicitLod, ctx, inst, result_type,
                        Texture(ctx, info, index), coords, operands.Mask(), operands.Span())};
    return is_integer ? ctx.OpBitcast(ctx.F32[4], color) : color;
}

Id EmitImageRead(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (info.image_format == ImageFormat::Typeless && !ctx.profile.support_typeless_image_loads) {
        LOG_WARNING(Shader_SPIRV, "Typeless image read not supported by host");
        return ctx.ConstantNull(ctx.U32[4]);
    }
    if (info.type == TextureType::Buffer && ctx.image_buffers.at(info.descriptor_index).dynamic_type) {
        const Id handle = index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
        if (auto* sparse = inst->GetAssociatedPseudoOperation(IR::Opcode::GetSparseFromOp)) {
            const Id pair = ctx.OpFunctionCall(ctx.TypeStruct(ctx.U1, ctx.U32[4]), ctx.pooled_texel_sparse_read, handle, coords);
            sparse->SetDefinition(ctx.OpCompositeExtract(ctx.U1, pair, 0U));
            sparse->Invalidate();
            return ctx.OpCompositeExtract(ctx.U32[4], pair, 1U);
        }
        return ctx.OpFunctionCall(ctx.U32[4], ctx.pooled_texel_read, handle, coords);
    }
    const auto [image, is_integer] = Image(ctx, index, info);
    const Id result_type{is_integer ? ctx.U32[4] : ctx.F32[4]};
    Id color{Emit(&EmitContext::OpImageSparseRead, &EmitContext::OpImageRead, ctx, inst,
                  result_type, image, coords, std::nullopt, std::span<const Id>{})};
    if (!is_integer) {
        color = ctx.OpBitcast(ctx.U32[4], color);
    }
    return color;
}

void EmitImageWrite(EmitContext& ctx, IR::Inst* inst, const IR::Value& index, Id coords, Id color) {
    const auto info{inst->Flags<IR::TextureInstInfo>()};
    if (info.type == TextureType::Buffer && ctx.image_buffers.at(info.descriptor_index).dynamic_type) {
        const Id handle = index.IsImmediate() ? ctx.Const(index.U32()) : ctx.Def(index);
        ctx.GuardPoolAccess({}, info, index, [&] {
            ctx.OpFunctionCall(ctx.void_id, ctx.pooled_texel_write, handle, coords, color);
            return Id{};
        });
        return;
    }
    ctx.GuardPoolAccess({}, info, index, [&] {
        const auto [image, is_integer] = Image(ctx, index, info);
        ctx.OpImageWrite(image, coords, is_integer ? color : ctx.OpBitcast(ctx.F32[4], color));
        return Id{};
    });
}

Id EmitIsTextureScaled(EmitContext& ctx, const IR::Value& index) {
    if (ctx.profile.unified_descriptor_binding) {
        const Id member_index{ctx.Const(ctx.rescaling_textures_member_index)};
        return IsScaled(ctx, index, member_index, ctx.texture_rescaling_index);
    } else {
        const Id composite{ctx.OpLoad(ctx.F32[4], ctx.rescaling_uniform_constant)};
        const Id mask_f32{ctx.OpCompositeExtract(ctx.F32[1], composite, 0u)};
        const Id mask{ctx.OpBitcast(ctx.U32[1], mask_f32)};
        return BitTest(ctx, mask, ctx.Def(index));
    }
}

Id EmitIsImageScaled(EmitContext& ctx, const IR::Value& index) {
    if (ctx.profile.unified_descriptor_binding) {
        const Id member_index{ctx.Const(ctx.rescaling_images_member_index)};
        return IsScaled(ctx, index, member_index, ctx.image_rescaling_index);
    } else {
        const Id composite{ctx.OpLoad(ctx.F32[4], ctx.rescaling_uniform_constant)};
        const Id mask_f32{ctx.OpCompositeExtract(ctx.F32[1], composite, 1u)};
        const Id mask{ctx.OpBitcast(ctx.U32[1], mask_f32)};
        return BitTest(ctx, mask, ctx.Def(index));
    }
}

} // namespace Shader::Backend::SPIRV
