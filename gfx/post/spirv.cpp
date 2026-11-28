// SPDX-License-Identifier: GPL-3.0-or-later
// The SPIR-V of every shader (the generated headers of gfx/post/spv/, included once here) and the push constant
// layouts t_post_consts.cpp checks against it.
#include <stddef.h>

#include "post/post_internal.h"

#include "post/spv/fsr_easu_spv.h"
#include "post/spv/fsr_rcas_spv.h"
#include "post/spv/scale_spv.h"
#include "post/spv/copy_spv.h"
#include "post/spv/smaa_edges_low_spv.h"
#include "post/spv/smaa_edges_medium_spv.h"
#include "post/spv/smaa_edges_high_spv.h"
#include "post/spv/smaa_edges_ultra_spv.h"
#include "post/spv/smaa_weights_low_spv.h"
#include "post/spv/smaa_weights_medium_spv.h"
#include "post/spv/smaa_weights_high_spv.h"
#include "post/spv/smaa_weights_ultra_spv.h"
#include "post/spv/smaa_blend_spv.h"
#include "post/spv/crt_downsample_spv.h"
#include "post/spv/crt_lottes_spv.h"
#include "post/spv/crt_hyllian_spv.h"
#include "post/spv/crt_zfast_spv.h"
#include "post/spv/color_grade_spv.h"
#include "post/spv/hdr_encode_spv.h"
#include "post/spv/astc_decode_spv.h"
#include "post/spv/bc1_encode_spv.h"
#include "post/spv/bc3_encode_spv.h"
#include "post/spv/bc7_encode_spv.h"

const CgSpv cg_spv[CG_SHADERS] = {
    {fsr_easu_spv, sizeof fsr_easu_spv},
    {fsr_rcas_spv, sizeof fsr_rcas_spv},
    {scale_spv, sizeof scale_spv},
    {copy_spv, sizeof copy_spv},
    {smaa_edges_low_spv, sizeof smaa_edges_low_spv},
    {smaa_edges_medium_spv, sizeof smaa_edges_medium_spv},
    {smaa_edges_high_spv, sizeof smaa_edges_high_spv},
    {smaa_edges_ultra_spv, sizeof smaa_edges_ultra_spv},
    {smaa_weights_low_spv, sizeof smaa_weights_low_spv},
    {smaa_weights_medium_spv, sizeof smaa_weights_medium_spv},
    {smaa_weights_high_spv, sizeof smaa_weights_high_spv},
    {smaa_weights_ultra_spv, sizeof smaa_weights_ultra_spv},
    {smaa_blend_spv, sizeof smaa_blend_spv},
    {crt_downsample_spv, sizeof crt_downsample_spv},
    {crt_lottes_spv, sizeof crt_lottes_spv},
    {crt_hyllian_spv, sizeof crt_hyllian_spv},
    {crt_zfast_spv, sizeof crt_zfast_spv},
    {color_grade_spv, sizeof color_grade_spv},
    {hdr_encode_spv, sizeof hdr_encode_spv},
    {astc_decode_spv, sizeof astc_decode_spv},
    {bc1_encode_spv, sizeof bc1_encode_spv},
    {bc3_encode_spv, sizeof bc3_encode_spv},
    {bc7_encode_spv, sizeof bc7_encode_spv},
};

#define OFF(T, m) (uint32_t) offsetof(T, m)
const CgPushLayout cg_push_layouts[] = {
    {"fsr_easu", fsr_easu_spv, sizeof fsr_easu_spv, sizeof(CgPushEasu), 5, {OFF(CgPushEasu, con[0]), OFF(CgPushEasu, con[4]), OFF(CgPushEasu, con[8]), OFF(CgPushEasu, con[12]), OFF(CgPushEasu, dst_rect)}},
    {"fsr_rcas", fsr_rcas_spv, sizeof fsr_rcas_spv, sizeof(CgPushRcas), 4, {OFF(CgPushRcas, con), OFF(CgPushRcas, src_rect), OFF(CgPushRcas, dst_offset), OFF(CgPushRcas, pad)}},
    {"scale", scale_spv, sizeof scale_spv, sizeof(CgPushScale), 6, {OFF(CgPushScale, crop), OFF(CgPushScale, dst), OFF(CgPushScale, mode), OFF(CgPushScale, sharp), OFF(CgPushScale, pad0), OFF(CgPushScale, pad1)}},
    {"copy", copy_spv, sizeof copy_spv, sizeof(CgPushCopy), 3, {OFF(CgPushCopy, src_rect), OFF(CgPushCopy, dst_offset), OFF(CgPushCopy, pad)}},
    {"smaa_edges_high", smaa_edges_high_spv, sizeof smaa_edges_high_spv, sizeof(CgPushSmaa), 3, {OFF(CgPushSmaa, metrics), OFF(CgPushSmaa, dst_offset), OFF(CgPushSmaa, pad)}},
    {"smaa_weights_high", smaa_weights_high_spv, sizeof smaa_weights_high_spv, sizeof(CgPushSmaa), 3, {OFF(CgPushSmaa, metrics), OFF(CgPushSmaa, dst_offset), OFF(CgPushSmaa, pad)}},
    {"smaa_blend", smaa_blend_spv, sizeof smaa_blend_spv, sizeof(CgPushSmaa), 3, {OFF(CgPushSmaa, metrics), OFF(CgPushSmaa, dst_offset), OFF(CgPushSmaa, pad)}},
    {"crt_downsample", crt_downsample_spv, sizeof crt_downsample_spv, sizeof(CgPushCrtDown), 3, {OFF(CgPushCrtDown, src_rect), OFF(CgPushCrtDown, dst_size), OFF(CgPushCrtDown, pad)}},
    {"crt_lottes", crt_lottes_spv, sizeof crt_lottes_spv, sizeof(CgPushCrt), 7, {OFF(CgPushCrt, source), OFF(CgPushCrt, output), OFF(CgPushCrt, style), OFF(CgPushCrt, pad0), OFF(CgPushCrt, uv_scale), OFF(CgPushCrt, dst_offset), OFF(CgPushCrt, pad1)}},
    {"crt_hyllian", crt_hyllian_spv, sizeof crt_hyllian_spv, sizeof(CgPushCrt), 7, {OFF(CgPushCrt, source), OFF(CgPushCrt, output), OFF(CgPushCrt, style), OFF(CgPushCrt, pad0), OFF(CgPushCrt, uv_scale), OFF(CgPushCrt, dst_offset), OFF(CgPushCrt, pad1)}},
    {"crt_zfast", crt_zfast_spv, sizeof crt_zfast_spv, sizeof(CgPushCrt), 7, {OFF(CgPushCrt, source), OFF(CgPushCrt, output), OFF(CgPushCrt, style), OFF(CgPushCrt, pad0), OFF(CgPushCrt, uv_scale), OFF(CgPushCrt, dst_offset), OFF(CgPushCrt, pad1)}},
    {"color_grade", color_grade_spv, sizeof color_grade_spv, sizeof(CgPushColor), 5, {OFF(CgPushColor, offset), OFF(CgPushColor, size), OFF(CgPushColor, adj), OFF(CgPushColor, dst_offset), OFF(CgPushColor, pad)}},
    {"hdr_encode", hdr_encode_spv, sizeof hdr_encode_spv, sizeof(CgPushHdr), 16, {OFF(CgPushHdr, uv), OFF(CgPushHdr, dst), OFF(CgPushHdr, white), OFF(CgPushHdr, peak), OFF(CgPushHdr, knee), OFF(CgPushHdr, contrast), OFF(CgPushHdr, exposure), OFF(CgPushHdr, ui_white), OFF(CgPushHdr, tm_gain), OFF(CgPushHdr, input_kind), OFF(CgPushHdr, lift), OFF(CgPushHdr, tonemap), OFF(CgPushHdr, out_kind), OFF(CgPushHdr, flags), OFF(CgPushHdr, ui_offset), OFF(CgPushHdr, pad)}},
    {"astc_decode", astc_decode_spv, sizeof astc_decode_spv, sizeof(CgPushAstc), 9, {OFF(CgPushAstc, in_base), OFF(CgPushAstc, out_base), OFF(CgPushAstc, width), OFF(CgPushAstc, height), OFF(CgPushAstc, bw), OFF(CgPushAstc, bh), OFF(CgPushAstc, bx), OFF(CgPushAstc, bslice), OFF(CgPushAstc, srgb)}},
    {"bc1_encode", bc1_encode_spv, sizeof bc1_encode_spv, sizeof(CgPushBc), 6, {OFF(CgPushBc, in_base), OFF(CgPushBc, out_base), OFF(CgPushBc, width), OFF(CgPushBc, height), OFF(CgPushBc, bx), OFF(CgPushBc, bslice)}},
    {"bc3_encode", bc3_encode_spv, sizeof bc3_encode_spv, sizeof(CgPushBc), 6, {OFF(CgPushBc, in_base), OFF(CgPushBc, out_base), OFF(CgPushBc, width), OFF(CgPushBc, height), OFF(CgPushBc, bx), OFF(CgPushBc, bslice)}},
    {"bc7_encode", bc7_encode_spv, sizeof bc7_encode_spv, sizeof(CgPushBc), 6, {OFF(CgPushBc, in_base), OFF(CgPushBc, out_base), OFF(CgPushBc, width), OFF(CgPushBc, height), OFF(CgPushBc, bx), OFF(CgPushBc, bslice)}},
};
const uint32_t cg_push_layout_count = sizeof cg_push_layouts / sizeof cg_push_layouts[0];
