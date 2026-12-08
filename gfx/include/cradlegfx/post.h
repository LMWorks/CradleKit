// SPDX-License-Identifier: GPL-3.0-or-later
// The post-process library (gfx/post/, its README.md has the design): the passes between the game's finished picture
// and the swapchain, recorded by the library into the caller's command buffer.
//
// The library is handed the caller's Vulkan objects and vkGetInstanceProcAddr; it never links a Vulkan loader (PS5
// links RADV directly; macOS uses MoltenVK or KosmicKrisp) and loads every function it calls through that pointer.
// Its pipelines come from SPIR-V compiled into it. Everything is compute: inputs are sampled images, outputs storage
// images, written at a rectangle so a pass can draw straight into a swapchain image with black bars.
//
// Lifetime, the same for every pass and for the transcoder (transcode.h):
//   cg_post_context_create   samplers, the shared descriptor-set layouts; once per device.
//   cg_pass_create           the pass's pipelines and its constant resources (SMAA's lookup textures); vendor passes:
//                            their runtime's context at the sizes given (part 2).
//   cg_pass_resize           what depends on the picture's size (FSR 1's EASU image, SMAA's work images, the CRT
//                            raster); 0 x 0 hands it back. The sizes are maxima, except SMAA's input: SMAA addresses
//                            its images by normalized coordinates, so its work images are the input rectangle's size
//                            exactly, as DKB's are, and a frame of another size is CG_ERR_SIZE. The caller has waited for every command buffer that recorded
//                            the pass before; the library never waits for the device itself.
//   cg_pass_record           only records: no allocation, no object creation, no waiting. Fails with CG_ERR_SIZE when
//                            the frame needs more than the last resize gave.
//   cg_pass_destroy          after the caller waited for the GPU, as for resize.
// cg_pass_memory says what each step allocated. A pass object is not thread-safe; different passes are.
//
// Synchronisation: by default each record makes the input's earlier writes visible to the pass (a barrier from
// ALL_COMMANDS writes) and leaves each image in the final_layout the caller asks for, with the pass's writes made
// available to ALL_COMMANDS. CG_IO_CALLER_SYNC drops those barriers when the caller has done them; the inputs must
// then be in SHADER_READ_ONLY_OPTIMAL or GENERAL and the output in GENERAL.
//
// Every optimisation has a switch (CG_OPT_*, in CgPostDeviceDesc.disable) and a counter (CgPassStats).
//
// Part 2 (declared here with the shape they will have, returning CG_ERR_NOT_IMPLEMENTED): the temporal upscalers
// (FSR 3.1, FSR 4, DLSS, XeSS), frame generation (FSR 3 FI, DLSS-G, the own interpolator, LSFG), pacing and the
// latency markers (Anti-Lag 2, Reflex). gfx/post/README.md says why each shape is what DKB and Grapnel need.
#ifndef CRADLEGFX_POST_H
#define CRADLEGFX_POST_H

#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- results

typedef enum CgResult {
    CG_OK = 0,
    CG_NOOP = 1,                  // nothing was recorded and the output was not written: use the input as it is
                                  // (colour grade at neutral values, FSR 1 / scale at 1:1 with nothing to do)
    CG_ERR_INVALID = -1,          // an argument breaks the contract (cg_post_validate says which)
    CG_ERR_UNSUPPORTED = -2,      // the device lacks what the pass needs (cg_post_caps says what)
    CG_ERR_VULKAN = -3,           // a Vulkan call failed at create or resize
    CG_ERR_DEVICE_MEMORY = -4,    // no device memory at create or resize
    CG_ERR_HOST_MEMORY = -5,
    CG_ERR_SIZE = -6,             // the frame is larger than the last cg_pass_resize allowed
    CG_ERR_NOT_IMPLEMENTED = -7,  // declared for part 2
} CgResult;

const char *cg_result_name(CgResult r);

// ---- the device

// Device memory for the library's images and buffers, asked for at create and resize only. NULL in the descriptor:
// one vkAllocateMemory per resource (a dozen at most).
typedef struct CgDeviceMemoryCallbacks {
    void *user;
    // A block for a resource with these requirements and properties wanted (DEVICE_LOCAL, or HOST_VISIBLE |
    // HOST_COHERENT for the transcoder's table): *memory and *offset, which the library binds; VK_SUCCESS or an error.
    VkResult (*alloc)(void *user, const VkMemoryRequirements *req, VkMemoryPropertyFlags want, VkDeviceMemory *memory,
                      VkDeviceSize *offset, void **mapped);
    void (*free)(void *user, VkDeviceMemory memory, VkDeviceSize offset);
} CgDeviceMemoryCallbacks;

// Vendor runtimes (FSR 4's amd_fidelityfx_*_vk, DLSS's nvngx, XeSS's libxess) are opened through this, so the PS5 and
// a sandboxed build can refuse or redirect them. NULL in the descriptor: the OS loader (part 2).
typedef struct CgLibraryLoader {
    void *user;
    void *(*open)(void *user, const char *name);
    void *(*symbol)(void *user, void *lib, const char *name);
    void (*close)(void *user, void *lib);
} CgLibraryLoader;

// Optimisations, all on by default; a bit in CgPostDeviceDesc.disable turns one off (to measure it, or to work around a
// driver).
enum {
    CG_OPT_NOOP_SKIP = 1u << 0,        // colour grade at neutral values, FSR 1/scale with nothing to do: CG_NOOP
    CG_OPT_EASU_SKIP_1X = 1u << 1,     // FSR 1: at 1:1 only RCAS runs, on the input itself
    CG_OPT_SMAA_DIRECT = 1u << 2,      // SMAA: an input that is its whole image is read in place, not copied first
    CG_OPT_HDR_PASSTHROUGH = 1u << 3,  // HDR: the native PQ picture's codes written as they are when ungraded
};

typedef struct CgPostDeviceDesc {
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    uint32_t queue_family;                         // the family the command buffers belong to; needs COMPUTE
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;
    uint32_t api_version;                          // the version the device was created with (VK_API_VERSION_1_x)
    // The device extensions enabled at vkCreateDevice. NULL: the library asks vkGetDeviceProcAddr for each.
    const char *const *device_extensions;
    uint32_t device_extension_count;
    // The core features enabled at vkCreateDevice. NULL: the library assumes cg_post_device_features was applied.
    const VkPhysicalDeviceFeatures *enabled_features;
    const VkAllocationCallbacks *host_allocator;   // for the Vulkan objects; may be NULL
    const CgDeviceMemoryCallbacks *memory;         // may be NULL
    VkPipelineCache pipeline_cache;                // may be VK_NULL_HANDLE
    uint32_t frames_in_flight;                     // part 2: history and constant rings; 0 counts as 2
    uint64_t disable;                              // CG_OPT_* bits to turn off
    const CgLibraryLoader *loader;                 // part 2; may be NULL
    void (*log)(void *user, const char *message);  // one line, no newline; may be NULL
    void *log_user;
    int cache_only;                                // requires pipelineCreationCacheControl enabled
} CgPostDeviceDesc;

typedef struct CgPostContext CgPostContext;

CgResult cg_post_context_create(const CgPostDeviceDesc *desc, CgPostContext **out);
void cg_post_context_destroy(CgPostContext *ctx);

// ---- before the device exists

// What the passes in `kinds` (a mask of 1u << CgPassKind) need enabled at vkCreateInstance and vkCreateDevice. The
// vendor passes need theirs before the device exists (NGX, XeSS and FSR 4 on Linux each name extensions and features
// then), so a runtime asks for every pass it may turn on later. Names are appended to names[0..cap) and their count
// returned (more than cap: call again with more room). The physical device may be VK_NULL_HANDLE for the instance list.
uint32_t cg_post_instance_extensions(uint64_t kinds, PFN_vkGetInstanceProcAddr gipa, const char **names, uint32_t cap);
uint32_t cg_post_device_extensions(uint64_t kinds, PFN_vkGetInstanceProcAddr gipa, VkInstance instance,
                                   VkPhysicalDevice phys, const char **names, uint32_t cap);
// Sets the feature bits the passes need in `chain` (a VkPhysicalDeviceFeatures2 with the caller's pNext structs);
// returns the number of bits it needed in structs the chain lacks (0: the chain is enough).
uint32_t cg_post_device_features(uint64_t kinds, VkPhysicalDeviceFeatures2 *chain);

// ---- images and rectangles

typedef struct CgRect {
    int32_t x, y;
    uint32_t width, height;   // 0 x 0: the whole image
} CgRect;

// One image a pass reads or writes, as it is when the recorded commands start.
typedef struct CgImage {
    VkImage image;
    VkImageView view;           // 2D, one level, one layer, colour aspect; for outputs it must allow STORAGE
    VkFormat format;            // the view's format
    uint32_t width, height;     // the view's extent
    CgRect rect;                // the part read (input) or written (output)
    VkImageLayout layout;       // its layout when the commands start; UNDEFINED for an output discards its content
    VkImageLayout final_layout; // the layout the commands leave it in; UNDEFINED: GENERAL for an output, `layout`
                                // for an input
} CgImage;

enum {
    CG_IO_CALLER_SYNC = 1u << 0,   // no barriers recorded by the library (see the top of this file)
};

// The images of one record. Unused images stay zero. The temporal and frame-generation passes of part 2 take the
// ones after `output`.
typedef struct CgPassIO {
    CgImage input;          // the picture
    CgImage output;         // where the pass writes
    CgImage ui;             // HDR: the menu over the picture (premultiplied sRGB, the output's size); frame gen: the
                            // HUD-and-menu layer drawn over generated frames
    // part 2
    CgImage depth;          // the scene's depth at the render size (any depth format, or R32F)
    CgImage motion;         // motion vectors at the render size (or the display size with CG_FRAME_MV_DISPLAY_SIZE)
    CgImage reactive;       // FSR 3.1 reactive / DLSS bias mask
    CgImage transparency;   // FSR 3.1 transparency and composition mask
    CgImage exposure;       // 1x1 exposure (R32F); unused with auto exposure
    CgImage hudless;        // frame generation: the picture before the HUD
    const CgImage *outputs; // frame generation: one image per generated frame
    uint32_t output_count;
    uint32_t flags;         // CG_IO_*
} CgPassIO;

// ---- per-frame constants (part 2: the temporal passes)

enum {
    CG_FRAME_RESET = 1u << 0,            // no history: a camera cut, a load, the first frame
    CG_FRAME_DEPTH_INVERTED = 1u << 1,   // 1 is near
    CG_FRAME_DEPTH_INFINITE = 1u << 2,   // the far plane at infinity
    CG_FRAME_MV_DISPLAY_SIZE = 1u << 3,  // the motion vectors are stored at the display size (DKB), not the render size
    CG_FRAME_MV_JITTERED = 1u << 4,      // the motion vectors still contain the jitter
    CG_FRAME_HDR = 1u << 5,              // the colour is linear HDR light, not a display-referred picture
};

typedef struct CgFrame {
    uint64_t index;           // monotonically increasing; the jitter phase and the constant rings follow it
    float jitter[2];          // this frame's sub-pixel offset in render pixels, (-0.5, 0.5]
    float mv_scale[2];        // multiplies the stored vectors into render pixels pointing to the previous frame
    float frame_ms;           // the time since the previous frame, milliseconds (FSR 3.1 takes seconds: converted)
    float near_z, far_z;      // view-space distances
    float fov_y;              // radians, vertical
    float pre_exposure;       // what the colour was multiplied by (1: none)
    float sharpness;          // 0..1, the vendor's own sharpener where it has one (0: off)
    float view_to_meters;     // FSR 3.1 / FI: world units per metre (0: 1)
    const float *view_from_clip;   // 4x4 column-major, unjittered (DLSS-G, FSR FI); may be NULL
    const float *clip_from_prev_clip;   // 4x4 (DLSS-G); may be NULL
    uint32_t flags;           // CG_FRAME_*
} CgFrame;

// ---- passes

typedef enum CgPassKind {
    // part 1: implemented
    CG_PASS_FSR1 = 1,       // AMD FSR 1: EASU to the output size, then RCAS
    CG_PASS_SCALE = 2,      // DKB's window filter: linear, Catmull-Rom, Lanczos 2 and an RCAS-like sharpen
    CG_PASS_SMAA = 3,       // SMAA 1x (low, medium, high, ultra)
    CG_PASS_CRT = 4,        // CRT monitor and TV filters (Lottes grille/TV, Hyllian, zfast)
    CG_PASS_COLOR = 5,      // brightness, contrast, saturation, gamma
    CG_PASS_HDR = 6,        // to PQ or scRGB: SDR lifted, scene-linear tone mapped (PsychoV35), native passed through
    // part 2: declared
    CG_PASS_FSR3 = 16,      // FSR 3.1 upscaler (FidelityFX SDK SPIR-V compiled in)
    CG_PASS_FSR4 = 17,      // FSR 4 (AMD's runtime, loaded)
    CG_PASS_DLSS = 18,      // DLSS super resolution (NGX, loaded)
    CG_PASS_XESS = 19,      // XeSS (libxess, loaded)
    CG_PASS_FSR3_FI = 24,   // FSR 3.1 frame interpolation (compiled in), 1 frame between two
    CG_PASS_DLSS_FG = 25,   // DLSS frame generation (NGX), 1-3 frames
    CG_PASS_FRAMEGEN = 26,  // the own interpolator (DKB/Hookshot, Orbitals): optical flow, any t
    CG_PASS_LSFG = 27,      // Lossless Scaling frame generation (shaders from the user's own Lossless.dll)
    // not passes: their bits in the requirement queries (cg_post_*_extensions, cg_post_device_features)
    CG_PASS_ANTILAG2 = 32,  // VK_AMD_anti_lag
    CG_PASS_REFLEX = 33,    // VK_NV_low_latency2, VK_KHR_present_id
} CgPassKind;

#define CG_PASS_BIT(kind) (1ull << (kind))

typedef struct CgExtent {
    uint32_t width, height;
} CgExtent;

// What a pass is made with. The per-kind fields are read only by their kind.
typedef struct CgPassDesc {
    CgPassKind kind;
    CgExtent max_input;    // the largest input rectangle (render size); 0 x 0: allocate at cg_pass_resize
    CgExtent max_output;   // the largest output rectangle (display size)
    uint32_t flags;        // CG_FRAME_* that are fixed for the pass's life (part 2: HDR, depth inverted)
    int32_t quality;       // part 2: CgUpscalerQuality, to size the vendor context
    VkFormat output_format;   // part 2: the vendors' contexts are made for one output format
} CgPassDesc;

typedef struct CgPass CgPass;

CgResult cg_pass_create(CgPostContext *ctx, const CgPassDesc *desc, CgPass **out);
CgResult cg_pass_resize(CgPass *pass, CgExtent max_input, CgExtent max_output);
// params: the kind's Cg*Params, whose first member is the kind. Records into cmd, which belongs to the context's queue
// family and is recording, outside a render pass.
CgResult cg_pass_record(CgPass *pass, VkCommandBuffer cmd, const CgPassIO *io, const void *params);
void cg_pass_destroy(CgPass *pass);

typedef struct CgPassMemory {
    uint64_t create_bytes;    // device memory made by cg_pass_create
    uint64_t resize_bytes;    // made by the last cg_pass_resize
    uint32_t pipelines;
} CgPassMemory;
CgPassMemory cg_pass_memory(const CgPass *pass);

typedef struct CgPassStats {
    uint64_t records;      // cg_pass_record calls that recorded
    uint64_t noops;        // that returned CG_NOOP (CG_OPT_NOOP_SKIP)
    uint64_t dispatches;
    uint64_t barriers;     // barrier commands recorded
    uint64_t skipped;      // dispatches an optimisation removed (RCAS, EASU at 1:1, SMAA's copy, HDR's grade)
} CgPassStats;
CgPassStats cg_pass_stats(const CgPass *pass);

// The record's contract checked without a device: CG_OK, or CG_ERR_INVALID with the reason in why[0..cap). Every
// cg_pass_record runs it first.
CgResult cg_post_validate(CgPassKind kind, const CgPassIO *io, const void *params, char *why, size_t cap);

// ---- part 1 parameters

typedef struct CgFsr1Params {
    CgPassKind kind;     // CG_PASS_FSR1
    float sharpness;     // RCAS in stops: 0 the sharpest, 2 mild; below 0 no RCAS. (DKB's slider s in 0..100:
                         // (100 - s) / 50, and s = 0 turns RCAS off)
} CgFsr1Params;

typedef enum CgScaleFilter { CG_SCALE_LINEAR = 0, CG_SCALE_CATMULL_ROM = 1, CG_SCALE_LANCZOS2 = 2 } CgScaleFilter;
typedef struct CgScaleParams {
    CgPassKind kind;     // CG_PASS_SCALE
    CgScaleFilter filter;
    float sharpness;     // 0..1 (DKB's slider / 100)
} CgScaleParams;

typedef enum CgSmaaPreset { CG_SMAA_LOW = 0, CG_SMAA_MEDIUM = 1, CG_SMAA_HIGH = 2, CG_SMAA_ULTRA = 3 } CgSmaaPreset;
typedef struct CgSmaaParams {
    CgPassKind kind;     // CG_PASS_SMAA
    CgSmaaPreset preset;
} CgSmaaParams;

typedef enum CgCrtFilter {
    CG_CRT_LOTTES_GRILLE = 1,   // Hookshot's modes 1-4
    CG_CRT_LOTTES_TV = 2,
    CG_CRT_HYLLIAN = 3,
    CG_CRT_ZFAST = 4,
} CgCrtFilter;
typedef struct CgCrtParams {
    CgPassKind kind;     // CG_PASS_CRT
    CgCrtFilter filter;
    uint32_t lines;      // the virtual raster: 240, 480 or 720 (others count as 240); capped at half the output
} CgCrtParams;
// The virtual raster for an output of w x h (DKB vk_crt.c raster_size, Hookshot crt_policy.h raster).
CgExtent cg_crt_raster(uint32_t w, uint32_t h, uint32_t lines);

typedef struct CgColorParams {
    CgPassKind kind;     // CG_PASS_COLOR
    float brightness;    // added: 0 none (DKB: setting / 100)
    float contrast;      // around 0.5: 1 none
    float saturation;    // against Rec. 709 luma: 1 none
    float gamma;         // exponent: 1 none
} CgColorParams;

typedef enum CgHdrInput {
    CG_HDR_IN_SDR = 0,      // sRGB-encoded SDR picture (UNORM view)
    CG_HDR_IN_LINEAR = 1,   // scene-linear Rec. 709, 1.0 = the paper white (FP16)
    CG_HDR_IN_PQ = 2,       // the game's own HDR10 picture: PQ code values, Rec. 2020 (UNORM view)
} CgHdrInput;
typedef enum CgHdrLift {
    CG_HDR_LIFT_NONE = 0,
    CG_HDR_LIFT_MAX_CHANNEL = 1,   // DKB: the largest channel above the knee, squared ramp to the peak
    CG_HDR_LIFT_LUMINANCE = 2,     // Grapnel's Expanded: the luminance above the knee
} CgHdrLift;
typedef enum CgHdrTonemap { CG_HDR_TONEMAP_CLIP = 0, CG_HDR_TONEMAP_PSYCHOV35 = 1 } CgHdrTonemap;
typedef enum CgHdrOutput {
    CG_HDR_OUT_PQ = 0,      // HDR10: A2B10G10R10 (VK_COLOR_SPACE_HDR10_ST2084_EXT)
    CG_HDR_OUT_SCRGB = 1,   // R16G16B16A16_SFLOAT, linear Rec. 709, 1.0 = 80 nits (VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT)
} CgHdrOutput;
typedef struct CgHdrParams {
    CgPassKind kind;     // CG_PASS_HDR
    CgHdrInput input;
    CgHdrLift lift;      // SDR input
    CgHdrTonemap tonemap;   // linear input
    CgHdrOutput output;
    float paper_white;   // nits of the picture's white (DKB hdr_game_nits, Grapnel hdr_white)
    float peak;          // the display's peak, nits
    float knee;          // lift: 0..1 of the SDR white where the highlights start (DKB 0.8; 1.0 for no lift)
    float contrast;      // Grapnel's grade: 1 none
    float exposure;      // 1 none
    float ui_white;      // nits of the menu's white (DKB hdr_ui_nits); read when io->ui is set
    float tonemap_gain;  // PsychoV35's midgray gain: 1 the game's
} CgHdrParams;

// The HDR10 metadata DKB sends (vk_hdr.c vk_hdr_metadata): Rec. 2020 primaries, D65, the peak capped by the content's
// own peak when the game reports one (0: none).
void cg_hdr_metadata(float display_peak, float paper_white, float content_peak, VkHdrMetadataEXT *out);

// ---- capabilities

typedef struct CgPostCaps {
    uint64_t supported;          // CG_PASS_BIT of each kind this device runs
    uint32_t push_descriptor;    // VK_KHR_push_descriptor (or 1.4) is there: every pass needs it
    uint32_t write_without_format;   // shaderStorageImageWriteWithoutFormat: every pass needs it
    char why[256];               // the first reason a kind is missing
} CgPostCaps;
void cg_post_caps(const CgPostContext *ctx, CgPostCaps *out);
// Whether `format` can be a pass's output on this device (storage image, written without a format qualifier).
int cg_post_output_format_ok(const CgPostContext *ctx, VkFormat format);

// ---- part 2: temporal upscalers, declared

typedef enum CgUpscalerQuality {
    CG_UPSCALE_NATIVE_AA = 0,     // 1.0
    CG_UPSCALE_QUALITY = 1,       // 1.5
    CG_UPSCALE_BALANCED = 2,      // 1.7
    CG_UPSCALE_PERFORMANCE = 3,   // 2.0
    CG_UPSCALE_ULTRA_PERFORMANCE = 4,   // 3.0
} CgUpscalerQuality;

// The render size the vendors' quality mode gives for a display size (rounded as FSR 3.1's ffxFsr3GetRenderResolution
// does: floor of display / ratio). Implemented: pure arithmetic.
CgExtent cg_upscaler_render_size(CgUpscalerQuality quality, CgExtent display);

typedef struct CgJitterRule {
    uint32_t min_phases, max_phases;   // DKB: 16, 72; Grapnel: 8, 64; FSR 3.1 itself: 1, unlimited (0)
    int round_up;                      // DKB ceil(8 r^2), Grapnel round(8 r^2)
} CgJitterRule;
// The phase count for a render/display pair and the Halton(2, 3) offset of frame `index`, in render pixels within
// (-0.5, 0.5]. The renderer that jitters its own draws (DKB) and the game that jitters its projection (Grapnel's patch,
// told the count back) use the same. Implemented: pure arithmetic.
uint32_t cg_jitter_phases(const CgJitterRule *rule, CgExtent render, CgExtent display);
void cg_jitter_offset(uint64_t index, uint32_t phases, float out[2]);

typedef struct CgUpscaleParams {
    CgPassKind kind;          // CG_PASS_FSR3, _FSR4, _DLSS, _XESS
    const CgFrame *frame;
    // the inputs are io->input (render size, with io->depth, io->motion, optional io->reactive, io->transparency,
    // io->exposure), the output io->output at the display size
} CgUpscaleParams;

// ---- part 2: frame generation and pacing, declared

typedef struct CgFramegenParams {
    CgPassKind kind;          // CG_PASS_FSR3_FI, _DLSS_FG, _FRAMEGEN, _LSFG
    const CgFrame *frame;     // depth and motion of the newer frame (FSR FI, DLSS-G need them; the own one does not)
    const float *t;           // io->output_count positions in (0, 1) between the previous and this frame; NULL: evenly
    // io->input: this frame's finished picture; the pass keeps the previous one itself (one history image, made at
    // resize); io->hudless and io->ui as the kind needs; io->outputs[0..output_count): the generated frames
} CgFramegenParams;

// The pacing of generated frames (DKB fg_pace.h, Grapnel display_main): pure arithmetic over the caller's clock, so
// the caller's own present thread runs it. Declared.
typedef struct CgPaceState {
    double interval_ms;       // the smoothed time between game frames
    double last_ms;
    uint32_t frames;          // generated frames per game frame now in use
    uint32_t hitches;
} CgPaceState;
typedef struct CgPaceRule {
    double min_interval_ms, max_interval_ms;   // DKB: 4, 50
    double hitch_ms;                           // DKB: 100 (a gap that resets the smoothing)
    double refresh_hz;                         // the display's; 0 unknown
    uint32_t fixed_frames;                     // 0: auto (fill the refresh rate), else 1..7
} CgPaceRule;
// A game frame arrived at now_ms: the times (on the same clock) at which to present generated frame i and then the
// game frame, *count of them.
CgResult cg_pace_game_frame(CgPaceState *s, const CgPaceRule *rule, double now_ms, double *present_at_ms, uint32_t cap,
                            uint32_t *count);

// ---- part 2: latency, declared

typedef enum CgLatencyKind { CG_LATENCY_ANTILAG2 = 1, CG_LATENCY_REFLEX = 2 } CgLatencyKind;
typedef enum CgLatencyMarker {
    CG_LATENCY_INPUT = 0,           // the game reads input (Anti-Lag: vkAntiLagUpdateAMD input stage)
    CG_LATENCY_SIMULATION_END = 1,
    CG_LATENCY_RENDER_SUBMIT_BEGIN = 2,
    CG_LATENCY_RENDER_SUBMIT_END = 3,
    CG_LATENCY_PRESENT_BEGIN = 4,   // Anti-Lag: present stage
    CG_LATENCY_PRESENT_END = 5,
} CgLatencyMarker;
typedef struct CgLatency CgLatency;
// Device extensions: cg_post_device_extensions with CG_PASS_BIT(CG_PASS_ANTILAG2) or CG_PASS_BIT(CG_PASS_REFLEX).
// Reflex also needs the swapchain: cg_latency_swapchain at each (re)creation.
CgResult cg_latency_create(CgPostContext *ctx, CgLatencyKind kind, CgLatency **out);
CgResult cg_latency_swapchain(CgLatency *l, VkSwapchainKHR swapchain);
// Generated frames carry no marker (both runtimes: made frames get none): frame_id is the game frame's.
CgResult cg_latency_mark(CgLatency *l, uint64_t frame_id, CgLatencyMarker marker);
CgResult cg_latency_sleep(CgLatency *l, uint64_t frame_id);   // Reflex: before input; Anti-Lag: in the input marker
void cg_latency_destroy(CgLatency *l);

#ifdef __cplusplus
}
#endif

#endif
