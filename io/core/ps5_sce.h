// SPDX-License-Identifier: GPL-3.0-or-later
// The PS5 system calls the console back ends use (input/ps5, audio/ps5, window/ps5), which the homebrew SDK's
// headers do not declare. Signatures and the pad sample layout as Grapnel's host/posix/hos_sdl_ps5.c has them (proven on
// the console there; the layout after PS5_VulkanTemplate ps5/src/platform.c, PS5_vkQuake and ProsperoLight). Linked
// from libSceUserService, libScePad and libSceAudioOut. __PROSPERO__ only. From DKB Recomp runtime/ps5_sce.h @ 465a0f1, with the window's two calls added.
#pragma once
#ifdef __PROSPERO__
#include <stddef.h>
#include <stdint.h>
#ifndef __cplusplus
#include <stdbool.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

int sceKernelUsleep(uint32_t microseconds);
int sceKernelLoadStartModule(const char *path, size_t args, const void *argp, uint32_t flags, void *opt, int *res);
int sceKernelDlsym(int handle, const char *name, void **address);
const char *sceKernelGetFsSandboxRandomWord(void);
// A system library's handle (loaded and started if it was not): file is its name, e.g. "libSceAudioOut.sprx". A game
// process sees /system as /<sandbox word>, so /system/common/lib/... is not found (0x80020002). Negative on failure.
int cio_ps5_system_module(const char *file);
int sceKernelDebugOutText(int channel, const char *text);
int sceSystemServiceHideSplashScreen(void);

// ---- libSceUserService
typedef struct { int32_t user_id[4]; } SceUserServiceLoginUserIdList;   // the signed-in users; unused entries are -1
int sceUserServiceInitialize(const void *params);
int sceUserServiceGetInitialUser(int32_t *user_id);
int sceUserServiceGetLoginUserIdList(SceUserServiceLoginUserIdList *list);

// ---- libScePad
enum {
    SCE_PAD_BUTTON_L3 = 0x2, SCE_PAD_BUTTON_R3 = 0x4, SCE_PAD_BUTTON_OPTIONS = 0x8,
    SCE_PAD_BUTTON_UP = 0x10, SCE_PAD_BUTTON_RIGHT = 0x20, SCE_PAD_BUTTON_DOWN = 0x40, SCE_PAD_BUTTON_LEFT = 0x80,
    SCE_PAD_BUTTON_L2 = 0x100, SCE_PAD_BUTTON_R2 = 0x200, SCE_PAD_BUTTON_L1 = 0x400, SCE_PAD_BUTTON_R1 = 0x800,
    SCE_PAD_BUTTON_TRIANGLE = 0x1000, SCE_PAD_BUTTON_CIRCLE = 0x2000, SCE_PAD_BUTTON_CROSS = 0x4000,
    SCE_PAD_BUTTON_SQUARE = 0x8000, SCE_PAD_BUTTON_TOUCH_PAD = 0x100000,
};
#define SCE_PAD_BUTTON_INTERCEPTED 0x80000000u   // the sample is the shell's (home screen, a system dialog), not input
#define SCE_PAD_VIBRATION_MODE_COMPATIBLE 2

// One sample as the console writes it (scePadRead, scePadReadState): 120 bytes.
typedef struct {
    uint32_t buttons;
    uint8_t left_x, left_y, right_x, right_y, l2, r2;   // sticks 0..255 with 128 at rest, y down; triggers 0..255
    uint8_t padding[2];
    float orientation[4];   // x, y, z, w: the pad's own fusion (unused)
    float accel[3];         // G (the sensors are on unless scePadSetMotionSensorState turned them off)
    float gyro[3];          // rad/s
    uint8_t touch[24];
    uint8_t connected;      // a one-byte bool: the three bytes after it are padding the library may leave unset
    uint8_t padding2[3];
    uint64_t timestamp_us;
    uint8_t extension[16];
    uint8_t connected_count;
    uint8_t remaining[15];
} ScePadData;
_Static_assert(sizeof(ScePadData) == 120, "the console's pad samples are 120 bytes");
_Static_assert(offsetof(ScePadData, connected) == 0x4c && offsetof(ScePadData, timestamp_us) == 0x50, "connection state sits at 0x4c");
_Static_assert(offsetof(ScePadData, accel) == 0x1c && offsetof(ScePadData, gyro) == 0x28, "motion sensors at 0x1c, 0x28");

typedef struct { uint8_t large_motor, small_motor; } ScePadVibrationParam;

int scePadInit(void);
int scePadOpen(int32_t user_id, int32_t port_type, int32_t index, const void *params);
int scePadGetHandle(int32_t user_id, int32_t port_type, int32_t index);
int scePadRead(int32_t handle, ScePadData *samples, int32_t capacity);
int scePadReadState(int32_t handle, void *state);   // the latest sample, whether or not it changed
int scePadClose(int32_t handle);
int scePadSetVibrationMode(int32_t handle, int32_t mode);
int scePadSetVibration(int32_t handle, const ScePadVibrationParam *vibration);
int scePadSetMotionSensorState(int32_t handle, bool enabled);
int scePadSetTiltCorrectionState(int32_t handle, bool enabled);
int scePadSetAngularVelocityDeadbandState(int32_t handle, bool enabled);
int scePadResetOrientation(int32_t handle);

// ---- libSceAudioOut
#define SCE_AUDIO_OUT_PORT_TYPE_MAIN 0
#define SCE_AUDIO_OUT_PARAM_FORMAT_S16_STEREO 1
#define SCE_AUDIO_OUT_ERROR_ALREADY_INITIALISED ((int)0x8026000e)
#define SCE_USER_SERVICE_USER_ID_SYSTEM 0xff
int sceAudioOutInit(void);
int sceAudioOutOpen(int32_t user, int32_t type, int32_t index, uint32_t grain, uint32_t rate, uint32_t format);
int sceAudioOutOutput(int32_t port, const void *samples);   // blocks while the previous grain plays; NULL drains
int sceAudioOutClose(int32_t port);

// ---- libSceAudioOut: AudioOut2 (the pad's vibration port; input/ps5/haptics_ps5.cpp). Declared here from the
// interface's facts (io/README.md, "DualSense haptics"). The module libSceAudioOut.sprx exports these under its
// separate library libSceAudioOut2; the title link binds them there (DT_SCE_IMPORT_LIB). cio_ps5_ao2 verifies that
// every entry resolved non-NULL before use so an older link tool falls back to two motors instead of jumping to 0.
#define SCE_PAD_VIBRATION_MODE_ADVANCED 1   // the pad's default: audio reaches the actuators
enum {
    CIO_AO2_CONTEXT_FLAG_MAIN = 1,
    CIO_AO2_PORT_VIBRATION = 6,
    CIO_AO2_FORMAT_S16 = 1, CIO_AO2_FORMAT_FLOAT = 0, CIO_AO2_FORMAT_CHANNELS_SHIFT = 8,
    CIO_AO2_ATTR_PCM = 0, CIO_AO2_ATTR_GAIN = 1,
    CIO_AO2_PUSH_BLOCKING = 1,
};
#define CIO_AO2_ERROR_ALREADY_INITIALISED ((int)0x80268004)
#define CIO_AO2_ERROR_NOT_READY ((int)0x80268008)
typedef uint64_t CioAo2Context;    // invalid: ~0
typedef uint64_t CioAo2Port;       // invalid: ~0
typedef uintptr_t CioAo2User;      // invalid: ~0
typedef struct {
    uint32_t max_ports, max_object_ports, guarantee_object_ports, queue_depth, num_grains, flags;
    uint32_t reserved[10];
} CioAo2ContextParam;
typedef struct {
    uint16_t port_type, pad;
    uint32_t data_format, sampling_freq, flags;
    CioAo2User user;
    uint32_t reserved[10];
} CioAo2PortParam;
typedef struct {
    uint32_t id, pad;
    const void *value;
    size_t value_size;
} CioAo2Attribute;
typedef struct { const void *data; } CioAo2Pcm;   // the PCM attribute's value: the grain's samples
_Static_assert(sizeof(CioAo2ContextParam) == 64, "AudioOut2 context parameters are 64 bytes");
_Static_assert(sizeof(CioAo2PortParam) == 64 && offsetof(CioAo2PortParam, user) == 0x10, "port parameters: 64 bytes");
_Static_assert(sizeof(CioAo2Attribute) == 24, "AudioOut2 attributes are 24 bytes");
int sceAudioOut2Initialize(void);
int sceAudioOut2ContextResetParam(CioAo2ContextParam *param);
int sceAudioOut2ContextQueryMemory(const CioAo2ContextParam *param, size_t *size);
int sceAudioOut2ContextCreate(const CioAo2ContextParam *param, void *memory, size_t size, CioAo2Context *ctx);
int sceAudioOut2ContextDestroy(CioAo2Context ctx);
int sceAudioOut2ContextAdvance(CioAo2Context ctx);
int sceAudioOut2ContextPush(CioAo2Context ctx, uint32_t blocking);
int sceAudioOut2UserCreate(uint32_t user_id, CioAo2User *user);
int sceAudioOut2UserDestroy(CioAo2User user);
int sceAudioOut2PortCreate(CioAo2Context ctx, const CioAo2PortParam *param, CioAo2Port *port);
int sceAudioOut2PortDestroy(CioAo2Port port);
int sceAudioOut2PortSetAttributes(CioAo2Port port, const CioAo2Attribute *attrs, uint32_t count);
typedef struct {   // each member: sceAudioOut2<Name>
    int (*Initialize)(void);
    int (*ContextResetParam)(CioAo2ContextParam *param);
    int (*ContextQueryMemory)(const CioAo2ContextParam *param, size_t *size);
    int (*ContextCreate)(const CioAo2ContextParam *param, void *memory, size_t size, CioAo2Context *ctx);
    int (*ContextDestroy)(CioAo2Context ctx);
    int (*ContextAdvance)(CioAo2Context ctx);
    int (*ContextPush)(CioAo2Context ctx, uint32_t blocking);
    int (*UserCreate)(uint32_t user_id, CioAo2User *user);
    int (*UserDestroy)(CioAo2User user);
    int (*PortCreate)(CioAo2Context ctx, const CioAo2PortParam *param, CioAo2Port *port);
    int (*PortDestroy)(CioAo2Port port);
    int (*PortSetAttributes)(CioAo2Port port, const CioAo2Attribute *attrs, uint32_t count);
} CioAo2Api;
// Returns the directly imported libSceAudioOut2 table once all 12 entries are verified non-NULL; else NULL, logged once.
const CioAo2Api *cio_ps5_ao2(void);

#ifdef __cplusplus
}
#endif
#endif   // __PROSPERO__
