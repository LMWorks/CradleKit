// SPDX-License-Identifier: GPL-3.0-or-later
// Sources: Orbitals runtime/platform/ps5_sce.h @ c7036a4 + working tree of 2026-11-29 (a superset of DKB Recomp's ps5_sce.h @ 465a0f1, GPL-3.0-or-later); signatures from PS5_Grapnel @ 1c1ef33 (GPL-3.0).
// The PS5 system calls the console back ends use (the runtimes' input_ps5.c, audio_mixer.c's PS5 output, and here
// ps5_sys.c's console language), which the homebrew SDK's headers do not declare. Signatures and the pad sample layout
// as Grapnel's host/posix/hos_sdl_ps5.c has them (proven on the console there; the layout after PS5_VulkanTemplate
// ps5/src/platform.c, PS5_vkQuake and ProsperoLight). Linked from libSceSystemService, libSceUserService, libScePad and
// libSceAudioOut. __PROSPERO__ only.
#pragma once
#ifdef __PROSPERO__
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int sceKernelUsleep(uint32_t microseconds);

// ---- libSceUserService
typedef struct { int32_t user_id[4]; } SceUserServiceLoginUserIdList;   // the signed-in users; unused entries are -1
int sceSystemServiceParamGetInt(int32_t param_id, int32_t *value);   // libSceSystemService
#define SCE_SYSTEM_SERVICE_PARAM_ID_LANG 1                             // the console's language, SCE_SYSTEM_PARAM_LANG_*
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
int scePadSetMotionSensorState(int32_t handle, _Bool enabled);
int scePadSetTiltCorrectionState(int32_t handle, _Bool enabled);
int scePadSetAngularVelocityDeadbandState(int32_t handle, _Bool enabled);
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

#ifdef __cplusplus
}
#endif
#endif   // __PROSPERO__
