// SPDX-License-Identifier: GPL-3.0-or-later
// A stand-in for SDL3 in the tests of the cross targets, whose sysroots have no SDL3 (the application links the real
// one): every call fails or returns nothing, so SDL_InitSubSystem refuses and the back ends that need SDL stay off;
// the smoke test then skips. Generated from the SDL symbols libcradleio.a uses (io/README.md, "Tests"). No SDL
// header: the calls past SDL_InitSubSystem are never reached, and those before it return 0 / NULL / false.
#include <stddef.h>

void *SDL_CloseGamepad(void) { return NULL; }
void *SDL_CreateWindow(void) { return NULL; }
void *SDL_DestroyAudioStream(void) { return NULL; }
void *SDL_FlashWindow(void) { return NULL; }
void *SDL_GUIDToString(void) { return NULL; }
void *SDL_GamepadConnected(void) { return NULL; }
void *SDL_GamepadHasSensor(void) { return NULL; }
void *SDL_GetAudioDeviceFormat(void) { return NULL; }
void *SDL_GetAudioDeviceName(void) { return NULL; }
void *SDL_GetAudioStreamDevice(void) { return NULL; }
void *SDL_GetBooleanProperty(void) { return NULL; }
void *SDL_GetCurrentDisplayMode(void) { return NULL; }
void *SDL_GetCurrentVideoDriver(void) { return NULL; }
void *SDL_GetDesktopDisplayMode(void) { return NULL; }
void *SDL_GetDisplayForWindow(void) { return NULL; }
const char *SDL_GetError(void) { return "SDL3 is not linked into this test (a stand-in)"; }
float SDL_GetFloatProperty(void) { return 0.0f; }
void *SDL_GetFullscreenDisplayModes(void) { return NULL; }
void *SDL_GetGamepadAxis(void) { return NULL; }
void *SDL_GetGamepadButton(void) { return NULL; }
void *SDL_GetGamepadButtonLabelForType(void) { return NULL; }
void *SDL_GetGamepadGUIDForID(void) { return NULL; }
void *SDL_GetGamepadNameForID(void) { return NULL; }
void *SDL_GetGamepadProductForID(void) { return NULL; }
void *SDL_GetGamepadProperties(void) { return NULL; }
void *SDL_GetGamepadSensorData(void) { return NULL; }
float SDL_GetGamepadSensorDataRate(void) { return 0.0f; }
void *SDL_GetGamepadSerial(void) { return NULL; }
void *SDL_GetGamepadTypeForID(void) { return NULL; }
void *SDL_GetGamepadVendorForID(void) { return NULL; }
void *SDL_GetGamepads(void) { return NULL; }
void *SDL_GetHint(void) { return NULL; }
void *SDL_GetJoystickGUIDForID(void) { return NULL; }
void *SDL_GetJoystickGUIDInfo(void) { return NULL; }
void *SDL_GetJoystickNameForID(void) { return NULL; }
void *SDL_GetJoystickPathForID(void) { return NULL; }
void *SDL_GetJoystickProductForID(void) { return NULL; }
void *SDL_GetJoystickVendorForID(void) { return NULL; }
void *SDL_GetJoysticks(void) { return NULL; }
void *SDL_GetKeyFromScancode(void) { return NULL; }
void *SDL_GetPointerProperty(void) { return NULL; }
void *SDL_GetPrimaryDisplay(void) { return NULL; }
void *SDL_GetVersion(void) { return NULL; }
float SDL_GetWindowDisplayScale(void) { return 0.0f; }
void *SDL_GetWindowFlags(void) { return NULL; }
void *SDL_GetWindowFullscreenMode(void) { return NULL; }
void *SDL_GetWindowID(void) { return NULL; }
float SDL_GetWindowPixelDensity(void) { return 0.0f; }
void *SDL_GetWindowProperties(void) { return NULL; }
void *SDL_GetWindowSizeInPixels(void) { return NULL; }
void *SDL_HasProperty(void) { return NULL; }
void *SDL_InitSubSystem(void) { return NULL; }
void *SDL_IsGamepad(void) { return NULL; }
void *SDL_OpenAudioDeviceStream(void) { return NULL; }
void *SDL_OpenGamepad(void) { return NULL; }
void *SDL_PushEvent(void) { return NULL; }
void *SDL_PutAudioStreamData(void) { return NULL; }
void *SDL_QuitSubSystem(void) { return NULL; }
void *SDL_RegisterEvents(void) { return NULL; }
void *SDL_ResumeAudioStreamDevice(void) { return NULL; }
void *SDL_RumbleGamepad(void) { return NULL; }
void *SDL_RumbleGamepadTriggers(void) { return NULL; }
void *SDL_SendGamepadEffect(void) { return NULL; }
void *SDL_SetEventEnabled(void) { return NULL; }
void *SDL_SetGamepadSensorEnabled(void) { return NULL; }
void *SDL_SetHint(void) { return NULL; }
void *SDL_SetHintWithPriority(void) { return NULL; }
void *SDL_SetWindowAlwaysOnTop(void) { return NULL; }
void *SDL_SetWindowFullscreen(void) { return NULL; }
void *SDL_SetWindowFullscreenMode(void) { return NULL; }
void *SDL_SetWindowRelativeMouseMode(void) { return NULL; }
void *SDL_SetWindowSize(void) { return NULL; }
void *SDL_SyncWindow(void) { return NULL; }
void *SDL_UpdateGamepads(void) { return NULL; }
void *SDL_Vulkan_CreateSurface(void) { return NULL; }
void *SDL_Vulkan_GetInstanceExtensions(void) { return NULL; }
void *SDL_Vulkan_GetPresentationSupport(void) { return NULL; }
void *SDL_Vulkan_LoadLibrary(void) { return NULL; }
void *SDL_WaitEventTimeout(void) { return NULL; }
void SDL_free(void *p) { (void)p; }
void *SDL_getenv(void) { return NULL; }
