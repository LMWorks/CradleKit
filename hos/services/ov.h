// SPDX-License-Identifier: GPL-3.0-or-later
// Shared by the system overrides (ov_system.c, and later the input, media and graphics ones). From DKB Recomp
// runtime/ov.h @ 465a0f1.
#pragma once
#include <stddef.h>
#include <stdint.h>


// The applet message queue and the focus state (ov_system.c); the window posts focus changes.
enum { OE_MSG_EXIT_REQUEST = 4, OE_MSG_FOCUS_STATE_CHANGED = 15, OE_MSG_OPERATION_MODE_CHANGED = 30, OE_MSG_PERFORMANCE_MODE_CHANGED = 31 };
int oe_request_exit(void);   // first window close
void oe_wait_exit(void);      // window exit worker only
void oe_push_message(uint32_t message);
int oe_set_focus(int in_focus);   // 1 when the state the game reads changed (push OE_MSG_FOCUS_STATE_CHANGED)

// ---- ov_system.c
int ov_handheld(void);                     // OPERATION_MODE=handheld (default docked); fatal on another value
const char *ov_language(void);             // the game's language, a Switch language code ("en-US", "zh-Hans", ...)
const char *ov_shared_font_dir(char *buf, size_t n);   // SHARED_FONTS, else <romfs>/../../firmware/shared-fonts
uint64_t ov_bfttf_size(const uint8_t *p, uint64_t len); // decoded font size of a BFTTF image, 0 if it is not one

// ---- ov_gfx.c: what the game handed nv:: for the NVN implementation (guest addresses)
typedef struct { uint64_t alloc, free, realloc, user; } OvNvAllocator;
typedef struct { OvNvAllocator graphics, devtools; uint64_t memory, memory_size; int initialized; } OvNvState;
const OvNvState *ov_nv_state(void);

// The I/O library (CradleKit io/) hooked to the log, once before its first call (ov_hid.c).
void hos_io_hooks(void);

// ---- ov_movie.c: io/media's configuration (the renderer's Vulkan device, MOVIE_DECODER, MOVIE_DEVICE), once, on a
// host thread before the first stream opens; shared by movie::Decoder and nn::codec's video decoders.
void ov_media_configure(void);
