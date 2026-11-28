// SPDX-License-Identifier: GPL-3.0-or-later
// The SDL keyboard tables the window's event loop uses (input_sdl.cpp). Internal; desktop builds.
#pragma once

namespace cio::input {
int key_of_scancode(int sdl_scancode);   // CIO_KEY_* or 0
int key_of_mouse_button(int sdl_button); // CIO_KEY_MOUSE_* or 0
}
