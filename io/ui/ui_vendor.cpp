// SPDX-License-Identifier: GPL-3.0-or-later
// The vendored code of io/ui, unchanged, compiled here as one translation unit: Dear ImGui 1.91.9 with its SDL3 and
// SDL_Renderer back ends (imgui/, MIT) where SDL is the back end, and stb_image 2.34 (stb/, public domain or MIT) for
// PNG and JPEG only. Their warnings are theirs: off for these includes. NOTICE.md has the rows.
#include "core/cio_internal.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wall"
#pragma clang diagnostic ignored "-Wextra"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 4096
#include "stb/stb_image.h"

#if CIO_SDL
#include "imgui/imgui.cpp"
#include "imgui/imgui_draw.cpp"
#include "imgui/imgui_tables.cpp"
#include "imgui/imgui_widgets.cpp"
#include "imgui/backends/imgui_impl_sdl3.cpp"
#include "imgui/backends/imgui_impl_sdlrenderer3.cpp"
#endif

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
