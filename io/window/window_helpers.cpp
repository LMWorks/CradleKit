// SPDX-License-Identifier: GPL-3.0-or-later
// The Windows helpers of window_int.h where there is no Windows: nothing to do.
#include "window/window_int.h"

#ifndef _WIN32
namespace cio::window {
double win32_refresh_hz(void *) { return 0; }
void win32_to_bottom(void *) {}
void win32_detach_ime(void *) {}
void win32_keep_awake(int) {}
}  // namespace cio::window
#endif
#ifndef __PROSPERO__
namespace cio::window {
static int no_ps5(const CioWindowConfig *) { return 0; }
const Backend backend_ps5 = {no_ps5};
}  // namespace cio::window
#endif
#ifndef __PROSPERO__
extern "C" void cio_window_presented(void) {}   // only the console has a launch screen to take away
#endif
