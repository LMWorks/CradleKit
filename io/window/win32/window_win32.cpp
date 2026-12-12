// SPDX-License-Identifier: GPL-3.0-or-later
// What DKB Recomp's Win32 window (runtime/gfx_window_win.c @ 465a0f1) did that SDL3 does not, on the HWND SDL made:
// the exact refresh rate of the window's monitor (QueryDisplayConfig's rational rate: 59.94, 143.998, where
// EnumDisplaySettings gives whole hertz), a background window put behind every other window without activating it,
// and the IME detached (an IME switched on over the game attaches to its window and then shows its candidate window
// and eats the keys it composes, although there is nothing to type into: a Chinese IME takes Shift, the B button by
// default; SDL3 detaches it as well until text input starts), and the system kept awake while the window is up. Everything else the Win32 window did, SDL3 does (io/README.md, "SDL3 and the Win32 window").
#include <stdlib.h>
#include <wchar.h>
#include <windows.h>
#include <imm.h>

#include "window/window_int.h"

namespace cio::window {

void win32_display_keepalive(void *hwnd) {
    if (!hwnd) return;
    HDC dc = GetDC((HWND)hwnd);
    if (!dc) return;
    // DSTCOPY leaves the destination unchanged but still issues display work on some hybrid drivers.
    PatBlt(dc, 0, 0, 1, 1, 0x00AA0029);
    ReleaseDC((HWND)hwnd, dc);
    GdiFlush();
}

int win32_blit_bgra(void *hwnd, const void *pixels, int width, int height) {
    if (!hwnd || !pixels || width <= 0 || height <= 0) return 0;
    BITMAPINFO info = {};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth = width;
    info.bmiHeader.biHeight = -height;   // top down
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    HDC dc = GetDC((HWND)hwnd);
    if (!dc) return 0;
    int lines = SetDIBitsToDevice(dc, 0, 0, width, height, 0, 0, 0, height, pixels, &info, DIB_RGB_COLORS);
    ReleaseDC((HWND)hwnd, dc);
    return lines != 0;
}

double win32_refresh_hz(void *hwnd) {
    if (!hwnd) return 0;
    MONITORINFOEXW mi = {};
    mi.cbSize = sizeof mi;
    if (!GetMonitorInfoW(MonitorFromWindow((HWND)hwnd, MONITOR_DEFAULTTOPRIMARY), (MONITORINFO *)&mi)) return 0;
    double hz = 0;
    UINT32 np = 0, nm = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &np, &nm) == ERROR_SUCCESS && np && nm) {
        DISPLAYCONFIG_PATH_INFO *paths = (DISPLAYCONFIG_PATH_INFO *)calloc(np, sizeof *paths);
        DISPLAYCONFIG_MODE_INFO *modes = (DISPLAYCONFIG_MODE_INFO *)calloc(nm, sizeof *modes);
        if (paths && modes && QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &np, paths, &nm, modes, NULL) == ERROR_SUCCESS)
            for (UINT32 i = 0; i < np && !hz; i++) {
                DISPLAYCONFIG_SOURCE_DEVICE_NAME src = {};
                src.header.type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
                src.header.size = sizeof src;
                src.header.adapterId = paths[i].sourceInfo.adapterId;
                src.header.id = paths[i].sourceInfo.id;
                DISPLAYCONFIG_RATIONAL r = paths[i].targetInfo.refreshRate;
                if (DisplayConfigGetDeviceInfo(&src.header) == ERROR_SUCCESS && !wcscmp(src.viewGdiDeviceName, mi.szDevice) &&
                    r.Denominator)
                    hz = (double)r.Numerator / r.Denominator;
            }
        free(paths);
        free(modes);
    }
    return hz;   // 0: SDL's display mode decides
}

void win32_to_bottom(void *hwnd) {
    if (hwnd) SetWindowPos((HWND)hwnd, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
}

// Windows turns the display off and sleeps after the idle timeout, and gamepad input does not count as activity. SDL3
// (screensaver off) asks for the display only (ES_DISPLAY_REQUIRED); DKB Recomp's window also held the system on, and
// let both go while minimized. The state belongs to the calling thread: the window thread calls this.
void win32_keep_awake(int on) {
    static int cur = -1;
    if (on == cur) return;
    cur = on;
    SetThreadExecutionState(on ? ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED : ES_CONTINUOUS);
}

void win32_detach_ime(void *hwnd) {
    if (hwnd) ImmAssociateContext((HWND)hwnd, NULL);
}

}  // namespace cio::window
