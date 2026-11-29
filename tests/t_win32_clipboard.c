// SPDX-License-Identifier: GPL-3.0-or-later
// plat_clipboard_set on Windows: without a hook the native default puts the text on the clipboard (read back as
// CF_UNICODETEXT, non-ASCII included); with a hook, the hook gets the text and the clipboard is left alone.
#ifdef _WIN32
#include <string.h>
#include <wchar.h>
#include <windows.h>

#include "platform.h"
#include "t.h"

static char hooked[64];
static int hook(const char *utf8) {
    strncpy(hooked, utf8, sizeof hooked - 1);
    return 1;
}

// The clipboard's text as UTF-8 into out; 0 when it holds none or cannot be opened.
static int clip_read(char *out, int cap) {
    int ok = 0;
    if (!OpenClipboard(NULL)) return 0;
    HANDLE h = GetClipboardData(CF_UNICODETEXT);
    const wchar_t *w = h ? GlobalLock(h) : NULL;
    if (w) {
        ok = WideCharToMultiByte(CP_UTF8, 0, w, -1, out, cap, NULL, NULL) > 0;
        GlobalUnlock(h);
    }
    CloseClipboard();
    return ok;
}

int main(void) {
    const char *text = "CradleKit clipboard \xe6\xb5\x8b\xe8\xaf\x95 123";   // "测试" in UTF-8
    char got[128] = {0};
    T_CHECK(plat_clipboard_set(text) == 1);
    T_CHECK(clip_read(got, sizeof got));
    T_CHECK(!strcmp(got, text));

    plat_clipboard_hook(hook);
    T_CHECK(plat_clipboard_set("through the hook") == 1);
    T_CHECK(!strcmp(hooked, "through the hook"));
    memset(got, 0, sizeof got);
    T_CHECK(clip_read(got, sizeof got) && !strcmp(got, text));   // the clipboard was not touched

    plat_clipboard_hook(NULL);   // back to the native default
    T_CHECK(plat_clipboard_set("again") == 1);
    T_CHECK(clip_read(got, sizeof got) && !strcmp(got, "again"));
    return T_DONE();
}
#else
int main(void) { return 0; }
#endif
