// SPDX-License-Identifier: GPL-3.0-or-later
// From Orbitals runtime/platform/win32_sys.c and DKB Recomp runtime/platform/win32.c (see NOTICE.md).
// Windows implementation of platform.h, process, child processes, environment, desktop and dynamic libraries (the
// parts: win32_int.h).
#include "win32_int.h"

#include <bcrypt.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>

const char *env_name(const char *suffix, char *out, size_t cap) {
    snprintf(out, cap, "%s%s", plat_config.env_prefix ? plat_config.env_prefix : "", suffix);
    return out;
}

// ---- process

void plat_exit(int code) {
    fflush(stdout);
    fflush(stderr);
    ExitProcess((UINT)code);
}

// _wputenv_s, not SetEnvironmentVariableW: the C runtime's getenv reads its own copy of the environment taken at start,
// which only the C runtime's functions update (both copies, and the process's); an empty value removes the variable.
// The wide form, as plat_getenv reads it: name and value are UTF-8 like every string of platform.h, which _putenv_s
// would take in the ANSI code page (a non-ASCII value then read back changed).
int plat_setenv(const char *name, const char *value) {
    wchar_t wn[256], wv[WPATH];
    if (!MultiByteToWideChar(CP_UTF8, 0, name, -1, wn, 256)) return 0;
    if (!MultiByteToWideChar(CP_UTF8, 0, value ? value : "", -1, wv, WPATH)) return 0;
    return _wputenv_s(wn, wv) == 0;
}

uint32_t plat_process_id(void) { return GetCurrentProcessId(); }

int plat_process_alive(uint32_t pid) {
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD code = 0;
    int alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
}

uint64_t plat_process_cpu_ns(void) {
    FILETIME cr, ex, k, u;
    if (!GetProcessTimes(GetCurrentProcess(), &cr, &ex, &k, &u)) return 0;
    return (ft64(k) + ft64(u)) * 100;
}

uint64_t plat_process_uptime_ns(void) {
    FILETIME cr, ex, k, u, now;
    if (!GetProcessTimes(GetCurrentProcess(), &cr, &ex, &k, &u)) return 0;
    GetSystemTimeAsFileTime(&now);
    return ft64(now) > ft64(cr) ? (ft64(now) - ft64(cr)) * 100 : 0;
}

uint64_t plat_unix_time_ns(void) {
    FILETIME now;
    GetSystemTimeAsFileTime(&now);
    return (ft64(now) - 116444736000000000ull) * 100;   // FILETIME counts 100 ns from 1601
}

void plat_local_time(struct tm *out) {
    time_t t = time(NULL);
    localtime_s(out, &t);
}

// localtime_s and gmtime_s take 1970 to 3000 (PLAT_TIME_MAX); outside it they are an invalid parameter, which ends
// the process (Orbitals #310), so the range is checked first, as the Linux backend does.
int plat_localtime(int64_t unix_s, struct tm *out) {
    time_t t = (time_t)unix_s;
    return unix_s >= 0 && unix_s <= PLAT_TIME_MAX && !localtime_s(out, &t);
}

int plat_gmtime(int64_t unix_s, struct tm *out) {
    time_t t = (time_t)unix_s;
    return unix_s >= 0 && unix_s <= PLAT_TIME_MAX && !gmtime_s(out, &t);
}

long plat_tz_west(void) {
    long west = 0;
    _tzset();
    _get_timezone(&west);
    return west;
}

// Windows names its zones its own way ("Romance Standard Time"); the ICU it ships since Windows 10 1903 (icu.dll) gives
// the IANA name of the default zone.
int plat_time_zone(char *out, size_t cap) {
    typedef int32_t (*DefTz)(uint16_t *, int32_t, int *);
    HMODULE icu = LoadLibraryExW(L"icu.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    DefTz def = icu ? (DefTz)(void *)GetProcAddress(icu, "ucal_getDefaultTimeZone") : NULL;
    uint16_t w[64];
    int status = 0, ok = 0;
    int32_t n = def ? def(w, 64, &status) : 0;
    if (def && status <= 0 && n > 0 && n < 64 && (size_t)n < cap) {
        for (int32_t i = 0; i < n; i++) out[i] = w[i] < 0x80 ? (char)w[i] : '_';
        out[n] = 0, ok = 1;
    }
    if (icu) FreeLibrary(icu);
    return ok;
}

static SRWLOCK g_spawn_lock = SRWLOCK_INIT;

static wchar_t *env_block_with(const char *name, const char *val) {
    wchar_t wn[256], wv[WPATH];
    if (!widen(name, wn, 256) || !widen(val, wv, WPATH)) return NULL;
    size_t nl = wcslen(wn), vl = wcslen(wv);
    wchar_t *orig = GetEnvironmentStringsW();
    if (!orig) return NULL;
    size_t total = nl + 1 + vl + 2;
    for (const wchar_t *p = orig; *p; p += wcslen(p) + 1) total += wcslen(p) + 1;
    wchar_t *blk = malloc(total * sizeof *blk);
    if (!blk) {
        FreeEnvironmentStringsW(orig);
        return NULL;
    }
    wchar_t *dst = blk;
    for (const wchar_t *p = orig; *p;) {
        size_t l = wcslen(p);
        if (!(l > nl && p[nl] == L'=' && _wcsnicmp(p, wn, nl) == 0)) {
            memcpy(dst, p, (l + 1) * sizeof *dst);
            dst += l + 1;
        }
        p += l + 1;
    }
    memcpy(dst, wn, nl * sizeof *dst);
    dst[nl] = L'=';
    memcpy(dst + nl + 1, wv, (vl + 1) * sizeof *dst);
    dst += nl + 1 + vl + 1;
    *dst = 0;
    FreeEnvironmentStringsW(orig);
    return blk;
}

int plat_run_self(const char *env_name_, const char *env_value, char *out, size_t cap, uint32_t timeout_ms) {
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE rd, wr;
    wchar_t *cmdline = _wcsdup(GetCommandLineW());
    wchar_t *env = env_block_with(env_name_, env_value);
    wchar_t exe[WPATH];   // this executable by its path: the command line's first word may name another
    DWORD len_exe = GetModuleFileNameW(NULL, exe, WPATH);
    if (!cmdline || !env || !len_exe || len_exe >= WPATH) {
        free(cmdline), free(env);
        return -1;
    }
    AcquireSRWLockExclusive(&g_spawn_lock);
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        ReleaseSRWLockExclusive(&g_spawn_lock);
        free(cmdline), free(env);
        return -1;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si = {.cb = sizeof si, .dwFlags = STARTF_USESTDHANDLES, .hStdInput = GetStdHandle(STD_INPUT_HANDLE),
                       .hStdOutput = wr, .hStdError = wr};
    PROCESS_INFORMATION pi;
    BOOL ok = CreateProcessW(exe, cmdline, NULL, NULL, TRUE, CREATE_UNICODE_ENVIRONMENT, env, NULL, &si, &pi);
    CloseHandle(wr);
    ReleaseSRWLockExclusive(&g_spawn_lock);
    free(cmdline);
    free(env);
    if (!ok) {
        CloseHandle(rd);
        return -1;
    }
    uint64_t now = plat_now_ns();
    uint64_t tns = (uint64_t)timeout_ms * 1000000ull;
    uint64_t end = timeout_ms ? (tns > UINT64_MAX - now ? UINT64_MAX : now + tns) : 0;
    size_t len = 0;
    DWORD got = 0, avail = 0;
    char sink[512];
    int timed_out = 0;
    for (;;) {
        while (PeekNamedPipe(rd, NULL, 0, NULL, &avail, NULL) && avail > 0) {
            DWORD ask = len + 1 < cap ? (DWORD)((cap - 1 - len) < avail ? (cap - 1 - len) : avail)
                                      : (DWORD)(sizeof sink < avail ? sizeof sink : avail);
            if (!ReadFile(rd, len + 1 < cap ? out + len : sink, ask, &got, NULL) || !got) break;
            if (len + 1 < cap) len += got;
        }
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            // Drain any remaining buffered pipe output after exit
            while (PeekNamedPipe(rd, NULL, 0, NULL, &avail, NULL) && avail > 0) {
                DWORD ask = len + 1 < cap ? (DWORD)((cap - 1 - len) < avail ? (cap - 1 - len) : avail)
                                          : (DWORD)(sizeof sink < avail ? sizeof sink : avail);
                if (!ReadFile(rd, len + 1 < cap ? out + len : sink, ask, &got, NULL) || !got) break;
                if (len + 1 < cap) len += got;
            }
            break;
        }
        if (timeout_ms && plat_now_ns() >= end) {
            timed_out = 1;
            break;
        }
        WaitForSingleObject(pi.hProcess, 10);
    }
    if (cap) out[len] = 0;
    CloseHandle(rd);
    if (timed_out) {
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, INFINITE);
    }
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return (int)code;
}

int plat_random(void *out, size_t n) {
    return BCryptGenRandom(NULL, out, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
}

// ---- child processes

struct PlatChild {
    HANDLE proc, in, out;                                  // in: our write end, out: our read end
};

PlatChild *plat_child_start(const char *exe, const char *arg, uint32_t *err) {
    wchar_t we[WPATH], wa[256] = L"", cmd[WPATH + 540];
    if (err) *err = 0;
    if (!widen(exe, we, WPATH) || (arg && !widen(arg, wa, 256))) return NULL;
    if (arg) {
        // One argv element as CommandLineToArgvW reads it back: backslashes are doubled before a quote and at the end,
        // a quote is escaped. wa holds at most 255 characters, so 2 * 255 + 3 always fits.
        wchar_t qa[2 * 256 + 3];
        size_t o = 0, bs = 0;
        qa[o++] = L'"';
        for (const wchar_t *p = wa;; p++) {
            if (*p == L'\\') {
                bs++;
                continue;
            }
            size_t emit = *p == L'"' || !*p ? 2 * bs : bs;
            while (emit--) qa[o++] = L'\\';
            bs = 0;
            if (!*p) break;
            if (*p == L'"') qa[o++] = L'\\';
            qa[o++] = *p;
        }
        qa[o++] = L'"', qa[o] = 0;
        swprintf(cmd, WPATH + 540, L"\"%ls\" %ls", we, qa);
    } else {
        swprintf(cmd, WPATH + 540, L"\"%ls\"", we);
    }
    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE in_r, in_w, out_r, out_w;
    // Pipes are created and handed out one child at a time: a child started meanwhile would inherit the other pipe
    // ends and keep them open after their owner closed them.
    AcquireSRWLockExclusive(&g_spawn_lock);
    if (!CreatePipe(&in_r, &in_w, &sa, 0)) return ReleaseSRWLockExclusive(&g_spawn_lock), NULL;
    if (!CreatePipe(&out_r, &out_w, &sa, 0)) {
        CloseHandle(in_r), CloseHandle(in_w);
        return ReleaseSRWLockExclusive(&g_spawn_lock), NULL;
    }
    SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si = {.cb = sizeof si, .dwFlags = STARTF_USESTDHANDLES, .hStdInput = in_r, .hStdOutput = out_w,
                       .hStdError = nul != INVALID_HANDLE_VALUE ? nul : out_w};
    PROCESS_INFORMATION pi;
    BOOL ok = CreateProcessW(NULL, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    DWORD e = GetLastError();
    CloseHandle(in_r);
    CloseHandle(out_w);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    ReleaseSRWLockExclusive(&g_spawn_lock);
    if (!ok) {
        CloseHandle(in_w), CloseHandle(out_r);
        if (err) *err = e;
        return NULL;
    }
    CloseHandle(pi.hThread);
    PlatChild *c = malloc(sizeof *c);
    if (!c) {
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hProcess), CloseHandle(in_w), CloseHandle(out_r);
        return NULL;
    }
    c->proc = pi.hProcess, c->in = in_w, c->out = out_r;
    return c;
}

void plat_child_stop(PlatChild *c) {
    if (!c) return;
    CloseHandle(c->in);
    CloseHandle(c->out);
    TerminateProcess(c->proc, 1);
    CloseHandle(c->proc);
    free(c);
}

int plat_child_write(PlatChild *c, const void *data, size_t n) {
    DWORD put = 0;
    return WriteFile(c->in, data, (DWORD)n, &put, NULL) && put == n;
}

long plat_child_read(PlatChild *c, void *buf, size_t cap) {
    DWORD got = 0;
    if (!ReadFile(c->out, buf, (DWORD)cap, &got, NULL)) return -1;
    return (long)got;
}

// ---- the executable, its modules and the user's environment

int plat_temp_dir(char *out, size_t cap) {
    wchar_t w[MAX_PATH + 1];
    DWORD n = GetTempPathW(MAX_PATH + 1, w);
    if (!n || n > MAX_PATH) return 0;
    while (n && (w[n - 1] == L'\\' || w[n - 1] == L'/')) w[--n] = 0;
    return WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL) != 0;
}

uintptr_t plat_exe_base(void) { return (uintptr_t)GetModuleHandleW(NULL); }

int plat_module_of(uintptr_t addr, char *name, size_t cap, uintptr_t *base) {
    HMODULE m = NULL;
    wchar_t w[WPATH];
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)addr, &m) ||
        !m || !GetModuleFileNameW(m, w, WPATH))
        return 0;
    const wchar_t *n = wcsrchr(w, L'\\') ? wcsrchr(w, L'\\') + 1 : w;
    *base = (uintptr_t)m;
    return WideCharToMultiByte(CP_UTF8, 0, n, -1, name, (int)cap, NULL, NULL) != 0;
}

int plat_exe_path(char *out, size_t cap) {
    wchar_t w[WPATH];
    DWORD n = GetModuleFileNameW(NULL, w, WPATH);
    if (!n || n >= WPATH) return 0;
    return WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL) != 0;
}

size_t plat_getenv(const char *name, char *out, size_t cap) {
    wchar_t wn[256], v[WPATH];
    if (!widen(name, wn, 256)) return 0;
    DWORD n = GetEnvironmentVariableW(wn, v, WPATH);
    if (!n || n >= WPATH) return 0;
    int m = WideCharToMultiByte(CP_UTF8, 0, v, -1, out, (int)cap, NULL, NULL);
    return m ? (size_t)m - 1 : 0;
}

uint32_t plat_thread_id(void) { return GetCurrentThreadId(); }

const char *plat_ui_language(void) {
    static char tag[LOCALE_NAME_MAX_LENGTH];
    static int done;
    if (!done) {
        wchar_t w[LOCALE_NAME_MAX_LENGTH];
        LCID lcid = GetUserDefaultUILanguage();
        int n = LCIDToLocaleName(lcid, w, LOCALE_NAME_MAX_LENGTH, 0);
        if (n <= 0 || !WideCharToMultiByte(CP_UTF8, 0, w, -1, tag, sizeof tag, NULL, NULL)) tag[0] = 0;
        done = 1;
    }
    return tag;
}

const char *plat_user_locale(void) {
    static char tag[LOCALE_NAME_MAX_LENGTH];
    static int done;
    if (!done) {
        wchar_t w[LOCALE_NAME_MAX_LENGTH];
        size_t i = 0;
        if (GetUserDefaultLocaleName(w, LOCALE_NAME_MAX_LENGTH))
            for (; w[i] && w[i] < 0x80 && i + 1 < sizeof tag; i++) tag[i] = (char)w[i];
        tag[i] = 0;
        done = 1;
    }
    return tag;
}

int plat_font_path(const char *lang, char *out, size_t cap) {
    static const struct { const char *lang; const wchar_t *files[3]; } fonts[] = {
        {"ja", {L"YuGothM.ttc", L"meiryo.ttc", L"msgothic.ttc"}},
        {"ko", {L"malgun.ttf", L"gulim.ttc", NULL}},
        {"zh-Hans", {L"msyh.ttc", L"simsun.ttc", NULL}},
        {"zh-Hant", {L"msjh.ttc", L"mingliu.ttc", NULL}},
        {"th", {L"LeelawUI.ttf", L"tahoma.ttf", NULL}},
    };
    wchar_t dir[MAX_PATH], w[WPATH];
    UINT n = GetWindowsDirectoryW(dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return 0;
    for (size_t i = 0; i < sizeof fonts / sizeof *fonts; i++) {
        if (strcmp(fonts[i].lang, lang)) continue;
        for (int k = 0; k < 3 && fonts[i].files[k]; k++) {
            swprintf(w, WPATH, L"%ls\\Fonts\\%ls", dir, fonts[i].files[k]);
            DWORD a = GetFileAttributesW(w);
            if (a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY))
                return WideCharToMultiByte(CP_UTF8, 0, w, -1, out, (int)cap, NULL, NULL) != 0;
        }
    }
    return 0;
}

int plat_os_version(char *out, size_t cap) {
    // GetVersionEx reports the version the manifest asks for; ntdll's RtlGetVersion the real one
    typedef LONG(WINAPI * RtlGetVersion_t)(OSVERSIONINFOW *);
    HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    RtlGetVersion_t get = nt ? (RtlGetVersion_t)(void *)GetProcAddress(nt, "RtlGetVersion") : NULL;
    OSVERSIONINFOW v = {.dwOSVersionInfoSize = sizeof v};
    if (!get || get(&v) != 0) return 0;
    DWORD ubr = 0, size = sizeof ubr;   // the update build revision, the number after the build
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", L"UBR", RRF_RT_REG_DWORD,
                     NULL, &ubr, &size) != ERROR_SUCCESS)
        ubr = 0;
    snprintf(out, cap, ubr ? "Windows %lu.%lu.%lu.%lu" : "Windows %lu.%lu.%lu", v.dwMajorVersion, v.dwMinorVersion,
             v.dwBuildNumber, ubr);
    return 1;
}

int plat_stderr_path(char *out, size_t cap) {
    HANDLE h = GetStdHandle(STD_ERROR_HANDLE);
    wchar_t w[WPATH];
    if (!h || h == INVALID_HANDLE_VALUE || GetFileType(h) != FILE_TYPE_DISK) return 0;
    DWORD n = GetFinalPathNameByHandleW(h, w, WPATH, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (!n || n >= WPATH) return 0;
    const wchar_t *p = wcsncmp(w, L"\\\\?\\", 4) ? w : w + 4;   // the \\?\ prefix
    return WideCharToMultiByte(CP_UTF8, 0, p, -1, out, (int)cap, NULL, NULL) != 0;
}

// ---- desktop (plat_clipboard_set is common.c's: the application's toolkit does it)

static DWORD WINAPI open_folder_main(void *arg) {
    ShellExecuteW(NULL, L"open", arg, NULL, NULL, SW_SHOWNORMAL);
    free(arg);
    return 0;
}

int plat_open_folder(const char *path) {
    wchar_t *w = malloc(WPATH * sizeof *w);
    if (!w || !widen(path, w, WPATH)) return free(w), 0;
    DWORD a = GetFileAttributesW(w);
    if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_DIRECTORY)) return free(w), 0;
    // the shell can take a while to answer: not on the caller's thread (the present path)
    HANDLE t = CreateThread(NULL, 0, open_folder_main, w, 0, NULL);
    if (!t) return free(w), 0;
    CloseHandle(t);
    return 1;
}

// ---- dynamic libraries

void *plat_lib_open(const char *name) {
    wchar_t w[WPATH];
    if (!widen(name, w, WPATH)) return NULL;
    int bare = !wcschr(w, L'\\') && !wcschr(w, L'/');
    return (void *)LoadLibraryExW(w, NULL, bare ? LOAD_LIBRARY_SEARCH_SYSTEM32 : 0);
}

void *plat_lib_sym(void *lib, const char *name) { return lib ? (void *)GetProcAddress((HMODULE)lib, name) : NULL; }

// ---- clipboard: the default when the application registered no hook (common.c plat_clipboard_set). CF_UNICODETEXT
// from UTF-8; a clipboard opened without a window gets no owner and SetClipboardData may then fail, so a message-only
// window of the calling thread owns it for the call (as DKB Recomp's gfx_window_win.c did).
int ck_win32_clipboard_set(const char *utf8) {
    int n = MultiByteToWideChar(CP_UTF8, 0, utf8, -1, NULL, 0);
    if (n <= 0) return 0;
    HGLOBAL mem = GlobalAlloc(GMEM_MOVEABLE, (SIZE_T)n * sizeof(wchar_t));
    if (!mem) return 0;
    wchar_t *w = GlobalLock(mem);
    MultiByteToWideChar(CP_UTF8, 0, utf8, -1, w, n);
    GlobalUnlock(mem);
    HWND owner = CreateWindowExW(0, L"STATIC", NULL, 0, 0, 0, 0, 0, HWND_MESSAGE, NULL, NULL, NULL);
    int ok = 0;
    if (OpenClipboard(owner)) {
        ok = EmptyClipboard() && SetClipboardData(CF_UNICODETEXT, mem) != NULL;
        CloseClipboard();
    }
    if (owner) DestroyWindow(owner);
    if (!ok) GlobalFree(mem);   // after a successful SetClipboardData the system owns it
    return ok;
}
