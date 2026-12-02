// SPDX-License-Identifier: GPL-3.0-or-later
// The settings window before the game (cio_ui.h): Dear ImGui on SDL_Renderer in a window of its own, on the calling
// thread, until Play or Quit. Laid out as nxnative's Mac settings window (docs/settings.md, "The Mac settings window",
// MIT): the basic settings first, by group; "Advanced settings" folded below them (its state given back to be
// remembered); rows fixed by the environment greyed with the reason; "Show this window at launch", "Reset to defaults",
// Quit and Play at the bottom; closing the window is Quit. The stack (SDL3, SDL_Renderer, Dear ImGui) is the earlier
// Orbitals port's start screen (orbitals-cradle runtime/ui/launcher), so it runs on Windows, Linux and macOS alike.
//
// macOS draws with SDL's software renderer: a Metal device made here would read MTL_HUD_ENABLED before the player's
// METAL_HUD choice is known (the runtime sets it after this window). The window is small and drawn only while events
// come, so software drawing costs nothing that matters.
#include "core/cio_internal.h"
#include "cradleio/cio_ui.h"

#if CIO_SDL
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <SDL3/SDL.h>

#include "imgui/imgui.h"
#include "imgui/backends/imgui_impl_sdl3.h"
#include "imgui/backends/imgui_impl_sdlrenderer3.h"
#if defined(__APPLE__)
#include <dlfcn.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace {

const char *const k_sizes[] = {"1280x720", "1600x900", "1920x1080", "2560x1440", "3840x2160"};

// A system font with the Latin, Greek and Cyrillic letters the labels use, else ImGui's own (scaled).
const char *const k_fonts[] = {
#if defined(__APPLE__)
    "/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
#elif defined(_WIN32)
    "C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\arial.ttf",
#else
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
#endif
};

struct Ui {
    CioUiSettings *s;
    SDL_Window *win;
    SDL_Renderer *ren;
    SDL_Texture *icon;
    float density;
    int result;               // CIO_UI_* once decided
    const char *test;         // the next test command
    int frame;
    int scroll_advanced;      // a test unfolded Advanced: bring it into view
    char shot[640];           // a shot asked for this frame
    int ndisplays;
    SDL_DisplayID *displays;
};

void set_value(CioUiRow *r, const char *v) { snprintf(r->value, sizeof r->value, "%s", v ? v : ""); }

void apply_style(float scale) {
    ImGuiStyle &st = ImGui::GetStyle();
    ImGui::StyleColorsDark(&st);
    st.WindowRounding = 0, st.FrameRounding = 4, st.GrabRounding = 4, st.ChildRounding = 4, st.PopupRounding = 4;
    st.FramePadding = ImVec2(8, 5), st.ItemSpacing = ImVec2(10, 7), st.WindowPadding = ImVec2(16, 14);
    st.WindowBorderSize = 0, st.ChildBorderSize = 0;   // (the window is the whole SDL window: no frame round it)
    ImVec4 *c = st.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.11f, 0.12f, 0.14f, 1);
    c[ImGuiCol_ChildBg] = ImVec4(0.14f, 0.15f, 0.18f, 1);
    c[ImGuiCol_FrameBg] = ImVec4(0.20f, 0.22f, 0.26f, 1);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.26f, 0.29f, 0.34f, 1);
    c[ImGuiCol_Header] = ImVec4(0.20f, 0.22f, 0.26f, 1);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.26f, 0.29f, 0.34f, 1);
    c[ImGuiCol_Button] = ImVec4(0.22f, 0.24f, 0.28f, 1);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.29f, 0.32f, 0.37f, 1);
    c[ImGuiCol_CheckMark] = ImVec4(0.36f, 0.62f, 0.98f, 1);
    c[ImGuiCol_SliderGrab] = ImVec4(0.36f, 0.62f, 0.98f, 1);
    st.ScaleAllSizes(scale);
}

void load_font(float px) {
    ImGuiIO &io = ImGui::GetIO();
    ImFontConfig fc;
    fc.OversampleH = 2;
    static const ImWchar ranges[] = {0x0020, 0x00FF, 0x0100, 0x024F, 0x0370, 0x03FF, 0x0400, 0x04FF, 0x2010, 0x2027, 0};
    for (const char *path : k_fonts) {
        SDL_PathInfo info;
        if (!SDL_GetPathInfo(path, &info) || info.type != SDL_PATHTYPE_FILE) continue;
        if (io.Fonts->AddFontFromFileTTF(path, px, &fc, ranges)) return;
    }
    ImFontConfig def;
    def.SizePixels = px;
    io.Fonts->AddFontDefault(&def);
}

const char *option_label(const CioUiRow *r, const char *v) {
    for (int i = 0; i < r->option_count; i++)
        if (!strcmp(r->options[i].value, v)) return r->options[i].label ? r->options[i].label : r->options[i].value;
    return NULL;
}

void display_name(Ui *u, int i, char *out, size_t n) {
    if (i <= 0) snprintf(out, n, "Automatic");
    else if (i <= u->ndisplays) {
        const char *name = SDL_GetDisplayName(u->displays[i - 1]);
        snprintf(out, n, "%d: %s", i, name ? name : "display");
    } else snprintf(out, n, "%d (not connected)", i);
}

// One row's control (the label column is drawn by the caller).
void row_control(Ui *u, CioUiRow *r) {
    ImGui::PushID(r->key);
    ImGui::SetNextItemWidth(-FLT_MIN);
    switch (r->kind) {
    case CIO_UI_TOGGLE: {
        bool on = strcmp(r->value, "0") != 0 && r->value[0];
        if (ImGui::Checkbox("##v", &on)) set_value(r, on ? "1" : "0");
        break;
    }
    case CIO_UI_RANGE: {
        int v = atoi(r->value);
        if (ImGui::SliderInt("##v", &v, r->lo, r->hi, "%d", ImGuiSliderFlags_AlwaysClamp)) {
            char b[32];
            snprintf(b, sizeof b, "%d", v);
            set_value(r, b);
        }
        break;
    }
    case CIO_UI_TEXT:
        ImGui::InputText("##v", r->value, sizeof r->value);
        break;
    case CIO_UI_SIZE: {
        if (ImGui::BeginCombo("##v", r->value)) {
            int listed = 0;
            for (const char *sz : k_sizes) {
                listed |= !strcmp(sz, r->value);
                if (ImGui::Selectable(sz, !strcmp(sz, r->value))) set_value(r, sz);
            }
            if (!listed) ImGui::Selectable(r->value, true);
            ImGui::EndCombo();
        }
        break;
    }
    case CIO_UI_DISPLAY: {
        char cur[160], b[160];
        int now = atoi(r->value);
        display_name(u, now, cur, sizeof cur);
        if (ImGui::BeginCombo("##v", cur)) {
            for (int i = 0; i <= u->ndisplays || i <= now; i++) {
                display_name(u, i, b, sizeof b);
                if (ImGui::Selectable(b, i == now)) {
                    char v[16];
                    snprintf(v, sizeof v, "%d", i);
                    set_value(r, v);
                }
            }
            ImGui::EndCombo();
        }
        break;
    }
    default: {   // CHOICE
        const char *cur = option_label(r, r->value);
        char other[CIO_UI_VALUE_MAX + 16];
        if (!cur) snprintf(other, sizeof other, "%s (set by hand)", r->value), cur = other;
        if (ImGui::BeginCombo("##v", cur)) {
            for (int i = 0; i < r->option_count; i++) {
                const CioUiOption &o = r->options[i];
                if (ImGui::Selectable(o.label ? o.label : o.value, !strcmp(o.value, r->value))) set_value(r, o.value);
            }
            ImGui::EndCombo();
        }
        break;
    }
    }
    ImGui::PopID();
}

// The rows of one part (basic or advanced), by group in the order the groups first appear.
void rows_part(Ui *u, int advanced) {
    CioUiSettings *s = u->s;
    const char *done[64];
    int ndone = 0;
    for (int i = 0; i < s->row_count; i++) {
        CioUiRow *first = &s->rows[i];
        if (!!first->advanced != advanced) continue;
        const char *g = first->group ? first->group : "";
        int seen = 0;
        for (int k = 0; k < ndone; k++) seen |= !strcmp(done[k], g);
        if (seen || ndone == 64) continue;
        done[ndone++] = g;
        if (*g) ImGui::SeparatorText(g);
        if (!ImGui::BeginTable(g, 2, ImGuiTableFlags_SizingStretchProp)) continue;
        ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthStretch, 0.45f);
        ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch, 0.55f);
        for (int j = i; j < s->row_count; j++) {
            CioUiRow *r = &s->rows[j];
            if (!!r->advanced != advanced || strcmp(r->group ? r->group : "", g)) continue;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::BeginDisabled(r->fixed != NULL);
            ImGui::TextUnformatted(r->label ? r->label : r->key);
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort) && (r->note || r->fixed))
                ImGui::SetTooltip("%s%s%s", r->note ? r->note : "", r->note && r->fixed ? "\n" : "", r->fixed ? r->fixed : "");
            ImGui::TableNextColumn();
            ImGui::BeginDisabled(r->fixed != NULL);
            row_control(u, r);
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort) && (r->note || r->fixed))
                ImGui::SetTooltip("%s%s%s", r->note ? r->note : "", r->note && r->fixed ? "\n" : "", r->fixed ? r->fixed : "");
        }
        ImGui::EndTable();
    }
}

void reset_all(CioUiSettings *s) {
    for (int i = 0; i < s->row_count; i++)
        if (!s->rows[i].fixed) set_value(&s->rows[i], s->rows[i].def);
}

void frame(Ui *u) {
    CioUiSettings *s = u->s;
    ImGuiIO &io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin("settings", NULL, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                       ImGuiWindowFlags_NoBringToFrontOnFocus);
    float line = ImGui::GetFrameHeight();
    // heading: the icon, the game's name and the subtitle
    if (u->icon) {
        float side = line * 2.2f;
        ImGui::Image((ImTextureID)(intptr_t)u->icon, ImVec2(side, side));
        ImGui::SameLine();
    }
    ImGui::BeginGroup();
    ImGui::SetWindowFontScale(1.35f);
    ImGui::TextUnformatted(s->title ? s->title : "Settings");
    ImGui::SetWindowFontScale(1.0f);
    ImGui::TextDisabled("%s", s->subtitle ? s->subtitle : "Settings");
    ImGui::EndGroup();
    ImGui::Spacing();

    // the rows, scrolled above the fixed bottom bar
    float bar = line + ImGui::GetStyle().ItemSpacing.y * 2 + ImGui::GetStyle().WindowPadding.y;
    // (the panel's own padding, so its rows and headings stand off its edges)
    ImGui::BeginChild("rows", ImVec2(0, -bar), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_None);
    rows_part(u, 0);
    int any_advanced = 0;
    for (int i = 0; i < s->row_count; i++) any_advanced |= s->rows[i].advanced;
    if (any_advanced) {
        ImGui::Spacing();
        ImGui::SetNextItemOpen(s->advanced_open != 0, ImGuiCond_Always);
        s->advanced_open = ImGui::CollapsingHeader("Advanced settings");
        if (u->scroll_advanced) ImGui::SetScrollHereY(0.0f), u->scroll_advanced = 0;
        if (s->advanced_open) rows_part(u, 1);
    }
    ImGui::EndChild();

    // the bottom bar
    ImGui::Separator();
    bool show = s->show_at_launch != 0;
    ImGui::BeginDisabled(s->show_at_launch_fixed != NULL);
    if (ImGui::Checkbox("Show this window at launch", &show)) s->show_at_launch = show;
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort))
        ImGui::SetTooltip("%s", s->show_at_launch_fixed ? s->show_at_launch_fixed :
#if defined(__APPLE__)
                                "Hold Option while the game starts to see it again"
#elif defined(_WIN32)
                                "Hold Shift while the game starts to see it again"
#else
                                "Start the game with --launcher to see it again"
#endif
        );
    ImGui::SameLine();
    if (ImGui::Button("Reset to defaults")) reset_all(s);
    float w_play = ImGui::CalcTextSize("Play").x + ImGui::GetStyle().FramePadding.x * 6;
    float w_quit = ImGui::CalcTextSize("Quit").x + ImGui::GetStyle().FramePadding.x * 4;
    ImGui::SameLine(ImGui::GetContentRegionMax().x - w_play - w_quit - ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::Button("Quit", ImVec2(w_quit, 0))) u->result = CIO_UI_QUIT;
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.20f, 0.45f, 0.85f, 1));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.27f, 0.53f, 0.93f, 1));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.38f, 0.75f, 1));
    if (ImGui::Button("Play", ImVec2(w_play, 0)) ||
        (!ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Enter, false) && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup)))
        u->result = CIO_UI_PLAY;
    ImGui::PopStyleColor(3);
    if (u->frame == 1) ImGui::SetKeyboardFocusHere(-1);   // Enter / A plays at once
    ImGui::End();
}

// One test command (CioUiSettings.test) per frame.
void test_step(Ui *u) {
    if (!u->test || !*u->test || u->frame < 3) return;
    const char *end = strchr(u->test, ';');
    size_t n = end ? (size_t)(end - u->test) : strlen(u->test);
    char cmd[640];
    snprintf(cmd, sizeof cmd, "%.*s", (int)(n < sizeof cmd - 1 ? n : sizeof cmd - 1), u->test);
    u->test = end ? end + 1 : u->test + n;
    CioUiSettings *s = u->s;
    if (!strncmp(cmd, "shot ", 5)) snprintf(u->shot, sizeof u->shot, "%s", cmd + 5);
    else if (!strncmp(cmd, "set ", 4)) {
        char *eq = strchr(cmd + 4, '=');
        if (eq) {
            *eq = 0;
            for (int i = 0; i < s->row_count; i++)
                if (!strcmp(s->rows[i].key, cmd + 4) && !s->rows[i].fixed) set_value(&s->rows[i], eq + 1);
        }
    } else if (!strncmp(cmd, "advanced ", 9)) s->advanced_open = atoi(cmd + 9), u->scroll_advanced = s->advanced_open;
    else if (!strcmp(cmd, "reset")) reset_all(s);
    else if (!strcmp(cmd, "play")) u->result = CIO_UI_PLAY;
    else if (!strcmp(cmd, "quit")) u->result = CIO_UI_QUIT;
    else if (*cmd) cio::log("ui: unknown test command '%s'", cmd);
}

void save_shot(Ui *u) {
    SDL_Surface *px = SDL_RenderReadPixels(u->ren, NULL);
    if (!px || !SDL_SaveBMP(px, u->shot)) cio::log("ui: shot %s failed (%s)", u->shot, SDL_GetError());
    else cio::log("ui: shot %s (%dx%d)", u->shot, px->w, px->h);
    SDL_DestroySurface(px);
    u->shot[0] = 0;
}

}  // namespace

extern "C" int cio_ui_settings_run(CioUiSettings *s) {
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        cio::log("ui: no video (%s): no settings window", SDL_GetError());
        return CIO_UI_UNAVAILABLE;
    }
    int pads = SDL_InitSubSystem(SDL_INIT_GAMEPAD);   // ImGui's gamepad navigation (a Steam Deck, a TV)
    Ui u = {};
    u.s = s, u.result = -2, u.test = s->test;
    u.displays = SDL_GetDisplays(&u.ndisplays);
#if defined(__APPLE__)
    SDL_SetHint(SDL_HINT_RENDER_DRIVER, "software");
#endif
    int ret = CIO_UI_UNAVAILABLE;
    u.win = SDL_CreateWindow(s->title ? s->title : "Settings", 720, 700, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN);
    u.ren = u.win ? SDL_CreateRenderer(u.win, NULL) : NULL;
#if defined(__APPLE__)
    SDL_ResetHint(SDL_HINT_RENDER_DRIVER);
#endif
    if (!u.ren) {
        cio::log("ui: no window or renderer (%s): no settings window", SDL_GetError());
    } else {
        SDL_SetWindowMinimumSize(u.win, 560, 420);
        if (s->icon_rgba && s->icon_w > 0 && s->icon_h > 0) {
            SDL_Surface *sf = SDL_CreateSurfaceFrom(s->icon_w, s->icon_h, SDL_PIXELFORMAT_RGBA32, (void *)s->icon_rgba, s->icon_w * 4);
            if (sf) {
                SDL_SetWindowIcon(u.win, sf);
                u.icon = SDL_CreateTextureFromSurface(u.ren, sf);
                if (u.icon) SDL_SetTextureScaleMode(u.icon, SDL_SCALEMODE_LINEAR);
                SDL_DestroySurface(sf);
            }
        }
        u.density = SDL_GetWindowPixelDensity(u.win);
        if (!(u.density > 0)) u.density = 1;
        float scale = SDL_GetWindowDisplayScale(u.win) / u.density;   // Windows and Linux: the monitor's scale in units
        if (!(scale >= 1)) scale = 1;
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO &io = ImGui::GetIO();
        io.IniFilename = NULL, io.LogFilename = NULL;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
        apply_style(scale);
        load_font(16.0f * scale * u.density);
        io.FontGlobalScale = 1.0f / u.density;   // rasterised for the pixels, laid out in window units
        ImGui_ImplSDL3_InitForSDLRenderer(u.win, u.ren);
        ImGui_ImplSDLRenderer3_Init(u.ren);
        SDL_SetWindowSize(u.win, (int)(720 * scale), (int)(700 * scale));
        SDL_SetWindowPosition(u.win, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
        SDL_ShowWindow(u.win);
        // brought to the front for the player; a test run that sets SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0 (SDL's hint, from
        // the environment) leaves the focus where it is
        if (SDL_GetHintBoolean(SDL_HINT_WINDOW_ACTIVATE_WHEN_SHOWN, true)) SDL_RaiseWindow(u.win);
        cio::log("ui: settings window (%s renderer, %d rows)", SDL_GetRendererName(u.ren), s->row_count);
        while (u.result == -2) {
            SDL_Event e;
            // a short wait while a test runs or the pointer hovers; idle the window waits for events
            int got = SDL_WaitEventTimeout(&e, u.test && *u.test ? 16 : 250);
            while (got) {
                ImGui_ImplSDL3_ProcessEvent(&e);
                if (e.type == SDL_EVENT_QUIT || (e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && e.window.windowID == SDL_GetWindowID(u.win)))
                    u.result = CIO_UI_QUIT;
                got = SDL_PollEvent(&e);
            }
            test_step(&u);
            ImGui_ImplSDLRenderer3_NewFrame();
            ImGui_ImplSDL3_NewFrame();
            ImGui::NewFrame();
            frame(&u);
            ImGui::Render();
            SDL_SetRenderScale(u.ren, io.DisplayFramebufferScale.x, io.DisplayFramebufferScale.y);
            SDL_SetRenderDrawColor(u.ren, 28, 31, 36, 255);
            SDL_RenderClear(u.ren);
            ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), u.ren);
            if (u.shot[0]) save_shot(&u);
            SDL_RenderPresent(u.ren);
            u.frame++;
        }
        ret = u.result;
        cio::log("ui: settings window closed: %s", ret == CIO_UI_PLAY ? "play" : "quit");
        ImGui_ImplSDLRenderer3_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
    }
    if (u.icon) SDL_DestroyTexture(u.icon);
    if (u.ren) SDL_DestroyRenderer(u.ren);
    if (u.win) SDL_DestroyWindow(u.win);
    SDL_free(u.displays);
    if (pads) SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
    SDL_QuitSubSystem(SDL_INIT_VIDEO);
    return ret;
}

extern "C" int cio_ui_launch_modifier(void) {
#if defined(__APPLE__)
    // CoreGraphics' CGEventSourceFlagsState, looked up at run time (SDL's AppKit has loaded it): no framework to link,
    // and no window needed yet
    typedef uint64_t (*FlagsFn)(int32_t);
    FlagsFn fn = (FlagsFn)dlsym(RTLD_DEFAULT, "CGEventSourceFlagsState");
    return fn && (fn(0 /* kCGEventSourceStateCombinedSessionState */) & (1ull << 19) /* kCGEventFlagMaskAlternate */) != 0;
#elif defined(_WIN32)
    return (GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0;
#else
    return 0;
#endif
}

#else   // !CIO_SDL: the PS5 has no window

extern "C" int cio_ui_settings_run(CioUiSettings *s) {
    (void)s;
    return CIO_UI_UNAVAILABLE;
}
extern "C" int cio_ui_launch_modifier(void) { return 0; }

#endif
