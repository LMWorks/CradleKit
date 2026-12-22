// SPDX-License-Identifier: GPL-3.0-or-later
// The pipeline path's policy (gfx/core/pipeline.cpp) without a GPU: the key keeps only what the device cannot set
// dynamically and normalises the rest, pipelines are built off the drawing thread (or on it with sync), the binary
// cache comes back on the next run, and a build that brought a run down is never tried again on that driver. Stand-ins:
// one key for every vertex layout, their own Pipelines that never writes the cache file, counted in the real one's.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <string>

#include "t.h"
#include "core/pipeline.h"
#include "core/program.h"
#include "core_window_stubs.h"
#include "platform.h"

using namespace cg;

namespace {

int builds;
void *fake_build(void *, const PipeDesc &d, int *hit) {
    *hit = d.program == 9 ? 1 : 0;
    __atomic_add_fetch(&builds, 1, __ATOMIC_SEQ_CST);
    return (void *)(uintptr_t)(0x1000 + d.program);
}
void fake_destroy(void *, void *) {}
size_t fake_save(void *, void *out, size_t max) {
    const char blob[] = "driver-cache";
    if (!out) return sizeof blob;   // (its size)
    if (max < sizeof blob) return 0;
    memcpy(out, blob, sizeof blob);
    return sizeof blob;
}
void quiet(const char *) {}

PipeDesc base() {
    PipeDesc d;
    memset(&d, 0, sizeof d);
    d.program = 7, d.topo_class = 2, d.samples = 1, d.ncolor = 2, d.color_fmt[0] = 0x25, d.color_fmt[1] = 0x25;
    d.attr_mask = 3, d.attr[0] = CgVattr{0x22, 0, 0}, d.attr[1] = CgVattr{0x25, 12, 0}, d.stride[0] = 24;
    d.blend_en = 1, d.chmask = 0xff;
    for (int i = 0; i < CG_MAX_COLOR; i++) {
        uint32_t b[6] = {5, 6, 2, 1, 1, 1};
        memcpy(d.blend[i], b, sizeof b);
    }
    return d;
}

// The key: dynamic state normalised away; static state kept; dead state (disabled blends, attachments the pass
// lacks, attributes the program does not read) never splits it
void key() {
    PipeDesc a = base(), b = base();
    b.blend_en = 3, b.chmask = 0x0f, b.polygon = 1, b.a2c = 1, b.attr[0].offset = 4;
    pipe_normalize(&a, 0, 3), pipe_normalize(&b, 0, 3);
    T_CHECK(pipe_hash(a) == pipe_hash(b));           // a device that sets all of it dynamically: one pipeline
    a = base(), b = base();
    b.blend_en = 3;
    pipe_normalize(&a, PS_BLEND | PS_VERTEX, 3), pipe_normalize(&b, PS_BLEND | PS_VERTEX, 3);
    T_CHECK(pipe_hash(a) != pipe_hash(b));           // KosmicKrisp: blend enables are in the key
    a = base(), b = base();
    b.blend[3][0] = 9;                               // attachment 3's equation: its blend is off
    b.attr[5] = CgVattr{0x25, 0, 3}, b.attr_mask |= 1 << 5, b.stride[3] = 16;   // an attribute the program does not read
    b.color_fmt[4] = 0x25;                           // past the pass's attachments
    pipe_normalize(&a, PS_BLEND | PS_VERTEX | PS_WRITE_MASK, 3), pipe_normalize(&b, PS_BLEND | PS_VERTEX | PS_WRITE_MASK, 3);
    T_CHECK(pipe_hash(a) == pipe_hash(b));
    b.attr[0].offset = 4;                            // a read attribute's layout: another pipeline
    T_CHECK(pipe_hash(a) != pipe_hash(b));
    // an integer attachment never blends (NVN ignores it there, Vulkan forbids it): its enable and equation are dead
    a = base(), b = base();
    a.color_fmt[0] = b.color_fmt[0] = 0x03;          // R8UI
    a.color_fmt[1] = b.color_fmt[1] = 0x09;          // R16I
    a.blend_en = 0, b.blend_en = 3;
    pipe_normalize(&a, PS_BLEND | PS_VERTEX, 3), pipe_normalize(&b, PS_BLEND | PS_VERTEX, 3);
    T_CHECK(b.blend_en == 0);
    T_CHECK(pipe_hash(a) == pipe_hash(b));
    b = base(), b.color_fmt[1] = 0x03, b.blend_en = 3;   // mixed: the float attachment 0 keeps its blend
    pipe_normalize(&b, PS_BLEND | PS_VERTEX, 3);
    T_CHECK(b.blend_en == 1);
}

void cache_and_faults(const char *dir) {
    PipeBackend be = {nullptr, fake_build, fake_destroy, fake_save};
    builds = 0;
    Pipelines *ps = pipelines_new(be, dir, "test-driver", quiet);
    size_t n = 1;
    T_CHECK(pipelines_cache_data(ps, &n) == nullptr && n == 0);
    PipeDesc a = base();
    pipe_normalize(&a, PS_VERTEX, 3);
    void *p = pipelines_get(ps, a, 0);              // not built yet: the draw waits (the build thread has it)
    for (int i = 0; i < 2000 && !p; i++) plat_sleep_ns(1000000), p = pipelines_get(ps, a, 0);
    T_CHECK(p == (void *)(uintptr_t)0x1007);
    PipeDesc b = a;
    b.program = 9;
    T_CHECK(pipelines_get(ps, b, 1) == (void *)(uintptr_t)0x1009);   // sync: built here
    PipeStats st = pipelines_stats(ps);
    T_EQ_U64(st.built, 2);
    T_EQ_U64(st.cache_hits, 1);    // the driver's creation feedback: program 9's from its cache, 7's compiled
    T_EQ_U64(st.cache_misses, 1);
    T_EQ_U64(st.sync_builds, 1);
    T_CHECK(st.waits >= 1);
    // A stale file with this writer's temporary name must not block the cache save.
    const std::string tmp = std::string(dir) + "/pipelines-test-driver.bin." + std::to_string(plat_process_id()) +
                            "." + std::to_string(plat_thread_id()) + ".tmp";
    T_CHECK(plat_file_write(tmp.c_str(), "stale", 5));
    pipelines_free(ps);
    T_CHECK(!plat_file_exists(tmp.c_str()));
    // A run that went down while it built c: its marker is left behind, with the key of the shaders and the state.
    PipeDesc c = a;
    c.program = 11;
    uint8_t stages[32] = {};
    const auto stable = pipeline_key(c, stages);
    const unsigned long long fault = stable[0] ^ stable.back();
    char marker[512], old_marker[512];
    snprintf(marker, sizeof marker, "%s/pipeline-building-test-driver.t77.txt", dir);
    snprintf(old_marker, sizeof old_marker, "%s/pipeline-building-test-driver.txt", dir);
    auto leave = [&](const char *path, const char *format) {
        FILE *f = fopen(path, "w");
        fprintf(f, format, fault, fault);
        fclose(f);
    };
    // Once (here in the form of older versions, the run-local key first): a suspect, built again, and no suspect
    // any more once the build returned.
    leave(old_marker, "0123456789abcdef %016llx\n");
    builds = 0;
    ps = pipelines_new(be, dir, "test-driver", quiet);
    T_CHECK(pipelines_cache_data(ps, &n) != nullptr && n == 13);   // the last run's cache bytes
    T_CHECK(access(old_marker, F_OK) != 0);
    T_CHECK(pipelines_get(ps, c, 1, stages) != nullptr);
    T_EQ_U64(pipelines_stats(ps).faulted, 0);
    pipelines_free(ps);
    leave(marker, "%016llx\n");
    ps = pipelines_new(be, dir, "test-driver", quiet);
    T_CHECK(pipelines_get(ps, c, 1, stages) != nullptr);
    pipelines_free(ps);
    // Twice with no build of it returning between: never built again, whatever id its program has in a run.
    leave(marker, "%016llx\n");
    pipelines_free(pipelines_new(be, dir, "test-driver", quiet));
    leave(marker, "%016llx\n");
    builds = 0;
    ps = pipelines_new(be, dir, "test-driver", quiet);
    T_CHECK(access(marker, F_OK) != 0);
    c.program++;
    T_CHECK(pipelines_get(ps, c, 1, stages) == nullptr);
    T_CHECK(pipelines_cold_begin(ps, pipeline_key(c, stages), c) == PrebuildPipeline::Faulted);
    T_EQ_U64(pipelines_stats(ps).faulted, 2);
    T_EQ_U64(builds, 0);
    T_CHECK(pipelines_get(ps, a, 1) != nullptr);
    pipelines_free(ps);
    for (const char *name : {"pipeline-cold-faults-test-driver.txt", "pipeline-suspects-test-driver.txt"}) {
        char path[512];
        snprintf(path, sizeof path, "%s/%s", dir, name);
        remove(path);
    }
}

void log_routing(const char *dir) {
    std::string first_log, second_log;
    auto record = [](void *self, const char *line) { static_cast<std::string *>(self)->append(line).append("\n"); };
    auto fail_build = [](void *, const PipeDesc &, int *) -> void * { return nullptr; };
    const PipeBackend first_be = {&first_log, fail_build, fake_destroy, fake_save, record};
    const PipeBackend second_be = {&second_log, fail_build, fake_destroy, fake_save, record};
    Pipelines *first = pipelines_new(first_be, dir, "test-log-first", nullptr);
    Pipelines *second = pipelines_new(second_be, dir, "test-log-second", nullptr);
    T_CHECK(first_log.find("(test-log-first)") != std::string::npos);
    T_CHECK(second_log.find("(test-log-second)") != std::string::npos);
    first_log.clear();
    second_log.clear();

    PipeDesc d = base();
    d.program = 31;
    T_CHECK(pipelines_get(first, d, 1) == nullptr);
    T_CHECK(first_log.find("of program 31 could not be made") != std::string::npos);
    T_CHECK(second_log.empty());
    first_log.clear();

    d.program = 32;
    T_CHECK(pipelines_get(second, d, 1) == nullptr);
    T_CHECK(second_log.find("of program 32 could not be made") != std::string::npos);
    T_CHECK(first_log.empty());
    second_log.clear();

    pipelines_free(first);
    T_CHECK(first_log.find("pipelines (at the end)") != std::string::npos);
    T_CHECK(first_log.find("13 bytes of the driver's cache saved") != std::string::npos);
    T_CHECK(second_log.empty());
    first_log.clear();

    d.program = 33;
    T_CHECK(pipelines_get(second, d, 1) == nullptr);
    T_CHECK(second_log.find("of program 33 could not be made") != std::string::npos);
    pipelines_free(second);
    T_CHECK(second_log.find("pipelines (at the end)") != std::string::npos);
    T_CHECK(second_log.find("13 bytes of the driver's cache saved") != std::string::npos);
    T_CHECK(first_log.empty());

    const std::string path = std::string(dir) + "/pipeline-stderr.txt";
    FILE *capture = fopen(path.c_str(), "w+");
    T_CHECK(capture != nullptr);
    if (!capture) return;
    fflush(stderr);
    const int saved_stderr = dup(STDERR_FILENO);
    T_CHECK(saved_stderr >= 0);
    if (saved_stderr >= 0) {
        const int redirected = dup2(fileno(capture), STDERR_FILENO);
        T_CHECK(redirected >= 0);
        if (redirected >= 0) {
            const PipeBackend be = {nullptr, fail_build, fake_destroy, fake_save};
            Pipelines *ps = pipelines_new(be, dir, "test-log-stderr", nullptr);
            d.program = 34;
            void *result = pipelines_get(ps, d, 1);
            pipelines_free(ps);
            fflush(stderr);
            T_CHECK(dup2(saved_stderr, STDERR_FILENO) >= 0);

            rewind(capture);
            char buf[2048];
            buf[fread(buf, 1, sizeof buf - 1, capture)] = '\0';
            T_CHECK(result == nullptr);
            T_CHECK(strstr(buf, "of program 34 could not be made") != nullptr);
            T_CHECK(strstr(buf, "pipelines (at the end)") != nullptr);
        }
        close(saved_stderr);
    }
    fclose(capture);
    remove(path.c_str());
}

// Stand-ins: every vertex layout of a key has one stand-in, which is not the real pipeline of any layout; their
// Pipelines builds on its own thread, keeps no cache file and its counts go into the real one's log line
std::string lines;
void keep(const char *l) { lines += l, lines += "\n"; }
void standins(const char *dir) {
    PipeDesc a = base(), b = base();
    b.attr[0].offset = 4, b.stride[0] = 32;   // another vertex layout
    pipe_normalize(&a, PS_VERTEX | PS_BLEND, 3), pipe_normalize(&b, PS_VERTEX | PS_BLEND, 3);
    T_CHECK(pipe_hash(a) != pipe_hash(b));
    PipeDesc sa = a, sb = b;
    pipe_standin(&sa), pipe_standin(&sb);
    T_CHECK(pipe_hash(sa) == pipe_hash(sb));          // one stand-in for both layouts
    T_CHECK(pipe_hash(sa) != pipe_hash(a));
    T_CHECK(sa.attr_mask == 0 && sa.stride[0] == 0 && sa.standin == 1);
    PipeDesc c = a;
    c.blend_en = 3;                                   // state the device keeps in the key: another stand-in
    pipe_standin(&c);
    T_CHECK(pipe_hash(c) != pipe_hash(sa));
    PipeBackend be = {nullptr, fake_build, fake_destroy, fake_save};
    lines.clear();
    Pipelines *real = pipelines_new(be, dir, "test-standins", keep);
    Pipelines *st = pipelines_new(be, dir, "test-standins-standins", keep, 1, false);
    pipelines_set_standins(real, st);
    T_CHECK(pipelines_get(st, sa, 1) != nullptr);     // (with sync: built here)
    T_CHECK(pipelines_get(st, sb, 1) == pipelines_get(st, sa, 1));
    pipelines_standin_draws(real, 2);
    PipeStats ss = pipelines_stats(st);
    T_EQ_U64(ss.built, 1);
    T_EQ_U64(ss.cache_misses, 1);                     // (fake_build: compiled unless program 9)
    pipelines_stop(st);
    pipelines_free(real);
    pipelines_free(st);
    char bin[512];
    snprintf(bin, sizeof bin, "%s/pipelines-test-standins-standins.bin", dir);
    T_CHECK(access(bin, F_OK) != 0);                  // the stand-ins' Pipelines writes no cache file
    snprintf(bin, sizeof bin, "%s/pipelines-test-standins.bin", dir);
    T_CHECK(access(bin, F_OK) == 0);
    T_CHECK(lines.find("stand-ins: 1 built (1 compiled, 0 failed), 2 draws drawn by one") != std::string::npos);
    if (lines.find("stand-ins: 1 built") == std::string::npos) printf("%s", lines.c_str());
}

// Empties the folder: a process id is reused (often on Windows), and a run's folder keeps its cache and fault files
const char *clear_dir;
int clear_one(const char *name, void *) {
    plat_file_delete((std::string(clear_dir) + "/" + name).c_str());
    return 1;
}
void clear(const char *dir) {
    clear_dir = dir;
    plat_file_list(dir, "", clear_one, nullptr);
}

// The drawing thread's front cache: a ready key found again without a build, another key asked of the set, and a
// dropped program's pipeline never handed out again
void front(const char *dir) {
    PipeBackend be = {nullptr, fake_build, fake_destroy, fake_save};
    builds = 0;
    Pipelines *ps = pipelines_new(be, dir, "test-front", quiet);
    PipeFront *f = pipe_front_new();
    PipeDesc a = base();
    a.program = 21;
    T_CHECK(pipelines_get_front(ps, f, a, 1) == (void *)(uintptr_t)0x1015);
    T_CHECK(builds == 1);
    uint64_t hits = pipelines_stats(ps).hits;
    T_CHECK(pipelines_get_front(ps, f, a, 1) == (void *)(uintptr_t)0x1015);
    T_CHECK(builds == 1 && pipelines_stats(ps).hits == hits + 1);   // (found in front: counted as a hit)
    PipeDesc b = a;
    b.stride[0] = 32;
    T_CHECK(pipelines_get_front(ps, f, b, 1) == (void *)(uintptr_t)0x1015);
    T_CHECK(builds == 2);                                            // another key: built, not taken from front
    pipelines_drop_program(ps, 21);
    T_CHECK(pipelines_get_front(ps, f, a, 1) == (void *)(uintptr_t)0x1015);
    T_CHECK(builds == 3);                                            // dropped: built again, the old one not reused
    uint8_t stages[32] = {};
    PipeDesc cold = a;
    cold.program = 23;
    const auto warmed = pipeline_key(cold, stages);
    T_CHECK(pipelines_cold_begin(ps, warmed, cold) == PrebuildPipeline::Build);
    pipelines_cold_result(ps, warmed, (void *)(uintptr_t)0x1017, 0, 1);
    T_CHECK(pipelines_get_front(ps, f, cold, 0, stages) == (void *)(uintptr_t)0x1017);
    T_CHECK(pipelines_get_front(ps, f, cold, 0, stages) == (void *)(uintptr_t)0x1017);
    T_EQ_U64(builds, 4);
    T_EQ_U64(pipelines_stats(ps).restored, 1);
    T_CHECK(pipelines_cold_begin(ps, warmed, cold) == PrebuildPipeline::AlreadyRequested);

    struct Request {
        Pipelines *ps;
        PipeDesc desc;
        const uint8_t *stages;
        void *result = nullptr;
    } request{ps, cold, stages};
    request.desc.program = 24;
    const auto racing = pipeline_key(request.desc, stages);
    // Make this a distinct normalized state even though the shader key is reused.
    request.desc.stride[0]++;
    const auto separate = pipeline_key(request.desc, stages);
    T_CHECK(racing != separate);
    T_CHECK(pipelines_cold_begin(ps, separate, request.desc) == PrebuildPipeline::Build);
    PlatThread *thread = plat_thread_new([](void *user) {
        auto &r = *static_cast<Request *>(user);
        r.result = pipelines_get(r.ps, r.desc, 0, r.stages);
    }, &request, "prebuild-request");
    T_CHECK(thread);
    for (int n = 0; thread && !pipelines_stats(ps).prebuild_waits && n < 1000; n++) plat_sleep_ms(1);
    T_EQ_U64(pipelines_stats(ps).prebuild_waits, 1);
    void *handed_off = (void *)(uintptr_t)0x2099;
    pipelines_cold_result(ps, separate, handed_off, 0, 1);
    if (thread) plat_thread_join(thread);
    T_CHECK(request.result == handed_off);
    T_EQ_U64(builds, 4);
    PipeDesc c = a;
    c.program = 22;
    for (int i = 0; i < 2000; i++) {                                 // many keys through the same slots
        c.stride[1] = (uint32_t)i;
        T_CHECK(pipelines_get_front(ps, f, c, 1) == (void *)(uintptr_t)0x1016);
    }
    T_CHECK(pipelines_get_front(ps, f, a, 1) == (void *)(uintptr_t)0x1015);
    pipe_front_free(f);
    pipelines_free(ps);
}

void compact_front() {
    uintptr_t serial = 0x2000;
    PipeBackend be{&serial, [](void *user, const PipeDesc &, int *) -> void * {
        return (void *)++*static_cast<uintptr_t *>(user);
    }, fake_destroy, nullptr};
    Pipelines *ps = pipelines_new(be, nullptr, "test-compact", quiet);
    Pipelines *standins = pipelines_new(be, nullptr, "test-compact-standins", quiet);
    PipeFront *full = pipe_front_new();
    PipeFront *full_standins = pipe_front_new();
    PipeCompactFront compact;
    Pass pass{};
    pass.ncolor = 2, pass.has_color[0] = pass.has_color[1] = 1;
    pass.color[0].img.format = 0x22, pass.color[0].view.format = 0x25;
    pass.color[1].img.format = 0x25;
    PipeDesc d = base();
    const auto lookup = [&](bool standin = false) {
        PipeDesc legacy = d;
        if (standin) pipe_standin(&legacy);
        pipe_normalize(&legacy, 0, 3);
        Pipelines *set = standin ? standins : ps;
        PipeFront *front = standin ? full_standins : full;
        const PipeFormats formats = pipe_formats(pass);
        uint64_t wait_ns = 0;
        void *actual = pipelines_get_compact(set, compact, formats, d.program, d.topo_class, d.variant, standin, 1, &wait_ns);
        T_CHECK(actual);
        T_CHECK(actual == pipelines_get_front(set, front, legacy, 1));
        const uint64_t before_hit = wait_ns;
        T_CHECK(actual == pipelines_get_compact(set, compact, formats, d.program, d.topo_class, d.variant, standin, 1, &wait_ns));
        T_EQ_U64(wait_ns, before_hit);
        return actual;
    };
    void *initial = lookup();
    d.a2c = 1, d.depth_clamp = 1, d.stride[0] = 64;
    T_CHECK(lookup() == initial);   // dynamic state leaves the same descriptor
    pass.color[1].img.format = d.color_fmt[1] = 0x22;
    void *color = lookup();         // same compact slot index, different key
    T_CHECK(color != initial);
    pass.has_color[1] = 0, d.color_fmt[1] = 0;
    void *hole = lookup();
    T_CHECK(hole != color);
    pass.ncolor = d.ncolor = 1;
    void *count = lookup();
    T_CHECK(count != hole);
    pass.has_depth = 1, pass.depth.img.format = 0x2a, pass.depth.view.format = d.depth_fmt = 0x2b;
    void *depth = lookup();
    T_CHECK(depth != count);
    d.topo_class = 1;
    void *topo = lookup();
    T_CHECK(topo != depth);
    d.variant = PIPE_VARIANT_MESH;
    void *variant = lookup();
    T_CHECK(variant != topo);
    d.program += 1;
    void *program = lookup();
    T_CHECK(program != variant);
    T_CHECK(lookup(true) != program);
    pipelines_drop_program(ps, d.program);
    T_CHECK(lookup() != program);
    pipe_front_free(full_standins);
    pipe_front_free(full);
    pipelines_free(standins);
    pipelines_free(ps);
}

void fragment_variant_key() {
    StageBin stage;
    stage.info.nan_guard_masked = 1;
    uint32_t fmt_a[CG_MAX_COLOR] = {0x25, 0, 0, 0, 0, 0, 0, 0x03};   // slot 0 float, slot 7 R8UI
    uint32_t fmt_b[CG_MAX_COLOR] = {0x25, 0x25, 0, 0, 0, 0, 0, 0};   // slots 0 and 1 float
    const FragmentVariant a = fragment_variant(stage, fmt_a, 0, false);   // guard = 1, types[7] = 2
    const FragmentVariant b = fragment_variant(stage, fmt_b, 0, false);   // guard = 3, types[7] = 0
    T_CHECK(a.guard == 1 && a.types[7] == 2);
    T_CHECK(b.guard == 3 && b.types[7] == 0);
    T_CHECK(a.key != 0 && b.key != 0 && a.key != b.key);
    // Also check signed int on slot 7 (types[7] = 1, guard = 2) vs float slots 0 and 1 (types[7] = 0, guard = 3).
    uint32_t fmt_c[CG_MAX_COLOR] = {0, 0x25, 0, 0, 0, 0, 0, 0x0c};
    const FragmentVariant c = fragment_variant(stage, fmt_c, 0, false);
    T_CHECK(c.guard == 2 && c.types[7] == 1);
    T_CHECK(c.key != b.key && c.key != a.key);
}

}   // namespace

int main(void) {
    key();
    fragment_variant_key();
    char dir[256];
    snprintf(dir, sizeof dir, "%s/t_core_pipe_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    clear(dir);
    cache_and_faults(dir);
    log_routing(dir);
    standins(dir);
    front(dir);
    compact_front();
    clear(dir);
    rmdir(dir);
    return T_DONE();
}
