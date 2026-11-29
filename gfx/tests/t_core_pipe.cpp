// SPDX-License-Identifier: GPL-3.0-or-later
// The pipeline path's policy (gfx/core/pipeline.cpp) without a GPU: the key keeps only what the device cannot set
// dynamically and normalises the rest, pipelines are built off the drawing thread (or on it with sync), the binary
// cache comes back on the next run, and a build that brought a run down is never tried again on that driver.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "t.h"
#include "core/pipeline.h"
#include "platform.h"

using namespace cg;

namespace {

int builds;
void *fake_build(void *, const PipeDesc &d) {
    __atomic_add_fetch(&builds, 1, __ATOMIC_SEQ_CST);
    return (void *)(uintptr_t)(0x1000 + d.program);
}
void fake_destroy(void *, void *) {}
size_t fake_save(void *, void *out, size_t max) {
    const char blob[] = "driver-cache";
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
    T_EQ_U64(st.sync_builds, 1);
    T_CHECK(st.waits >= 1);
    pipelines_free(ps);
    // a run that went down while it built program 11's pipeline (its marker left behind)
    PipeDesc c = a;
    c.program = 11;
    char marker[512];
    snprintf(marker, sizeof marker, "%s/pipeline-building-test-driver.txt", dir);
    FILE *f = fopen(marker, "w");
    fprintf(f, "%016llx\n", (unsigned long long)pipe_hash(c));
    fclose(f);
    builds = 0;
    ps = pipelines_new(be, dir, "test-driver", quiet);
    T_CHECK(pipelines_cache_data(ps, &n) != nullptr && n == 13);   // the last run's cache bytes
    T_CHECK(pipelines_get(ps, c, 1) == nullptr);                   // never built again
    st = pipelines_stats(ps);
    T_EQ_U64(st.faulted, 1);
    T_EQ_U64(builds, 0);
    T_CHECK(pipelines_get(ps, a, 1) != nullptr);
    pipelines_free(ps);
    T_CHECK(access(marker, F_OK) != 0);
}

}   // namespace

int main(void) {
    key();
    char dir[256];
    snprintf(dir, sizeof dir, "%s/t_core_pipe_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    cache_and_faults(dir);
    return T_DONE();
}
