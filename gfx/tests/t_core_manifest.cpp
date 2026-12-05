// SPDX-License-Identifier: GPL-3.0-or-later
// The manifest (gfx/core/manifest.cpp) without a GPU: a draw key's text and back, a program and draw states written,
// deduplicated within a run and across runs, read back with the stage binaries, other versions refused, malformed
// lines skipped, and two runs' manifests merged (their stages along) with nothing added the second time.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <string>

#include "t.h"
#include "core/manifest.h"
#include "core/program.h"
#include "platform.h"
#include "core_window_stubs.h"

using namespace cg;

namespace {

void quiet(const char *) {}

DrawKey key(int variant) {
    DrawKey k;
    memset(&k, 0, sizeof k);
    PipeDesc &d = k.d;
    d.samples = 4, d.polygon = 2, d.ncolor = 3, d.color_fmt[0] = 0x25, d.color_fmt[2] = 0x3b, d.depth_fmt = 0x35;
    d.attr_mask = 0x5, d.attr[0] = CgVattr{0x22, 0, 0}, d.attr[2] = CgVattr{0x25, 12 + (uint32_t)variant, 1};
    d.stride[0] = 16, d.stride[1] = 4, d.divisor[1] = 3;
    d.blend_en = 0x5;
    uint32_t b[6] = {5, 6, 2, 1, 1, 1};
    memcpy(d.blend[0], b, sizeof b), memcpy(d.blend[2], b, sizeof b);
    d.blend[2][5] = 4;
    d.chmask = 0xf0f, d.a2c = 1, d.depth_clamp = 1;
    k.prim = 5, k.store_restart = (uint8_t)(variant & 1);
    return k;
}

void text() {
    for (int v = 0; v < 3; v++) {
        DrawKey a = key(v), b;
        std::string t = drawkey_text(a);
        T_CHECK(drawkey_parse(t.c_str(), &b));
        T_CHECK(memcmp(&a, &b, sizeof a) == 0);
        if (memcmp(&a, &b, sizeof a)) printf("t_core_manifest: %s did not come back\n", t.c_str());
    }
    DrawKey z;
    memset(&z, 0, sizeof z);
    DrawKey back;
    T_CHECK(drawkey_parse(drawkey_text(z).c_str(), &back) && memcmp(&z, &back, sizeof z) == 0);
    T_CHECK(!drawkey_parse("s1 y2", &back));     // no primitive
    T_CHECK(!drawkey_parse("p4 q7", &back));     // an unknown word
    T_CHECK(!drawkey_parse("p4 a20:22.0.0", &back));   // attribute 32
    uint8_t h[16], g[16];
    for (int i = 0; i < 16; i++) h[i] = (uint8_t)(i * 17 + 3);
    T_CHECK(unhex16(hex16(h).c_str(), g) && !memcmp(h, g, 16));
}

Program *program(uint8_t seed, int depth) {
    Program *p = new Program;
    memset(p->hash, seed, 16);
    memset(p->stage_hash, 0, sizeof p->stage_hash);
    p->depth_zero = depth;
    for (int s : {CG_STAGE_VS, CG_STAGE_FS}) {
        StageBin &b = p->st[s];
        b.present = 1, b.stage = (uint32_t)s;
        b.control.assign(0x40 + s, (uint8_t)(seed + s));
        b.code.assign(0x100 + 3 * s, (uint8_t)(seed ^ 0x5a));
        stage_record_key(b, p->stage_hash[s]);
    }
    return p;
}

std::string file(const std::string &path) {
    uint64_t n = 0;
    uint8_t *b = plat_file_read(path.c_str(), &n);
    std::string s(b ? (const char *)b : "", b ? n : 0);
    free(b);
    return s;
}

void write_read(const std::string &dir) {
    Manifest *m = manifest_open(dir.c_str(), quiet);
    T_CHECK(m != nullptr);
    Program *p = program(0x11, 1);
    manifest_program(m, p, 11);
    manifest_program(m, p, 11);   // again: one line
    DrawKey a = key(0), b = key(1);
    manifest_draw(m, p->hash, a);
    manifest_draw(m, p->hash, a);
    manifest_draw(m, p->hash, b);
    uint64_t draws = 0;
    T_EQ_U64(manifest_counts(m, &draws), 1);
    T_EQ_U64(draws, 2);
    manifest_close(m);
    std::string path = dir + "/manifest.txt", first = file(path);
    // A second run with the same or later times keeps the file unchanged.
    m = manifest_open(dir.c_str(), quiet);
    manifest_program(m, p, 11);
    manifest_import_draw(m, p->hash, b, UINT64_MAX);
    T_EQ_U64(manifest_counts(m, &draws), 1);
    manifest_close(m);
    T_CHECK(file(path) == first);
    ManifestData md;
    T_EQ_U64(manifest_read(path.c_str(), &md), 1);
    T_EQ_U64(md.programs.size(), 1);
    T_EQ_U64(md.draws.size(), 2);
    T_EQ_U64(md.malformed, 0);
    if (md.programs.size() == 1) {
        const ManifestProgram &mp = md.programs[0];
        T_CHECK(!memcmp(mp.hash, p->hash, 16));
        T_EQ_U64(mp.depth_zero, 1);
        T_EQ_U64(mp.present, 3);
        uint32_t st = 9;
        std::vector<uint8_t> ctl, code;
        T_CHECK(manifest_stage_load(path.c_str(), mp.stage_hash[CG_STAGE_FS], &st, &ctl, &code));
        T_EQ_U64(st, CG_STAGE_FS);
        T_CHECK(ctl == p->st[CG_STAGE_FS].control && code == p->st[CG_STAGE_FS].code);
    }
    if (md.draws.size() == 2) {
        T_CHECK(!memcmp(md.draws[0].program, p->hash, 16));
        T_CHECK(!memcmp(&md.draws[0].k, &a, sizeof a) && !memcmp(&md.draws[1].k, &b, sizeof b));
    }
    delete p;
    // malformed lines are skipped and counted
    if (FILE *f = fopen(path.c_str(), "ab")) fputs("D 00 p4\nP zz\nX what\n", f), fclose(f);
    ManifestData md2;
    T_EQ_U64(manifest_read(path.c_str(), &md2), 1);
    T_EQ_U64(md2.malformed, 3);
    T_EQ_U64(md2.draws.size(), 2);
}

void mismatched_stage(const std::string &dir) {
    Program *p = program(0x33, 1);
    auto &stage = p->st[CG_STAGE_VS];
    auto *hash = p->stage_hash[CG_STAGE_VS];
    Manifest *m = manifest_open(dir.c_str(), quiet);
    stage.code[0] ^= 1;
    manifest_program(m, p, 1);
    T_EQ_U64(manifest_counts(m, nullptr), 0);
    const std::string binary = dir + "/stages/" + hex16(hash) + ".bin";
    T_CHECK(!plat_file_exists(binary.c_str()));
    stage.code[0] ^= 1;
    manifest_program(m, p, 1);
    T_EQ_U64(manifest_counts(m, nullptr), 1);

    auto bytes = file(binary);
    T_CHECK(!bytes.empty());
    if (!bytes.empty()) {
        bytes.back() ^= 1;
        T_CHECK(plat_file_write(binary.c_str(), bytes.data(), bytes.size()));
        const std::string path = dir + "/manifest.txt";
        uint32_t slot;
        std::vector<uint8_t> ctl, code;
        const char *why = nullptr;
        T_CHECK(!manifest_stage_load(path.c_str(), hash, &slot, &ctl, &code, &why));
        T_CHECK(why && strstr(why, "do not match key"));
        manifest_program(m, p, 1);
        T_CHECK(manifest_stage_load(path.c_str(), hash, &slot, &ctl, &code));
        T_CHECK(code == stage.code);
    }
    manifest_close(m);
    delete p;
}

void versions(const std::string &dir) {
    plat_file_mkdir_p(dir.c_str());
    std::string path = dir + "/manifest.txt";
    const char other[] = "cradlegfx-manifest 2\nP 0\n";
    plat_file_write(path.c_str(), other, sizeof other - 1);
    ManifestData md;
    T_EQ_U64(manifest_read(path.c_str(), &md), 0);
    T_EQ_U64(manifest_read((dir + "/none.txt").c_str(), &md), (uint64_t)-1);
    Manifest *m = manifest_open(dir.c_str(), quiet);   // another version: put aside, a new one begun
    manifest_close(m);
    T_CHECK(plat_file_exists((path + ".old").c_str()));
    T_EQ_U64(manifest_read(path.c_str(), &md), 1);
}

void merge(const std::string &a, const std::string &b, const std::string &out) {
    Manifest *m = manifest_open(b.c_str(), quiet);
    Program *p = program(0x22, 0), *q = program(0x11, 1);
    manifest_program(m, p, 11);
    manifest_program(m, q, 3);   // (the program the first run had too)
    manifest_draw(m, p->hash, key(2));
    manifest_draw(m, q->hash, key(0));
    manifest_close(m);
    std::string in[2] = {a + "/manifest.txt", b + "/manifest.txt"};
    const char *ins[2] = {in[0].c_str(), in[1].c_str()};
    std::string why;
    long added = manifest_merge(out.c_str(), ins, 2, &why);
    T_EQ_U64(added, 5);   // two programs, three draw states
    ManifestData md;
    T_EQ_U64(manifest_read((out + "/manifest.txt").c_str(), &md), 1);
    T_EQ_U64(md.programs.size(), 2);
    T_EQ_U64(md.draws.size(), 3);
    T_CHECK(md.programs.size() == 2 && md.programs[0].first_ms == 3 && md.programs[1].first_ms == 11);
    uint32_t st;
    std::vector<uint8_t> ctl, code;
    T_CHECK(manifest_stage_load((out + "/manifest.txt").c_str(), p->stage_hash[CG_STAGE_VS], &st, &ctl, &code));
    T_CHECK(code == p->st[CG_STAGE_VS].code);
    T_CHECK(manifest_stage_load((out + "/manifest.txt").c_str(), q->stage_hash[CG_STAGE_FS], &st, &ctl, &code));
    T_EQ_U64(manifest_merge(out.c_str(), ins, 2, &why), 0);   // again: nothing new
    delete p;
    delete q;
}

void opening(const std::string &dir) {
    plat_file_mkdir_p(dir.c_str());
    std::string path = dir + "/manifest.txt";
    Program *p = program(1, 0);
    std::string prog = "P " + hex16(p->hash) + " 0 0:" + hex16(p->stage_hash[0]) + " 1:" + hex16(p->stage_hash[1]);
    std::string draw = "D " + hex16(p->hash) + " " + drawkey_text(key(0));
    std::string old = "cradlegfx-manifest 1\n" + prog + "\n" + draw + "\n";
    plat_file_write(path.c_str(), old.data(), old.size());
    ManifestData legacy;
    T_CHECK(manifest_read(path.c_str(), &legacy) == 1);
    T_CHECK(manifest_plan(legacy, true, 120000).empty());
    T_CHECK(manifest_plan(legacy, false, 0).size() == 2);
    Manifest *m = manifest_open(dir.c_str(), quiet);
    manifest_import_draw(m, p->hash, key(0), 250);
    manifest_import_draw(m, p->hash, key(0), 200);
    manifest_import_draw(m, p->hash, key(0), 201);
    manifest_import_draw(m, p->hash, key(1), 301);
    manifest_program(m, p, 200);
    Program *q = program(2, 0);
    manifest_program(m, q, 300);
    manifest_close(m);
    ManifestData md;
    T_CHECK(manifest_read(path.c_str(), &md) == 1 && md.malformed == 0);
    T_CHECK(md.programs.size() == 2 && md.draws.size() == 2);
    auto plan = manifest_plan(md, true, 301);
    T_CHECK(plan.size() == 3);
    if (plan.size() == 3) {
        T_CHECK(!plan[0].draw && plan[0].first_ms == 200);
        T_CHECK(plan[1].draw && plan[1].index == 0 && plan[1].first_ms == 200);
        T_CHECK(!plan[2].draw && plan[2].first_ms == 300);
    }
    T_CHECK(manifest_plan(md, true, 200).empty());
    // A real draw after replay can still improve its source time.
    m = manifest_open(dir.c_str(), quiet);
    manifest_import_draw(m, p->hash, key(2), UINT64_MAX);
    manifest_draw(m, p->hash, key(2));
    manifest_close(m);
    ManifestData observed;
    T_CHECK(manifest_read(path.c_str(), &observed) == 1);
    T_CHECK(observed.draws.size() == 3 && observed.draws[2].first_ms < UINT64_MAX);
    delete p;
    delete q;
}

}   // namespace

int main(void) {
    text();
    char dir[256];
    snprintf(dir, sizeof dir, "%s/t_core_manifest_%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    std::string d(dir);
    write_read(d + "/a");
    opening(d + "/opening");
    versions(d + "/v");
    mismatched_stage(d + "/mismatch");
    merge(d + "/a", d + "/b", d + "/out");
    return T_DONE();
}
