// SPDX-License-Identifier: GPL-3.0-or-later
// The manifest (manifest.cpp; gfx/core/README.md, "Offline prebuild"): what the core was asked to build, kept
// device-independently so a run on one machine (a Mac, a Windows PC) can feed a prebuild for another driver (the PS5's
// RADV): every program (its stages' binaries by content hash, and the depth mode, the one translation input that is
// not the host's) and every draw state a pipeline was made or would have been made for, before the device's
// normalisation. One text file in the core's cache dir, append-only and deduplicated, its stages beside it.
//
//   <cache_dir>/manifest.txt        "cradlegfx-manifest 1" first, then one line a program or draw state:
//     P <program> <depth: 1 near-is-zero, 0 -1..1> <stage>:<stage hash> ...
//     D <program> p<prim> [R] s<samples> y<polygon> [c<fmt>,...] [z<fmt>] [a<k>:<fmt>.<offset>.<stream>]...
//       [t<stream>:<stride>.<divisor>]... [b<target>:<6 blend words>]... [m<channel mask>] [A] [C]
//     (numbers in hex; R: the geometry emulation's storing draw restarts, A: alpha to coverage, C: depth clamp)
//   <cache_dir>/stages/<stage hash>.bin   "CGSTAGE1", stage, control and code sizes (u32 each, 4 words), the bytes
//
// Optional "#first-ms <decimal> <entire P or D line>" comments record the earliest guest request.
// Lines are merged by union, times by minimum. Untimed entries are eligible for a full prebuild.
#pragma once
#include <string>
#include <vector>

#include "pipeline.h"

namespace cg {

struct Program;

struct Manifest;
// The manifest of a cache dir (made when missing); NULL without one
Manifest *manifest_open(const char *cache_dir, void (*log)(const char *line));
void manifest_close(Manifest *m);   // writes what is pending
// Records a program (its stage binaries and its line): the build thread, before its translation
uint64_t manifest_elapsed_ms(const Manifest *m);
bool manifest_program(Manifest *m, const Program *p, uint64_t first_ms);
// Records a program built from raw stages (its stage binaries and its line) without translating it.
bool manifest_record_program(Manifest *m, const CgStageCode *stages, int n, int depth_zero);
bool manifest_store_stages(const char *dir, const Program *p, void (*log)(const char *));
std::string manifest_program_text(const Program *p);
// Records a draw state of the program with this hash (the drawing thread: a lookup; new lines wait for a flush)
void manifest_draw(Manifest *m, const uint8_t program[16], const DrawKey &k);
// Replay carries the source time and leaves the live draw lookup untouched.
void manifest_import_draw(Manifest *m, const uint8_t program[16], const DrawKey &k, uint64_t first_ms);
// Appends the pending lines to the file (at most once a second unless now)
void manifest_flush(Manifest *m, int now);
uint64_t manifest_counts(Manifest *m, uint64_t *draws);   // the programs and draw states it holds

// ---- reading and merging (the prebuild, the tool)
struct ManifestProgram {
    uint64_t first_ms;
    uint8_t hash[16];
    int depth_zero;
    uint16_t present;                      // stages it has (bit CG_STAGE_*, CG_STAGE_MESH_PRIMITIVES)
    uint8_t stage_hash[CG_PROG_SLOTS][16];
};
struct ManifestDraw {
    uint64_t first_ms;
    uint8_t program[16];
    DrawKey k;
};
struct ManifestData {
    std::vector<ManifestProgram> programs;
    std::vector<ManifestDraw> draws;
    int malformed = 0;                     // lines it could not read (skipped)
};
struct ManifestItem {
    uint64_t first_ms;
    size_t index;
    bool draw;
};
// Full replay keeps file order within each kind. Opening replay orders both kinds together.
std::vector<ManifestItem> manifest_plan(const ManifestData &data, bool opening, uint64_t until_ms);
// 1 read; 0 not a manifest of this version; -1 not readable
int manifest_read(const char *path, ManifestData *out);
// The binary of a stage (from the stages folder beside the manifest at path): 1 when verified against its key
int manifest_stage_load(const char *manifest_path, const uint8_t hash[16], uint32_t *stage, std::vector<uint8_t> *control,
                        std::vector<uint8_t> *code, const char **why = nullptr);
// The union of the manifests at in[0..n) into out_dir's (made when missing), their stage binaries copied; the lines
// added, -1 when out_dir's cannot be written
long manifest_merge(const char *out_dir, const char *const *in, int n, std::string *why);

// Write a filtered copy, retaining only programs with verified, non-excluded stages and their draw states.
bool manifest_sanitize(const char *path, const char *out_dir, const std::vector<std::string> &excluded,
                       size_t &programs, size_t &draws, std::string &why);

// The draw key's line text (after "D <program> ") and back; 0 when the text is not one
std::string drawkey_text(const DrawKey &k);
int drawkey_parse(const char *text, DrawKey *k);
std::string hex16(const uint8_t h[16]);
int unhex16(const char *s, uint8_t h[16]);

}   // namespace cg
