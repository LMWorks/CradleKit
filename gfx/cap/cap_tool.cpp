// SPDX-License-Identifier: GPL-3.0-or-later
// The command lines: cg_cap_tool_main (info, verify, dump, images: no renderer needed) and cg_cap_replay_main (the
// replay driver, given a renderer's adapter). A runtime exposes them as e.g. `game --cap info FILE` and
// `game --replay FILE`; t_cap_roundtrip runs both with the mock renderer.
#include <stdlib.h>

#include <algorithm>
#include <string>
#include <vector>

#include "cap_int.h"

namespace {

int usage() {
    fprintf(stderr,
            "usage: cap info CAPTURE        frames, records, procs, threads, memory and journal sizes\n"
            "       cap verify CAPTURE      read every chunk and check its checksum (exit 1 when damaged)\n"
            "       cap dump CAPTURE [N]    the first N calls (default 200) as text\n"
            "       cap images CAPTURE DIR  the presented images the capture holds, as PNG\n");
    return 2;
}

struct Counts {
    uint64_t by_type[CAP_R_COUNT] = {0}, bytes[CAP_R_COUNT] = {0};
    uint64_t pages = 0, calls = 0, journal = 0, raw = 0, frames = 0, images = 0;
    // stored (compressed) bytes, shared out among the records of each chunk by their raw sizes: [0] the capture's
    // start (memory snapshot, journal, GPU state, up to frame 0's first call), [1] the frames
    double stored[2][CAP_R_COUNT] = {{0}};
    double journal_stored = 0;
    std::vector<uint64_t> journal_by_proc;
};

// The stored length of the chunk at off (its header), 0 when unreadable.
uint64_t chunk_stored(PlatFile *f, uint64_t off) {
    CapChunkHdr h;
    if (!f || plat_file_pread(f, &h, sizeof h, off) != (int64_t)sizeof h || h.magic != CAP_CHUNK_MAGIC) return 0;
    return sizeof h + h.stored_len;
}

const char *rec_name(uint16_t t) {
    static const char *const n[] = {"?", "meta", "proc", "thread", "objtype", "region", "pages", "refs", "zero", "live",
                                    "call", "ret", "frame", "image", "gpumem", "note", "stats", "journal", "end", "gpures", "pdelta"};
    return t < sizeof n / sizeof n[0] ? n[t] : "?";
}

int scan(const char *path, int salvage, Counts *c, FILE *text, uint64_t max_calls) {
    const char *why = nullptr;
    CapReader *r = cap_r_open(path, salvage ? CAP_RD_SALVAGE : 0, &why);
    if (!r) {
        fprintf(stderr, "cap: %s: %s\n", path, why ? why : "cannot read");
        return 1;
    }
    std::vector<std::string> names;
    CapRec rec;
    int got;
    PlatFile *raw_file = plat_file_open(path);
    // the records of the chunk being read: type, raw bytes, section, journal call (shared out when the chunk ends)
    struct Part { uint16_t type; uint32_t len; int section, journal; };
    std::vector<Part> parts;
    uint64_t cur_chunk = UINT64_MAX;
    int section = 0, journal_open = 0;
    auto share = [&]() {
        if (parts.empty()) return;
        double total = 0;
        for (const Part &p : parts) total += p.len + 8.0;
        double stored = (double)chunk_stored(raw_file, cur_chunk);
        for (const Part &p : parts) {
            double k = stored * (p.len + 8.0) / total;
            c->stored[p.section][p.type] += k;
            if (p.journal) c->journal_stored += k;
        }
        parts.clear();
    };
    while ((got = cap_r_next(r, &rec)) > 0) {
        if (rec.chunk_off != cur_chunk) share(), cur_chunk = rec.chunk_off;
        if (rec.type == CAP_R_JOURNAL) journal_open = rec.len >= 5 && !memcmp(rec.p, "begin", 5);
        if (rec.type == CAP_R_CALL && !journal_open && rec.len >= sizeof(CapRCall)) section = 1;
        if (rec.type < CAP_R_COUNT) {
            parts.push_back(Part{rec.type, rec.len, section, journal_open && (rec.type == CAP_R_CALL || rec.type == CAP_R_RET)});
            c->by_type[rec.type]++, c->bytes[rec.type] += rec.len;
        }
        if (rec.type == CAP_R_META && text) fprintf(text, "%.*s", (int)rec.len, (const char *)rec.p);
        if (rec.type == CAP_R_STATS && text) fprintf(text, "recorder:\n%.*s", (int)rec.len, (const char *)rec.p);
        if (rec.type == CAP_R_PROC && rec.len > sizeof(CapRProc)) {
            CapRProc p;
            memcpy(&p, rec.p, sizeof p);
            if (p.id < (1u << 20)) {
                if (p.id >= names.size()) names.resize(p.id + 1);
                names[p.id].assign((const char *)rec.p + sizeof p, strnlen((const char *)rec.p + sizeof p, rec.len - sizeof p));
            }
        }
        if ((rec.type == CAP_R_PAGES || rec.type == CAP_R_PDELTA) && rec.len >= sizeof(CapRPages)) {
            CapRPages p;
            memcpy(&p, rec.p, sizeof p);
            c->pages += p.npages;
        }
        if (rec.type == CAP_R_FRAME) c->frames++;
        if (rec.type == CAP_R_IMAGE) c->images++;
        if (rec.type == CAP_R_CALL && rec.len >= sizeof(CapRCall)) {
            CapRCall k;
            memcpy(&k, rec.p, sizeof k);
            c->calls++;
            if (k.flags & CAP_CALL_JOURNAL) {
                c->journal++;
                if (k.proc < (1u << 20)) {
                    if (k.proc >= c->journal_by_proc.size()) c->journal_by_proc.resize(k.proc + 1);
                    c->journal_by_proc[k.proc]++;
                }
            }
            if (k.flags & CAP_CALL_RAW) c->raw++;
            if (max_calls && c->calls <= max_calls && text) {
                printf("%8llu t%-2u %*s%s%s(", (unsigned long long)k.seq, k.tid, k.depth * 2, "",
                       k.flags & CAP_CALL_JOURNAL ? "[journal] " : "",
                       k.proc < names.size() ? names[k.proc].c_str() : "?");
                for (int i = 0; i < k.nx && sizeof k + 8u * (i + 1) <= rec.len; i++) {
                    uint64_t v;
                    memcpy(&v, rec.p + sizeof k + 8u * i, 8);
                    printf("%s%#llx", i ? ", " : "", (unsigned long long)v);
                }
                for (int i = 0; i < k.nv && sizeof k + 8u * k.nx + 16u * (i + 1) <= rec.len; i++) {
                    float f;
                    memcpy(&f, rec.p + sizeof k + 8u * k.nx + 16u * i, 4);
                    printf("%s%g", i || k.nx ? ", " : "", f);
                }
                printf(")%s\n", k.nin ? " +inputs" : "");
            }
        }
    }
    share();
    if (raw_file) plat_file_close(raw_file);
    int bad = got < 0;
    if (bad) fprintf(stderr, "cap: %s: %s\n", path, cap_r_error(r));
    if (text && !max_calls && c->journal) {   // info: the procs the journal holds most of
        std::vector<std::pair<uint64_t, uint32_t>> top;
        for (uint32_t i = 0; i < c->journal_by_proc.size(); i++)
            if (c->journal_by_proc[i]) top.push_back({c->journal_by_proc[i], i});
        std::sort(top.begin(), top.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        fprintf(text, "journal calls by proc (most first):\n");
        for (size_t i = 0; i < top.size() && i < 12; i++)
            fprintf(text, "  %10llu %s\n", (unsigned long long)top[i].first,
                    top[i].second < names.size() ? names[top[i].second].c_str() : "?");
    }
    if (text)
        fprintf(text, "complete: %s, frames in the index: %llu\n", cap_r_complete(r) ? "yes" : "no",
                (unsigned long long)cap_r_frames(r));
    cap_r_close(r);
    return bad;
}

}   // namespace

int cg_cap_tool_main(int argc, char **argv) {
    if (argc < 2) return usage();
    const char *cmd = argv[0], *path = argv[1];
    Counts c;
    if (!strcmp(cmd, "info")) {
        int bad = scan(path, 1, &c, stdout, 0);
        printf("frames %llu, calls %llu (journal %llu, raw %llu), images %llu, pages stored %llu (%.1f MiB)\n",
               (unsigned long long)c.frames, (unsigned long long)c.calls, (unsigned long long)c.journal,
               (unsigned long long)c.raw, (unsigned long long)c.images, (unsigned long long)c.pages,
               c.pages * 4096.0 / (1 << 20));
        printf("  %-8s %10s %12s %12s %12s\n", "record", "records", "raw bytes", "stored start", "stored frames");
        double tot[2] = {0, 0};
        for (int t = 1; t < CAP_R_COUNT; t++)
            if (c.by_type[t]) {
                printf("  %-8s %10llu %12llu %12.0f %12.0f\n", rec_name((uint16_t)t), (unsigned long long)c.by_type[t],
                       (unsigned long long)c.bytes[t], c.stored[0][t], c.stored[1][t]);
                tot[0] += c.stored[0][t], tot[1] += c.stored[1][t];
            }
        printf("stored: start %.1f MiB (journal calls %.1f MiB), frames %.1f MiB (%.1f MiB a frame)\n", tot[0] / 1048576.0,
               c.journal_stored / 1048576.0, tot[1] / 1048576.0, c.frames ? tot[1] / 1048576.0 / (double)c.frames : 0.0);
        return bad;
    }
    if (!strcmp(cmd, "verify")) {
        int bad = scan(path, 0, &c, nullptr, 0);
        if (!bad) printf("cap: %s: %llu frames, %llu calls, every chunk intact\n", path, (unsigned long long)c.frames,
                         (unsigned long long)c.calls);
        return bad;
    }
    if (!strcmp(cmd, "dump")) {
        uint64_t n = argc > 2 ? strtoull(argv[2], nullptr, 0) : 200;
        return scan(path, 1, &c, stdout, n ? n : 200);
    }
    if (!strcmp(cmd, "images") && argc > 2) {
        const char *why = nullptr;
        CapReader *r = cap_r_open(path, CAP_RD_SALVAGE, &why);
        if (!r) {
            fprintf(stderr, "cap: %s: %s\n", path, why ? why : "cannot read");
            return 1;
        }
        plat_file_mkdir_p(argv[2]);
        CapRec rec;
        int n = 0;
        while (cap_r_next(r, &rec) > 0)
            if (rec.type == CAP_R_IMAGE && rec.len >= sizeof(CapRImage)) {
                CapRImage h;
                memcpy(&h, rec.p, sizeof h);
                if ((uint64_t)h.stride * h.height + sizeof h > rec.len) continue;
                CgCapImage img = {h.width, h.height, h.stride, h.format, rec.p + sizeof h};
                char out[1200];
                snprintf(out, sizeof out, "%s/capture-f%04llu.png", argv[2], (unsigned long long)h.frame);
                n += cg_cap_png_write(out, &img);
            }
        cap_r_close(r);
        printf("cap: %d images written to %s\n", n, argv[2]);
        return 0;
    }
    return usage();
}

int cg_cap_replay_main(int argc, char **argv, const CgCapAdapter *a) {
    CgCapReplayConfig cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.dump = CG_CAP_DUMP_PNG;
    for (int i = 0; i < argc; i++) {
        const char *s = argv[i];
        if (!strcmp(s, "--out") && i + 1 < argc) cfg.out_dir = argv[++i];
        else if (!strcmp(s, "--tag") && i + 1 < argc) cfg.tag = argv[++i];
        else if (!strcmp(s, "--threads")) cfg.per_thread = 1;
        else if (!strcmp(s, "--from") && i + 1 < argc) cfg.first_frame = strtoull(argv[++i], nullptr, 0);
        else if (!strcmp(s, "--frames") && i + 1 < argc) cfg.frames = strtoull(argv[++i], nullptr, 0);
        else if (!strcmp(s, "--raw")) cfg.dump = CG_CAP_DUMP_RAW;
        else if (!strcmp(s, "--no-dump")) cfg.dump = CG_CAP_DUMP_NONE;
        else if (!strcmp(s, "--threshold") && i + 1 < argc) cfg.threshold = atoi(argv[++i]);
        else if (!strcmp(s, "--wait-cap-ms") && i + 1 < argc) cfg.wait_cap_ns = strtoull(argv[++i], nullptr, 0) * 1000000ull;
        else if (!strcmp(s, "--salvage")) cfg.salvage = 1;
        else if (s[0] != '-' && !cfg.path) cfg.path = s;
        else {
            fprintf(stderr, "usage: replay CAPTURE [--out DIR] [--tag T] [--threads] [--from N] [--frames N] [--raw] "
                            "[--no-dump] [--threshold N] [--wait-cap-ms N] [--salvage]\n");
            return 2;
        }
    }
    if (!cfg.path) return fprintf(stderr, "replay: no capture given\n"), 2;
    if (cfg.out_dir) plat_file_mkdir_p(cfg.out_dir);
    const char *why = nullptr;
    CgCapReplay *r = cg_cap_replay_open(&cfg, a, &why);
    if (!r) return fprintf(stderr, "replay: %s\n", why ? why : "cannot open"), 1;
    const char *tag = cfg.tag ? cfg.tag : (a->name ? a->name : "replay");
    FILE *tsv = nullptr;
    if (cfg.out_dir) {
        char p[1200];
        snprintf(p, sizeof p, "%s/%s-frames.tsv", cfg.out_dir, tag);
        tsv = fopen(p, "w");
        if (tsv)
            fprintf(tsv, "frame\tcalls\tskipped\tcpu_ms\twall_ms\trec_ms\tmem_kib\tpasses\tdraws\tdispatches\tcopies\tgpu_ms"
                         "\tret_mismatch\tout_mismatch\tdiff_pixels\tdiff_max\tdiff_mean\n");
    }
    CgCapFrameStats st;
    int got, worst = 0;
    double cpu_total = 0;
    uint64_t frames = 0;
    while ((got = cg_cap_replay_frame(r, &st)) > 0) {
        frames++;
        cpu_total += st.cpu_ns / 1e6;
        printf("replay %s: frame %llu: %llu calls, CPU %.3f ms, wall %.3f ms (recorded %.3f ms), passes %llu, draws %llu, "
               "GPU %.3f ms",
               tag, (unsigned long long)st.frame, (unsigned long long)st.calls, st.cpu_ns / 1e6, st.wall_ns / 1e6,
               st.rec_ns / 1e6,
               (unsigned long long)st.counters.passes, (unsigned long long)st.counters.draws, st.counters.gpu_ns / 1e6);
        if (st.has_diff)
            printf(", image: %llu pixels differ (max %u, mean %.3f)", (unsigned long long)st.diff_pixels, st.diff_max,
                   st.diff_mean);
        printf("\n");
        if (st.has_diff && st.diff_pixels) worst = 1;
        if (tsv)
            fprintf(tsv, "%llu\t%llu\t%llu\t%.3f\t%.3f\t%.3f\t%llu\t%llu\t%llu\t%llu\t%llu\t%.3f\t%llu\t%llu\t%lld\t%d\t%.4f\n",
                    (unsigned long long)st.frame, (unsigned long long)st.calls, (unsigned long long)st.calls_skipped,
                    st.cpu_ns / 1e6, st.wall_ns / 1e6, st.rec_ns / 1e6, (unsigned long long)(st.mem_bytes >> 10),
                    (unsigned long long)st.counters.passes, (unsigned long long)st.counters.draws,
                    (unsigned long long)st.counters.dispatches, (unsigned long long)st.counters.copies,
                    st.counters.gpu_ns / 1e6, (unsigned long long)st.ret_mismatch, (unsigned long long)st.out_mismatch,
                    st.has_diff ? (long long)st.diff_pixels : -1LL, st.has_diff ? (int)st.diff_max : -1, st.diff_mean);
    }
    if (tsv) fclose(tsv);
    CgCapReplayStats s;
    cg_cap_replay_stats(r, &s);
    printf("replay %s: %llu frames, %llu calls (%llu skipped, %llu procs missing in the renderer, %llu raw), CPU %.3f "
           "ms a frame, nested calls %llu in callbacks and %llu after, %llu GPU addresses moved, %llu waits capped\n",
           tag, (unsigned long long)s.frames, (unsigned long long)s.calls, (unsigned long long)s.skipped,
           (unsigned long long)s.missing_procs, (unsigned long long)s.raw_calls, frames ? cpu_total / (double)frames : 0,
           (unsigned long long)s.nested_in_callback, (unsigned long long)s.nested_late,
           (unsigned long long)s.gpuaddr_moved, (unsigned long long)s.wait_capped);
    if (s.gpu_bytes || s.res_restored || s.res_failed)
        printf("replay %s: GPU state restored before the first frame: %.1f MiB of GPU-only pools, %llu resources "
               "(%.1f MiB), %llu refused\n",
               tag, s.gpu_bytes / 1048576.0, (unsigned long long)s.res_restored, s.res_bytes / 1048576.0,
               (unsigned long long)s.res_failed);
    if (got < 0) fprintf(stderr, "replay: %s\n", cg_cap_replay_error(r));
    cg_cap_replay_close(r);
    return got < 0 ? 1 : worst ? 3 : 0;
}

int cg_cap_meta(const char *path, char *out, size_t n) {
    if (!out || !n) return 0;
    out[0] = 0;
    const char *why = nullptr;
    CapReader *r = cap_r_open(path, CAP_RD_SALVAGE, &why);
    if (!r) return 0;
    CapRec rec;
    int ok = cap_r_next(r, &rec) > 0 && rec.type == CAP_R_META;
    if (ok) snprintf(out, n, "%.*s", (int)strnlen((const char *)rec.p, rec.len), (const char *)rec.p);
    cap_r_close(r);
    return ok;
}
