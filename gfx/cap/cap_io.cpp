// SPDX-License-Identifier: GPL-3.0-or-later
// The capture file (README "Format"): a header, chunks of records (each compressed alone and checksummed, so a reader
// can start at any chunk and detect damage), a frame index and a footer pointing at it. The writer starts a chunk at
// every frame boundary; the index maps a frame to its first chunk.
#include <stdlib.h>

#include <vector>

#include "cap_int.h"

// ---- writer
struct CapWriter {
    FILE *f = nullptr;
    std::vector<uint8_t> buf, packed;
    std::vector<CapIndexEntry> index;
    uint32_t chunk_bytes = 0;
    int compress = 1, failed = 0, strong = 0;
    uint32_t nrec = 0;
    // strong (CAP_CODEC_LZH): whole chunks waiting to be compressed together on several threads, then written in order
    struct Pend {
        std::vector<uint8_t> raw, packed;
        uint32_t nrec;
        uint64_t frame;
    };
    std::vector<Pend> pend;
    uint64_t raw_pending = 0;
    uint64_t off = 0, frame = 0, raw = 0, records = 0;
};

static void w_write(CapWriter *w, const void *p, size_t n) {
    if (w->failed) return;
    if (fwrite(p, 1, n, w->f) != n) w->failed = 1;
    w->off += n;
}

static void w_chunk(CapWriter *w, const uint8_t *data, size_t n, size_t raw_len, uint32_t codec, uint32_t nrec,
                    uint64_t frame) {
    CapChunkHdr h = {CAP_CHUNK_MAGIC, codec, (uint32_t)raw_len, (uint32_t)n, cap_crc32(0, data, n), nrec, frame};
    w_write(w, &h, sizeof h);
    w_write(w, data, n);
    w->raw += raw_len;
}

static void lzh_job(void *arg) {
    CapWriter::Pend *p = (CapWriter::Pend *)arg;
    cap_lzh_compress(p->raw.data(), p->raw.size(), &p->packed);
}

// The waiting chunks: compressed on up to 8 threads at once, written in their order.
static void w_drain(CapWriter *w) {
    if (w->pend.empty()) return;
    std::vector<PlatThread *> th(w->pend.size(), nullptr);
    for (size_t i = 1; i < w->pend.size(); i++) th[i] = plat_thread_new(lzh_job, &w->pend[i], "cap pack");
    lzh_job(&w->pend[0]);
    for (size_t i = 1; i < w->pend.size(); i++) {
        if (th[i]) plat_thread_join(th[i]);
        else lzh_job(&w->pend[i]);
    }
    for (CapWriter::Pend &p : w->pend) {
        if (w->failed) break;
        if (!p.packed.empty() && p.packed.size() < p.raw.size())
            w_chunk(w, p.packed.data(), p.packed.size(), p.raw.size(), CAP_CODEC_LZH, p.nrec, p.frame);
        else
            w_chunk(w, p.raw.data(), p.raw.size(), p.raw.size(), CAP_CODEC_RAW, p.nrec, p.frame);
    }
    w->pend.clear();
}

static void w_flush(CapWriter *w) {
    if (w->buf.empty() || w->failed) return;
    if (w->strong && w->compress) {
        w->pend.push_back(CapWriter::Pend{std::move(w->buf), {}, w->nrec, w->frame});
        w->raw_pending += w->pend.back().raw.size();
        w->buf = std::vector<uint8_t>();
        w->buf.reserve(w->chunk_bytes + 4096);
        w->nrec = 0;
        if (w->pend.size() >= 8) w->raw_pending = 0, w_drain(w);
        return;
    }
    const uint8_t *data = w->buf.data();
    size_t n = w->buf.size();
    uint32_t codec = CAP_CODEC_RAW;
    if (w->compress) {
        w->packed.resize(cap_lz_bound(n));
        size_t z = cap_lz_compress(data, n, w->packed.data(), w->packed.size());
        if (z && z < n) data = w->packed.data(), n = z, codec = CAP_CODEC_LZ4;
    }
    w_chunk(w, data, n, w->buf.size(), codec, w->nrec, w->frame);
    w->buf.clear();
    w->nrec = 0;
}

void cap_w_strong(CapWriter *w, int on) {
    if (!on && w->strong) {
        w_flush(w);
        w->raw_pending = 0;
        w_drain(w);
    }
    w->strong = on;
}

CapWriter *cap_w_open(const char *path, uint32_t chunk_bytes, int compress) {
    if (!path || plat_file_exists(path)) return nullptr;   // never over an existing file
    CapWriter *w = new CapWriter;
    w->f = fopen(path, "wb");
    if (!w->f) {
        delete w;
        return nullptr;
    }
    w->chunk_bytes = chunk_bytes ? chunk_bytes : 4u << 20;
    w->compress = compress;
    w->buf.reserve(w->chunk_bytes + 4096);
    CapFileHdr h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, CAP_FILE_MAGIC, 8);
    h.version = CG_CAP_FORMAT_VERSION, h.header_size = sizeof h;
    h.created_ns = plat_now_ns();
    w_write(w, &h, sizeof h);
    w->index.push_back(CapIndexEntry{0, w->off, 0, 0});
    return w;
}

void *cap_w_rec(CapWriter *w, uint16_t type, uint32_t len) {
    if (w->failed || len > CAP_MAX_CHUNK - 64) return nullptr;
    size_t need = sizeof(CapRecHdr) + ((len + 7u) & ~7u);
    if (!w->buf.empty() && w->buf.size() + need > w->chunk_bytes) w_flush(w);
    size_t at = w->buf.size();
    w->buf.resize(at + need);
    CapRecHdr h = {type, 0, len};
    memcpy(&w->buf[at], &h, sizeof h);
    uint8_t *p = &w->buf[at + sizeof h];
    if (need - sizeof h > len) memset(p + len, 0, need - sizeof h - len);
    w->nrec++, w->records++;
    return p;
}

int cap_w_put(CapWriter *w, uint16_t type, const void *a, size_t na, const void *b, size_t nb) {
    if (na > CAP_MAX_CHUNK || nb > CAP_MAX_CHUNK - na) return 0;
    uint8_t *p = (uint8_t *)cap_w_rec(w, type, (uint32_t)(na + nb));
    if (!p) return 0;
    if (na) memcpy(p, a, na);
    if (nb) memcpy(p + na, b, nb);
    return 1;
}

int cap_w_frame(CapWriter *w, uint64_t frame, uint64_t seq) {
    CapRFrame r = {frame, seq, plat_now_ns()};
    if (!cap_w_put(w, CAP_R_FRAME, &r, sizeof r, nullptr, 0)) return 0;
    w_flush(w);
    w_drain(w);   // the index needs the next chunk's offset
    w->frame = frame + 1;
    w->index.push_back(CapIndexEntry{frame + 1, w->off, seq, 0});
    return !w->failed;
}

int cap_w_close(CapWriter *w) {
    if (!w) return 0;
    cap_w_put(w, CAP_R_END, nullptr, 0, nullptr, 0);
    w_flush(w);
    w_drain(w);
    uint64_t index_off = w->off;
    uint32_t n = (uint32_t)(w->index.size() * sizeof(CapIndexEntry));
    CapChunkHdr h = {CAP_INDEX_MAGIC, CAP_CODEC_RAW, n, n, cap_crc32(0, w->index.data(), n),
                     (uint32_t)w->index.size(), 0};
    w_write(w, &h, sizeof h);
    w_write(w, w->index.data(), n);
    CapFooter f;
    memset(&f, 0, sizeof f);
    memcpy(f.magic, CAP_FOOT_MAGIC, 8);
    f.index_off = index_off, f.frames = w->index.size() - 1;
    f.crc = cap_crc32(0, &f, offsetof(CapFooter, crc));
    w_write(w, &f, sizeof f);
    int ok = !w->failed;
    if (fclose(w->f)) ok = 0;
    delete w;
    return ok;
}

int cap_w_failed(const CapWriter *w) { return w->failed; }
uint64_t cap_w_bytes_raw(const CapWriter *w) { return w->raw + w->raw_pending + w->buf.size(); }
uint64_t cap_w_bytes_file(const CapWriter *w) { return w->off; }
uint64_t cap_w_records(const CapWriter *w) { return w->records; }

// ---- reader
namespace {
struct Chunk {
    uint64_t off = UINT64_MAX, next = 0;   // file offset, offset of the chunk after it
    std::vector<uint8_t> data;
};
}   // namespace

struct CapReader {
    PlatFile *f = nullptr;
    uint64_t size = 0, cur = 0, end = 0;   // file size, next chunk to read, where chunks end (index or file end)
    int flags = 0, complete = 0, done = 0;
    std::vector<CapIndexEntry> index;
    Chunk chunk;                            // the chunk next() walks
    uint32_t pos = 0;
    Chunk cache[4];                         // chunks cap_r_at was asked for
    uint32_t cache_next = 0;
    std::vector<uint8_t> stored;
    char err[256] = "";
};

static int r_fail(CapReader *r, const char *fmt, unsigned long long a, unsigned long long b) {
    snprintf(r->err, sizeof r->err, fmt, a, b);
    return -1;
}

static int r_read(CapReader *r, void *dst, uint64_t n, uint64_t off) {
    uint8_t *d = (uint8_t *)dst;
    while (n) {
        uint32_t k = n > (1u << 30) ? 1u << 30 : (uint32_t)n;
        int64_t got = plat_file_pread(r->f, d, k, off);
        if (got <= 0) return 0;
        d += got, n -= (uint64_t)got, off += (uint64_t)got;
    }
    return 1;
}

// Reads and checks the chunk at off into c: 1, or -1 with the reason.
static int r_load(CapReader *r, uint64_t off, Chunk *c) {
    CapChunkHdr h;
    if (off + sizeof h > r->end || !r_read(r, &h, sizeof h, off))
        return r_fail(r, "truncated: chunk header at %#llx past the end (%#llx)", off, r->end);
    if (h.magic != CAP_CHUNK_MAGIC) return r_fail(r, "damaged: no chunk at %#llx (magic %#llx)", off, h.magic);
    if (h.raw_len > CAP_MAX_CHUNK || h.stored_len > CAP_MAX_CHUNK || (h.codec == CAP_CODEC_RAW && h.raw_len != h.stored_len) ||
        h.codec > CAP_CODEC_LZH)
        return r_fail(r, "damaged: chunk at %#llx has impossible sizes (%llu bytes)", off, h.stored_len);
    if (off + sizeof h + h.stored_len > r->end)
        return r_fail(r, "truncated: chunk at %#llx ends past the end (%#llx)", off, r->end);
    r->stored.resize(h.stored_len);
    if (!r_read(r, r->stored.data(), h.stored_len, off + sizeof h))
        return r_fail(r, "cannot read the chunk at %#llx (%llu bytes)", off, h.stored_len);
    if (cap_crc32(0, r->stored.data(), h.stored_len) != h.crc)
        return r_fail(r, "damaged: checksum of the chunk at %#llx (%llu bytes)", off, h.stored_len);
    c->data.resize(h.raw_len);
    if (h.codec == CAP_CODEC_LZ4 || h.codec == CAP_CODEC_LZH) {
        int64_t n = h.codec == CAP_CODEC_LZ4 ? cap_lz_decompress(r->stored.data(), h.stored_len, c->data.data(), h.raw_len)
                                             : cap_lzh_decompress(r->stored.data(), h.stored_len, c->data.data(), h.raw_len);
        if (n != (int64_t)h.raw_len) return r_fail(r, "damaged: chunk at %#llx does not decompress (%llu)", off, h.raw_len);
    } else {
        memcpy(c->data.data(), r->stored.data(), h.raw_len);
    }
    // Every record must lie inside the chunk.
    uint32_t p = 0, n = 0;
    while (p < h.raw_len) {
        CapRecHdr rh;
        if (h.raw_len - p < sizeof rh) return r_fail(r, "damaged: record header cut at %#llx+%#llx", off, p);
        memcpy(&rh, &c->data[p], sizeof rh);
        uint64_t need = sizeof rh + ((uint64_t)rh.len + 7) / 8 * 8;
        if (need > h.raw_len - p) return r_fail(r, "damaged: record at %#llx+%#llx overruns its chunk", off, p);
        p += (uint32_t)need, n++;
    }
    if (n != h.nrec) return r_fail(r, "damaged: chunk at %#llx holds %llu records", off, n);
    c->off = off;
    c->next = off + sizeof h + h.stored_len;
    return 1;
}

CapReader *cap_r_open(const char *path, int flags, const char **why) {
    static thread_local char msg[256];
    CapReader *r = new CapReader;
    r->flags = flags;
    int64_t size = plat_file_size(path);
    r->f = size >= 0 ? plat_file_open(path) : nullptr;
    CapFileHdr h;
    const char *bad = nullptr;
    if (!r->f) bad = "cannot open the capture";
    else if ((r->size = (uint64_t)size) < sizeof h || !r_read(r, &h, sizeof h, 0)) bad = "not a capture: too short";
    else if (memcmp(h.magic, CAP_FILE_MAGIC, 8)) bad = "not a capture: wrong magic";
    else if (h.version != CG_CAP_FORMAT_VERSION) {
        snprintf(msg, sizeof msg, "capture format version %u, this library reads %u", h.version, CG_CAP_FORMAT_VERSION);
        bad = msg;
    } else if (h.header_size < sizeof h || h.header_size > r->size) bad = "not a capture: bad header size";
    if (bad) {
        if (why) *why = bad;
        cap_r_close(r);
        return nullptr;
    }
    r->cur = h.header_size;
    r->end = r->size;
    CapFooter f;
    if (r->size >= h.header_size + sizeof f && r_read(r, &f, sizeof f, r->size - sizeof f) &&
        !memcmp(f.magic, CAP_FOOT_MAGIC, 8) && f.crc == cap_crc32(0, &f, offsetof(CapFooter, crc)) &&
        f.index_off >= h.header_size && f.index_off <= r->size - sizeof f - sizeof(CapChunkHdr)) {
        CapChunkHdr ih;
        if (r_read(r, &ih, sizeof ih, f.index_off) && ih.magic == CAP_INDEX_MAGIC &&
            (uint64_t)ih.nrec * sizeof(CapIndexEntry) == ih.stored_len &&
            ih.stored_len <= r->size - sizeof f - sizeof ih - f.index_off &&
            f.index_off + sizeof ih + ih.stored_len + sizeof f == r->size) {
            r->index.resize(ih.nrec);
            if (r_read(r, r->index.data(), ih.stored_len, f.index_off + sizeof ih) &&
                cap_crc32(0, r->index.data(), ih.stored_len) == ih.crc) {
                r->complete = 1;
                r->end = f.index_off;
            } else {
                r->index.clear();
            }
        }
    }
    if (!r->complete && !(flags & CAP_RD_SALVAGE)) {
        if (why) *why = "incomplete capture: no valid index and footer (truncated, or the recording did not finish; "
                        "salvage replays what is readable)";
        cap_r_close(r);
        return nullptr;
    }
    return r;
}

int cap_r_next(CapReader *r, CapRec *rec) {
    for (;;) {
        if (r->done) return r->err[0] && !(r->flags & CAP_RD_SALVAGE) ? -1 : 0;
        if (r->chunk.off != UINT64_MAX && r->pos < r->chunk.data.size()) {
            CapRecHdr h;
            memcpy(&h, &r->chunk.data[r->pos], sizeof h);
            rec->type = h.type, rec->flags = h.flags, rec->len = h.len;
            rec->p = &r->chunk.data[r->pos + sizeof h];
            rec->chunk_off = r->chunk.off, rec->rec_off = r->pos;
            r->pos += (uint32_t)(sizeof h + ((uint64_t)h.len + 7) / 8 * 8);
            if (h.type == CAP_R_END) r->done = 1;
            return 1;
        }
        if (r->chunk.off != UINT64_MAX) r->cur = r->chunk.next;
        if (r->cur >= r->end) {
            r->done = 1;
            if (!r->complete && !r->err[0]) snprintf(r->err, sizeof r->err, "truncated: the stream ends without END");
            else if (r->complete) return 0;
            continue;
        }
        r->pos = 0;
        if (r_load(r, r->cur, &r->chunk) < 0) {
            r->chunk.off = UINT64_MAX;
            r->done = 1;
            continue;
        }
    }
}

const char *cap_r_error(const CapReader *r) { return r->err[0] ? r->err : nullptr; }
int cap_r_complete(const CapReader *r) { return r->complete; }
uint64_t cap_r_frames(const CapReader *r) { return r->index.empty() ? 0 : r->index.size() - 1; }

int cap_r_frame_offset(const CapReader *r, uint64_t frame, uint64_t *chunk_off) {
    for (const CapIndexEntry &e : r->index)
        if (e.frame == frame) {
            *chunk_off = e.chunk_off;
            return 1;
        }
    return 0;
}

const uint8_t *cap_r_at(CapReader *r, uint64_t chunk_off, uint32_t rec_off, uint32_t *len) {
    Chunk *c = r->chunk.off == chunk_off ? &r->chunk : nullptr;
    for (int i = 0; !c && i < 4; i++)
        if (r->cache[i].off == chunk_off) c = &r->cache[i];
    if (!c) {
        c = &r->cache[r->cache_next++ % 4];
        if (r_load(r, chunk_off, c) < 0) {
            c->off = UINT64_MAX;
            return nullptr;
        }
    }
    if ((uint64_t)rec_off + sizeof(CapRecHdr) > c->data.size()) return nullptr;
    CapRecHdr h;
    memcpy(&h, &c->data[rec_off], sizeof h);
    if ((uint64_t)h.len > c->data.size() - rec_off - sizeof h) return nullptr;
    *len = h.len;
    return &c->data[rec_off + sizeof h];
}

void cap_r_close(CapReader *r) {
    if (!r) return;
    if (r->f) plat_file_close(r->f);
    delete r;
}
