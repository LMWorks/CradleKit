// SPDX-License-Identifier: GPL-3.0-or-later
// Internal interface of the capture component (gfx/cap/README.md): the signature table, the file format's records,
// the chunked stream, the codec, the object tracker the recorder and the replay share, and the guest memory helpers.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <vector>

#include "cradlegfx/cap.h"
#include "platform.h"

// ---- signature table (cap_sig.cpp, generated rows in cap_procs.inc)
enum {   // argument kinds
    CG_CAP_A_VOID, CG_CAP_A_VAL, CG_CAP_A_BOOL, CG_CAP_A_F32, CG_CAP_A_F64, CG_CAP_A_OBJ, CG_CAP_A_OBJARR, CG_CAP_A_IN,
    CG_CAP_A_OUT, CG_CAP_A_STR, CG_CAP_A_PTR, CG_CAP_A_GPUADDR, CG_CAP_A_HANDLE, CG_CAP_A_CALLBACK,
    CG_CAP_A_DEFER,   // guest memory the renderer reads later (at the submit), sized as IN: a deferred bind's array
};
enum {   // classes
    CG_CAP_C_OTHER, CG_CAP_C_GET, CG_CAP_C_INIT, CG_CAP_C_FINI, CG_CAP_C_DEFAULTS, CG_CAP_C_CMD, CG_CAP_C_QUEUE,
    CG_CAP_C_DATA, CG_CAP_C_LOOKUP, CG_CAP_C_WAIT,
};
enum {   // proc flags
    CG_CAP_F_SYNC = 1, CG_CAP_F_PRESENT = 2, CG_CAP_F_BEGINREC = 4, CG_CAP_F_ENDREC = 8, CG_CAP_F_ACQUIRE = 16,
    CG_CAP_F_INFERRED = 32, CG_CAP_F_RAW = 64, CG_CAP_F_UNKNOWN = 128, CG_CAP_F_NOSYNC = 256,
};
enum { CG_CAP_O_NONE, CG_CAP_O_PTR, CG_CAP_O_POOL, CG_CAP_O_STORAGE, CG_CAP_O_TIMEOUT };   // owned-memory and wait rules
enum { CG_CAP_E_RAW, CG_CAP_E_BUFRANGE, CG_CAP_E_SHADERDATA, CG_CAP_E_MAPREQ, CG_CAP_E_HCMD, CG_CAP_E_HTEX, CG_CAP_E_HIMG,
       CG_CAP_E_HSTEX, CG_CAP_E_HSSAMP };   // element rules of input arrays
enum { CG_CAP_H_NONE, CG_CAP_H_CMD, CG_CAP_H_TEX, CG_CAP_H_IMG, CG_CAP_H_STEX, CG_CAP_H_SSAMP, CG_CAP_H_N };

typedef struct { const char *name; uint32_t size; } CapObjType;
typedef struct {
    uint8_t kind;
    uint16_t type;     // object type, handle space or element rule
    int8_t count;      // the argument holding the element count, -1: one
    uint8_t mult;      // elements per count
    uint32_t size;     // bytes per element (IN, OUT)
} CapArg;
typedef struct { uint8_t kind; int8_t a, b, c; } CapOwn;
typedef struct {
    const char *name;
    uint8_t api, cls;
    uint16_t flags;
    CapArg ret;
    uint16_t first, nargs;
    CapOwn own;
} CapProc;

// A proc with its registers resolved: argument i is x[reg[i]] or v[reg[i]] (isv[i]).
#define CAP_MAX_ARGS 16
typedef struct {
    const CapProc *p;
    const CapArg *args;
    uint8_t reg[CAP_MAX_ARGS], isv[CAP_MAX_ARGS];
    uint8_t nx, nv;    // registers the recorder keeps (8 and 8 for raw procs)
    uint16_t obj0;     // object type of argument 0, 0 when none
} CapSig;

uint32_t cap_sig_count(void);                      // static and dynamic procs
const CapSig *cap_sig(uint32_t id);
uint32_t cap_sig_find(const char *name);           // UINT32_MAX when unknown
uint32_t cap_sig_add_unknown(const char *name);    // a dynamic proc (raw, flagged); UINT32_MAX when full
uint32_t cap_obj_type_count(void);
const CapObjType *cap_obj_type(uint32_t i);
uint32_t cap_obj_type_find(const char *name);      // 0 when unknown
// Bytes of input or output argument i given the call's registers (count rules); 0 for unsized ones.
uint64_t cap_arg_bytes(const CapSig *s, int i, const CgCapRegs *r);
static inline uint64_t cap_arg_value(const CapSig *s, int i, const CgCapRegs *r) {
    uint64_t v;
    if (s->isv[i]) memcpy(&v, r->v[s->reg[i]], 8);
    else v = r->x[s->reg[i]];
    return v;
}

// ---- codec (cap_lz.cpp): LZ4 block format, and CRC-32 (IEEE)
size_t cap_lz_bound(size_t n);
size_t cap_lz_compress(const uint8_t *src, size_t n, uint8_t *dst, size_t cap);           // 0: does not fit
int64_t cap_lz_decompress(const uint8_t *src, size_t n, uint8_t *dst, size_t cap);        // -1: corrupt
uint32_t cap_crc32(uint32_t crc, const void *p, size_t n);
// The strong codec (cap_lzh.cpp): LZ77 over 1 MiB with Huffman codes; slower, for the start of a capture.
size_t cap_lzh_compress(const uint8_t *src, size_t n, std::vector<uint8_t> *out);
int64_t cap_lzh_decompress(const uint8_t *src, size_t n, uint8_t *dst, size_t cap);   // -1: corrupt
// 128-bit page hash; never {0, 0}
typedef struct { uint64_t a, b; } CapHash;
CapHash cap_hash_page(const void *p);
static inline int cap_hash_eq(CapHash x, CapHash y) { return x.a == y.a && x.b == y.b; }
extern const CapHash cap_zero_hash;

// ---- file format (README "Format")
#define CAP_FILE_MAGIC "CGNVNCAP"
#define CAP_FOOT_MAGIC "CGCAPEND"
#define CAP_CHUNK_MAGIC 0x4b4e4843u   // "CHNK"
#define CAP_INDEX_MAGIC 0x58444e49u   // "INDX"
#define CAP_MAX_CHUNK (1024u << 20)   // a reader refuses larger chunks
enum { CAP_CODEC_RAW = 0, CAP_CODEC_LZ4 = 1, CAP_CODEC_LZH = 2 };
typedef struct { char magic[8]; uint32_t version, header_size; uint64_t created_ns, reserved; } CapFileHdr;
typedef struct { uint32_t magic, codec, raw_len, stored_len, crc, nrec; uint64_t frame; } CapChunkHdr;
typedef struct { char magic[8]; uint64_t index_off, frames; uint32_t crc, pad; } CapFooter;
typedef struct { uint64_t frame, chunk_off, seq, pad; } CapIndexEntry;

enum {   // record types
    CAP_R_META = 1, CAP_R_PROC, CAP_R_THREAD, CAP_R_OBJTYPE, CAP_R_REGION, CAP_R_PAGES, CAP_R_REFS, CAP_R_ZERO,
    CAP_R_LIVE, CAP_R_CALL, CAP_R_RET, CAP_R_FRAME, CAP_R_IMAGE, CAP_R_GPUMEM, CAP_R_NOTE, CAP_R_STATS,
    CAP_R_JOURNAL, CAP_R_END, CAP_R_GPURES, CAP_R_PDELTA, CAP_R_COUNT
};
typedef struct { uint16_t type, flags; uint32_t len; } CapRecHdr;
// Payload heads (all little-endian, 8-byte aligned in the record)
typedef struct { uint32_t id, flags; } CapRProc;                                  // + name, NUL
typedef struct { uint32_t tid, pad; uint64_t os_id; } CapRThread;                // + name, NUL
typedef struct { uint32_t id, size; } CapRObjType;                               // + name, NUL
typedef struct { uint64_t addr, len; uint32_t state, prot; } CapRRegion;
typedef struct { uint64_t addr; uint32_t npages, pad; uint64_t first_blob; } CapRPages;   // + npages * 4096
// CAP_R_PDELTA: a CapRPages head (first_blob 0) + npages * 4096 bytes, each page XOR the last version of that page the
// file holds since the capture's frames began (PAGES, REFS, ZERO or PDELTA after JOURNAL end and the GPU state)
#define CAP_PREV_PAGES 131072u   // page versions the recorder keeps for them (512 MiB): only those pages get deltas
typedef struct { uint64_t addr, blob; } CapRRef;                                  // CAP_R_REFS: u64 n, then n of these
typedef struct { uint64_t addr, len; } CapRZero;
typedef struct { uint64_t addr, size; uint32_t type, kind; } CapRLive;            // CAP_R_LIVE: u64 n, then these
enum { CAP_LIVE_OBJ = 1, CAP_LIVE_OWNED = 2 };
enum { CAP_CALL_JOURNAL = 1, CAP_CALL_RAW = 2 };   // CapRCall.flags
typedef struct {
    uint64_t seq, parent, t_ns;
    uint32_t proc;
    uint16_t tid;
    uint8_t depth, flags, nx, nv, nin, pad;
    uint32_t pad2;
} CapRCall;   // + x[nx] (8 each), v[nv] (16 each), nin * {CapRBuf + bytes padded to 8}
typedef struct { uint8_t arg, pad[3]; uint32_t len; uint64_t addr; } CapRBuf;
typedef struct {
    uint64_t seq, dur_ns, x0;
    uint8_t v0[16];
    uint8_t nout, pad[7];
} CapRRet;    // + nout * {CapRBuf + bytes}
typedef struct { uint64_t frame, seq, t_ns; } CapRFrame;
typedef struct { uint64_t frame; uint32_t width, height, format, stride; } CapRImage;   // + height * stride
typedef struct { uint64_t pool, offset, len; } CapRGpuMem;                            // + len bytes
typedef struct { uint64_t offset, total, len; uint32_t key_len, pad; } CapRGpuRes;     // + key padded to 8, + len bytes

// ---- writer (cap_io.cpp): one writer at a time (the recorder's lock)
typedef struct CapWriter CapWriter;
CapWriter *cap_w_open(const char *path, uint32_t chunk_bytes, int compress);
// A record of len payload bytes: returns where to write them (valid until the next call), NULL on failure.
void *cap_w_rec(CapWriter *w, uint16_t type, uint32_t len);
int cap_w_put(CapWriter *w, uint16_t type, const void *a, size_t na, const void *b, size_t nb);
int cap_w_frame(CapWriter *w, uint64_t frame, uint64_t seq);   // ends the chunk; the next one starts the frame
void cap_w_strong(CapWriter *w, int on);   // chunks from now on with CAP_CODEC_LZH (on several threads) or LZ4
int cap_w_close(CapWriter *w);                                 // index and footer; 1 when everything was written
int cap_w_failed(const CapWriter *w);
uint64_t cap_w_bytes_raw(const CapWriter *w);
uint64_t cap_w_bytes_file(const CapWriter *w);
uint64_t cap_w_records(const CapWriter *w);

// ---- reader
typedef struct CapReader CapReader;
typedef struct {
    uint16_t type, flags;
    uint32_t len;
    const uint8_t *p;        // payload, valid until the chunk changes
    uint64_t chunk_off;      // file offset of the chunk holding it
    uint32_t rec_off;        // offset of the record in the chunk's bytes
} CapRec;
enum { CAP_RD_SALVAGE = 1 };
CapReader *cap_r_open(const char *path, int flags, const char **why);
int cap_r_next(CapReader *r, CapRec *rec);           // 1 a record, 0 the end, -1 damage (cap_r_error)
const char *cap_r_error(const CapReader *r);
int cap_r_complete(const CapReader *r);              // a valid footer and index were found
uint64_t cap_r_frames(const CapReader *r);           // frames in the index (0 without one)
int cap_r_frame_offset(const CapReader *r, uint64_t frame, uint64_t *chunk_off);
// The payload bytes of the record at (chunk_off, rec_off), through a small cache of decompressed chunks.
const uint8_t *cap_r_at(CapReader *r, uint64_t chunk_off, uint32_t rec_off, uint32_t *len);
void cap_r_close(CapReader *r);

// ---- the objects and the memory the driver owns (cap_track.cpp); the recorder and the replay run the same rules over
// the same calls, so both see the same ranges.
typedef struct CapTrack CapTrack;
CapTrack *cap_track_new(void);
void cap_track_free(CapTrack *t);
void cap_track_set_size(CapTrack *t, uint32_t type, uint32_t size);   // object sizes in effect
uint32_t cap_track_size(const CapTrack *t, uint32_t type);
// The guest memory a call's pointer argument named, as recorded with the call.
typedef struct { uint8_t arg; uint32_t len; uint64_t addr; const uint8_t *bytes; } CapInput;
// Before a call: objects named by its arguments become live (also the elements of object arrays, read from in),
// input arguments end the objects they overlap, finalizers end their object, owned-memory rules apply.
void cap_track_call(CapTrack *t, const CapSig *s, const CgCapRegs *r, const CapInput *in, int nin);
// The live ranges overlapping [addr, addr + n), in address order: fn(user, lo, hi) for each.
void cap_track_ranges(const CapTrack *t, uint64_t addr, uint64_t n, void (*fn)(void *, uint64_t, uint64_t), void *user);
int cap_track_any(const CapTrack *t, uint64_t addr, uint64_t n);
uint64_t cap_track_count(const CapTrack *t);
void cap_track_list(const CapTrack *t, void (*fn)(void *, uint64_t addr, uint64_t size, uint32_t type, uint32_t kind),
                    void *user);
void cap_track_add(CapTrack *t, uint64_t addr, uint64_t size, uint32_t type, uint32_t kind);
uint64_t cap_track_pool_storage(const CapTrack *t, uint64_t pool, uint64_t *size);
// The storage of every memory pool alive (MemoryPoolBuilderSetStorage + MemoryPoolInitialize), and a number that
// changes whenever that set changes.
void cap_track_pools(const CapTrack *t, void (*fn)(void *, uint64_t addr, uint64_t size), void *user);
uint64_t cap_track_pool_gen(const CapTrack *t);

// An input whose arg has this bit is the state of object argument (arg & 0x7f), a builder or a state object, as it was
// when the call ran: games copy these plain structs with their own code (a texture builder memcpy'd and changed), so
// the calls alone do not rebuild them. The replay writes it before the call and leaves it (same-renderer bytes).
#define CAP_IN_OBJSTATE 0x80u
// An input whose arg has this bit is memory an element of input argument (arg & 0x3f) points to, read by the call:
// the control section of a shader stage (NVNshaderData.control). The replay writes it as any input.
#define CAP_IN_PTRDATA 0x40u
// The bytes of a shader stage's control section at p (an NVN 2 control: its size at +0x30; NVN 1: 0x880, or its own
// length at +0x20 when shorter), at most 64 KiB; 0 when p is not readable.
uint64_t cap_shader_control_size(uint64_t p);
// The bytes of a stage's code area (its code, and NVN 2's c1 after it) from its control section's n bytes: the end
// at +0x44 (NVN 2) or +0x704 (NVN 1); 0 when the section does not say (at most 1 MiB)
uint64_t cap_shader_code_size(const uint8_t *ctl, uint64_t n);
int cap_obj_state_type(uint32_t type);   // 1 for builders and state objects (cap_sig.cpp)

// ---- guest memory helpers (cap_mem.cpp)
// The memory the capture reads and restores: the host's CgCapMem, or the guest window's. Set by cg_cap_rec_init and
// cg_cap_replay_open (one process records or replays, not both with different memories).
extern const CgCapMem *cap_m;
void cap_mem_use(const CgCapMem *m);   // NULL: the guest window
static inline uint64_t cap_m_base(void) { return cap_m->base; }
static inline uint64_t cap_m_size(void) { return cap_m->size; }
static inline int cap_m_read(void *dst, uint64_t addr, size_t n) { return cap_m->read(dst, addr, n); }
static inline int cap_m_state(uint64_t addr, int *prot, uint64_t *end) { return cap_m->state(addr, prot, end); }
static inline void cap_m_mark(uint64_t addr, uint64_t n) {
    if (cap_m->mark) cap_m->mark(addr, n);
}
// Writable page for a restore: commits it when only reserved; the protection to put back (-1: none needed), or -2
// when the page cannot be written (outside the memory, or free and not reservable).
int cap_mem_writable(uint64_t addr);
// Copies src over the guest page at addr except the tracked ranges, making the page writable for the copy and
// marking it written for the renderer's dirty source. zero: write zeros instead of src.
void cap_mem_restore(const CapTrack *t, uint64_t addr, const uint8_t *src, uint64_t n, int zero);
// Guest page copy with the tracked ranges zeroed (what the recorder hashes and stores). 0 when the page is not readable.
int cap_mem_read_masked(const CapTrack *t, uint64_t addr, uint8_t *dst);
void cap_mem_mask(const CapTrack *t, uint64_t addr, uint8_t *page);   // zeroes the tracked ranges of a page copy
// Makes [addr, addr + n) match a recorded window state (CapRRegion).
int cap_mem_region(uint64_t addr, uint64_t len, uint32_t state, uint32_t prot);

// ---- PNG and images (cap_png.cpp)
int cap_png_encode(const CgCapImage *img, uint8_t **out, size_t *n);   // malloc'd
#define CAP_MAX_IMAGE 16384u   // a larger width or height is refused
// The size is in range and a row fits its stride (the fields may come from a file).
static inline int cap_image_fits(const CgCapImage *img) {
    return img->width <= CAP_MAX_IMAGE && img->height <= CAP_MAX_IMAGE && (uint64_t)img->width * 4 <= img->stride;
}

// ---- misc
uint64_t cap_now_ns(void);
const char *cap_kind_name(uint8_t kind);
