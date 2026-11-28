// SPDX-License-Identifier: GPL-3.0-or-later
// The driver kit's OS-independent part (gfx/driver/README.md): the driver preset (every driver and renderer switch
// known to matter, as data), applying it to the environment, the driver fault list, and the compile threads' stacks.
// The PS5-specific part is driver_ps5.h.
#ifndef CRADLEGFX_DRIVER_H
#define CRADLEGFX_DRIVER_H

#include <stddef.h>
#include <stdint.h>

#include "platform.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- the log

// Where the driver kit's lines go (one line, no trailing newline). Default: stderr. NULL restores the default.
void cg_driver_log_hook(void (*fn)(const char *line));

// ---- the preset (gfx/driver/preset_ps5.txt says what each field means)

// One switch. Every string is non-NULL ("" when the block lacks the field); value is "-" when the preset leaves the
// switch unset.
typedef struct CgSwitch {
    const char *name, *layer, *klass, *value, *merge, *needs;
    const char *dkb, *orbitals, *grapnel, *conflict, *what, *evidence;
} CgSwitch;

typedef struct CgPreset CgPreset;

// Parses a preset text. NULL on a malformed text, with the reason and its line in err (may be NULL).
CgPreset *cg_preset_parse(const char *text, size_t len, char *err, size_t errcap);
void cg_preset_free(CgPreset *p);
// The PS5 preset compiled into the library (preset_ps5.txt), parsed at the first call; never freed. NULL only if the
// embedded text is broken, which t_driver_preset rules out.
const CgPreset *cg_preset_ps5(void);
// The text the PS5 preset was parsed from.
const char *cg_preset_ps5_text(void);

int cg_preset_count(const CgPreset *p);
const CgSwitch *cg_preset_at(const CgPreset *p, int i);       // NULL out of range
const CgSwitch *cg_preset_find(const CgPreset *p, const char *name);
// The switch's preset value, or fallback when the switch is missing or unset ("-").
const char *cg_preset_value(const CgPreset *p, const char *name, const char *fallback);
long cg_preset_int(const CgPreset *p, const char *name, long fallback);
// 1 when the class is "hang": a switch the console needs to keep the GPU from hanging.
int cg_switch_hang(const CgSwitch *s);

// The driver lines of an env.txt: the preset's driver switches with a value, ${DATA} replaced by data_dir (NULL: left
// as it is), each under a comment saying what it does and its class; the others as comments. Like snprintf: the length
// the whole text needs, written truncated (and terminated) when cap is smaller.
size_t cg_preset_env_text(const CgPreset *p, const char *data_dir, char *out, size_t cap);

// Item lists such as RADV_DEBUG: have with every comma-separated item of want it lacks appended, in want's order.
// The length of the result (like snprintf), 0 for an empty result.
size_t cg_env_list_merge(const char *have, const char *want, char *out, size_t cap);

// How applying a preset reads and writes the environment; NULL ops in cg_preset_apply: getenv and plat_setenv.
typedef struct CgEnvOps {
    const char *(*get)(void *ctx, const char *name);              // NULL or "" when unset
    int (*set)(void *ctx, const char *name, const char *value);   // 1 on success
    void *ctx;
} CgEnvOps;

typedef struct CgApplyReport {
    int set;              // switches the preset set (they were unset)
    int merged;           // list switches it added items to
    int kept;             // switches already set to another value, left as they are (the environment wins)
    int hang_overridden;  // of those, hang-class switches: the console runs without a protection the preset has
    int failed;           // set calls that failed
} CgApplyReport;

// Sets the preset's driver switches that the environment lacks, before the driver reads them (before
// vkCreateInstance). The environment (a title's env.txt) wins over the preset: a switch already set keeps its value,
// with a log line, which says WARNING for a hang-class switch. List switches get the preset's items added. ${DATA} is
// replaced by data_dir; a switch that needs it is skipped when data_dir is NULL. Returns hang_overridden.
int cg_preset_apply(const CgPreset *p, const CgEnvOps *ops, const char *data_dir, CgApplyReport *report);

// ---- the driver fault list (gfx/driver/README.md, "Driver fault list")

// A driver build: Vulkan's vendorID and driverVersion, and its pipelineCacheUUID when known (has_build). RADV builds
// of one Mesa version share driverVersion; the cache UUID follows the build id, so it tells two builds apart.
typedef struct CgDriverId {
    uint32_t vendor, driver;
    uint8_t build[16];
    int has_build;
} CgDriverId;

typedef enum CgFaultKind {
    CG_FAULT_NONE = 0,
    CG_FAULT_CRASH,     // the pipeline compile crashed (in) the driver
    CG_FAULT_HANG,      // the GPU hung or the device was lost running it
    CG_FAULT_TIMEOUT,   // the compile did not finish in its time limit
    CG_FAULT_SKIP,      // left out on purpose (too slow or too large to compile on the console)
} CgFaultKind;

const char *cg_fault_kind_name(CgFaultKind k);   // "crash", "hang", "timeout", "skip"; "" for NONE

typedef struct CgFaultList CgFaultList;

// A list for one driver build. serial: one build of a program in the driver at a time (cg_faults_begin waits).
CgFaultList *cg_faults_new(const CgDriverId *id, int serial);
void cg_faults_free(CgFaultList *l);
// Takes the lines of a fault list file that name this driver build; returns how many entries it added. Comments, other
// builds' lines and malformed lines are skipped (*malformed counts the last, may be NULL).
int cg_faults_parse(CgFaultList *l, const char *text, size_t len, int *malformed);
// The same from a file; -1 when it cannot be read (a missing file is no fault).
int cg_faults_load(CgFaultList *l, const char *path);
CgFaultKind cg_faults_find(const CgFaultList *l, const char *key);
int cg_faults_add(CgFaultList *l, const char *key, CgFaultKind kind);   // 1 when new
int cg_faults_count(const CgFaultList *l);

// A fault list line for this driver build (with its trailing newline). Like snprintf: the length it needs; 0 when the
// key or the note cannot be written in a line (empty, too long, spaces in the key, a newline in the note).
size_t cg_faults_line(const CgDriverId *id, const char *key, CgFaultKind kind, const char *note, char *out, size_t cap);
// Appends a line to the file, writing the file's header first when it is new. 1 on success.
int cg_faults_append(const char *path, const char *line);

// The gate before a pipeline build goes to the driver. GO: call the driver, then cg_faults_end. FAULTED: the program is
// on the list; do not call. BUSY: serial, another thread builds the program and wait was 0.
typedef enum CgFaultGate { CG_GATE_GO, CG_GATE_BUSY, CG_GATE_FAULTED } CgFaultGate;
CgFaultGate cg_faults_begin(CgFaultList *l, const char *key, int wait);
// After the driver returned (begin answered GO); kind is NONE when the build went well. 1 when the fault is new.
int cg_faults_end(CgFaultList *l, const char *key, CgFaultKind kind);
// The key the calling thread is building between cg_faults_begin and cg_faults_end, else NULL: what a crash hook
// (plat_crash_hook) names in the line it appends, for a fault that ends the process.
const char *cg_faults_current(void);

// ---- the compile threads' stacks

// The smallest stack for a thread that calls vkCreate*Pipelines (the preset's cg.compile_stack_mib): RADV's compiler
// crashed on the PS5 with 1 MiB and with 2 MiB on a large mesh pipeline.
#define CG_DRIVER_COMPILE_STACK ((size_t)8 << 20)

// The calling thread's stack size in bytes, 0 when the system does not tell.
size_t cg_driver_stack_bytes(void);
// 1 when the calling thread may compile pipelines (its stack is CG_DRIVER_COMPILE_STACK or more, or unknown); 0 with
// one log line per thread otherwise.
int cg_driver_stack_ok(void);
// A thread for pipeline builds: plat_thread_new_ex with at least CG_DRIVER_COMPILE_STACK (PS5: the platform places it
// in direct memory, never in the flexible pool).
PlatThread *cg_driver_compile_thread(PlatThreadFn fn, void *arg, const char *name, size_t stack);

// ---- memory pressure, the rule (the PS5 query is cg_ps5_memory in driver_ps5.h)

typedef enum CgMemLevel { CG_MEM_OK, CG_MEM_LOW, CG_MEM_CRITICAL } CgMemLevel;
// free_bytes free now, want about to be allocated: CRITICAL when free - want would fall under floor_mib (the title
// should end itself rather than let the console run out), LOW under keep_free_mib (let caches go), else OK.
CgMemLevel cg_mem_level(uint64_t free_bytes, uint64_t want, uint64_t floor_mib, uint64_t keep_free_mib);

#ifdef __cplusplus
}
#endif

#endif
