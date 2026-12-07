# Engine layer

Fixes that hold for every game shipping one version of a middleware engine (Unity, Unreal, FMOD, CRI, ...) belong
here, between the library (generic Horizon behaviour) and a game's repository (its own build's values). Each one is
found in a game by the engine's code itself, never by one build's addresses, so a second game on the same engine
version gets it without anyone measuring offsets again. Raging Loop (Unity 2018.3.10f1) is the first user.

## Kinds of engine fixes

| Kind | Where it acts | Example |
|---|---|---|
| Code rewrite | The lifter, at generation time: instruction words of a matched function are replaced | Unity 2018's `ThreadedStreamBuffer` load-acquires (below) |
| Host hook | The loader, at load time: a host function replaces or observes a matched guest function | an engine allocator's behaviour (Unity's `MemoryManager` region sizes) |
| Settings | The game's `HosGame` and the runtime's defaults | an engine that needs `depth_mode zero` |
| Engine facts | The lifter finds places by the engine's code and names (`lift/cradlelift/unreal.py`); the runtime writes or reads them (`hos/core/engine_ue.c`) | Unreal's console variables `t.MaxFPS`, `rhi.SyncInterval`, `r.Streaming.PoolSize` |

## Matching a function

A rule names an engine version range, a module kind (`main`, `subsdk*`) and, per function, its size in bytes and one
or more fingerprints. A fingerprint is the SHA-256 of the function's instruction words with the bits that change
between builds masked out: the immediates of `adrp`, `add` / `ldr` page offsets that follow an `adrp`, and `bl` / `b`
targets, so the same source compiled into another game hashes the same (nxnative's `dm/tools/nso_match.py` does
this for its rewriter, MIT, Copyright (c) 2026 seedds). Function starts come from the lifter's discovery, which every
build already runs. A rule that matches nowhere is a plain log line: most games ship another engine.

## Code rewrites in the lifter

A new row kind in `lift/cradlelift/patches.py`, resolved when the table is loaded against the ExeFS:

    match <set> <module> <rule>      the sites of engine rule <rule> (lift/engines/<engine>.toml), each found as
                                     function offset + word, become `site` rows of <set>

`lift/engines/unity2018.toml` would hold the rule with its functions (size, fingerprints) and cuts (offset in the
function, original word, replacement word, why). The resolved sites are written into `patches.h`'s comment block and
the manifest, so a build says which functions matched where. Until that exists, a game writes the sites as ordinary
`site` rows with a comment that they are to be replaced by the `match` row (Raging Loop: `lift/patches-100.txt`).

## Unity 2018: `ThreadedStreamBuffer`

Unity 2018's ring buffer between the main thread and its workers wakes a sleeping side with a Dekker handshake on
two words: a store-release of one's "sleeping" flag (or position), then a plain `ldr` of the other side's position (or
flag). AArch64 lets that load complete before the earlier store-release is visible, so both sides can miss each other
and the game stops presenting (seen on Apple cores; nxnative `dm/tools/engine_patches.py`, Unity 2018's
ThreadedStreamBuffer rule, checked on Unity 2018.3.10f1 and 2018.4.x). The fix turns each of those eight loads in four
functions into `ldar`. On an x86-64 host the lifted plain load is already ordered after an earlier store by the
hardware (TSO), but the C compiler may still move it, so the rewrite is applied on every host.

| Function (role) | Size | Cuts (offset in the function) |
|---|---|---|
| reader going to sleep | 528 | +0x120 `ldr w8,[x8]` -> `ldar` |
| reader | 824 | +0x13c, +0x234, +0x2b8 |
| writer | 828 | +0x148, +0x238, +0x2bc |
| writer going to sleep | 576 | +0x168 `ldr w9,[x9]` -> `ldar` |

## Engine facts: Unreal

`gen` runs `lift/cradlelift/unreal.py` on every lifted module and hands what it finds to the runtime as a table
(`lift/rt/engine_facts.h`, `<mod>/<mod>_engine.c`; lift/README.md, "Engine facts"). `hos/core/engine_ue.c` takes the
table at start-up, logs each fact on the first present, and on every present writes what the settings ask for:

| Setting | Writes | Why |
|---|---|---|
| `UE_FPS=30` or `60` | `t.MaxFPS` (float) to the value, `rhi.SyncInterval` (int, or `nvn.SyncInterval`) to 60 / value, both threads' copies, whenever the game sets another | Unreal sleeps out its own frame limit and asks for its present interval (Orbitals: 30 and 2); the pacer follows the interval it asks for. Off by default: the game's own rate |
| `UE_CVARS="name=value,name=value"` | Assigns int32 or float values by registered name, using the fact’s type. Applied after module constructors and kept on presents. Logs each applied value once | Blank by default. Explicit assignments override game defaults and take precedence for the assigned variables |
| `UE_TEXTURE_POOL=<MB>` | `r.Streaming.PoolSize` raised to it whenever the game sets a smaller one; a larger one or -1 stays | The texture streamer drops the top mips past its pool; the engine reads the variable again when it changes. Off by default |

The variables hold at +0x10 the pointer to their value: the game thread's copy, then the render thread's (nxnative
`dm/host/hle_fpslock.c`, `hle_uecvar.c`, MIT, Copyright (c) 2026 seedds).


`UE_CVARS` uses the port's settings prefix in the environment and the bare key in its settings file or
`--set`. The lifter emits typed facts for known numeric `TAutoConsoleVariable` registrations, including
primary and secondary screen percentage, dynamic-resolution controls, and temporal upsampling. UE CVar
names are matched case insensitively. Assignments write the two value copies directly. Settings that need
a sink, a change callback, or a resource rebuild still need the port to invoke the corresponding engine path.
Removing an assignment leaves the game free to write the value again.
