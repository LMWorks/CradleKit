# Proposed driver patches

All three previously proposed patches (`0011`–`0013`) were promoted into the active console recipe on 2026-11-30 alongside three additional GPU-hang fixes (`0009`–`0011` in `../`):

| Former | Now in `../` | Summary |
|---|---|---|
| `proposed/0011` | `0006` | `RELEASE_MEM` `CACHE_POLICY = kBypass` (`3u << 25`) for CPU-polled queue markers and GPU clock reads |
| `proposed/0012` | `0007` | Serialize `sceAgcSuspendPoint()` with `sceAgcDriverSubmitDcb()`, still one after each submission (no wait for the previous), 50 ms idle heartbeat |
| `proposed/0013` | `0008` | Clamp tessellation factor ring (32 KiB steps up to `256 KiB - 8`) and HS off-chip buffering (`{127, 255, 383, 511}` for 4–16 MiB) to AGC steps |
| — | `0009` | Initialize `info->spi_cu_en = ~0u` and inherit `has_zero_index_buffer_bug` + `has_two_planes_iterate256_bug` from `CHIP_GFX1013` |
| — | `0010` | Fix `cnd_timedwait()` deadline clock in `radv_ps5_sync.c` (`TIME_UTC` / `CLOCK_REALTIME` instead of monotonic) |
| — | `0011` | Emit `CS_PARTIAL_FLUSH` before every AGC submission boundary by default (`RADV_PS5_SUBMIT_CS_FLUSH=0` to disable) |

None of `0006`–`0011` changes `compiler_info`, compiled shader ISA, or `radv_device_init_cache_key`, so `BUILD_ID` (`b6df0e38...`) and existing Mac-warmed shader caches remain valid.

## Console verification checklist (safest first; stop at the first anomaly)

1. **No-GPU title**: verify `cnd_timedwait()` (`0010`) sleeps instead of spinning, video output opens cleanly, and `0007`'s 50 ms idle suspend points do not trigger `suspendPoint timeout 200msec` in `klog`.
2. **Smallest GPU work with full preset**: check submit-and-wait latency (`0006`), calibrated GPU timestamps (`0006`), and `radv/ps5 submissions: ... cs_flush=1` (`0011`).
3. **Short gameplay run with `klog` captured**: verify `0007` eliminates `suspendPoint timeout 200msec` during pipeline compile stalls and `suspend_ms` stays bounded.
4. **Tessellation workload**: verify `0008` (96 KiB TFRing, 4 MiB HS off-chip step) draws cleanly with no ring warnings or faults.
5. **Optional perf experiment (only with user-approved plan)**: test `RADV_PS5_LATE_ALLOC=gfx10` (`0009` fixes `spi_cu_en`) or relaxing `RADV_DEBUG=syncshaders` with `0011`'s per-submission `CS_PARTIAL_FLUSH`.
