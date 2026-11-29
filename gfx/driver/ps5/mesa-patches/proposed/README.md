# Proposed driver patches (not in the recipe yet)

Changes to the PS5 RADV port that follow from checking how it uses the firmware's GPU driver, suspend points and
video output. None of them has been built or run on a console, so `tools/radv_build.py` does not apply them (the recipe
is 0001-0010). Each moves into the recipe, renumbered, only after the console checks below pass; the driver's build id
then changes and the Mac-warmed shader caches must be made again.

| Patch | What | Why |
|---|---|---|
| 0011 | The queue's completion marker and the GPU clock value are written past the GL2 cache | A value the CPU polls must not stay in the GL2; today waits finish only because the next suspend point writes the cache back, and a clock read can spin up to a second under the submit lock |
| 0012 | Suspend points are made under the same lock as submissions, wait for the previous one to finish, and one is made every 50 ms when nothing is submitted | The system expects the title to reach a suspend point regularly (the kernel log before a power-off read "suspendPoint timeout 200msec"); the port makes them on a detached thread, unordered with submissions, and none at all while the CPU stalls in pipeline builds |
| 0013 | The tessellation-factor ring is given one of the sizes the driver accepts (96 KiB), and a misaligned base is logged | The port passes RADV's 108 KiB, which is not one of them |

Order of the console checks (safest first; stop at the first anomaly):

1. A title that does no GPU work: whether `cnd_timedwait` with the deadlines the port computes (monotonic) returns at
   once on the console's default clock; if it does, the port's waits spin and can starve other SCHED_FIFO threads.
2. Still no GPU work: video output open and buffer registration, and 0012's 50 ms suspend points while idle.
3. The smallest GPU work with 0011 and the full current preset: submit-and-wait latency and calibrated timestamps.
4. 0012 with the full preset, a short run with the kernel log captured.
5. 0013 only with a title that draws with tessellation.
6. Only with a plan the owner approves: draining at each submission boundary instead of `RADV_PS5_SYNC_CS`.
