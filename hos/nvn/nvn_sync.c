// SPDX-License-Identifier: GPL-3.0-or-later
#include "nvn_api.h"
#include "platform.h"

// Keep host wait objects out of guest sync storage. All waiters recheck their own sync after a broadcast.
static PlatMutex sync_lock = PLAT_MUTEX_INIT;
static PlatCond sync_cv = PLAT_COND_INIT;
static unsigned sync_waiters;

void nvn_sync_publish(sync_t *s, uint32_t state) {
    plat_mutex_lock(&sync_lock);
    __atomic_store_n(&s->fenced, state, __ATOMIC_RELEASE);
    if (sync_waiters) plat_cond_broadcast(&sync_cv);
    plat_mutex_unlock(&sync_lock);
}

void nvn_sync_park(const sync_t *s, uint64_t t0, uint64_t timeout) {
    plat_mutex_lock(&sync_lock);
    // Check under the publisher's lock so a completion cannot slip between the check and sleep.
    if (!__atomic_load_n(&s->fenced, __ATOMIC_ACQUIRE)) {
        uint64_t elapsed = t0 ? plat_now_ns() - t0 : 0;
        if (elapsed < timeout) {
            // Shutdown and device loss may have no publisher.
            uint64_t left = timeout - elapsed;
            sync_waiters++;
            plat_cond_wait_ns(&sync_cv, &sync_lock, left < 1000000 ? left : 1000000);
            sync_waiters--;
        }
    }
    plat_mutex_unlock(&sync_lock);
}
