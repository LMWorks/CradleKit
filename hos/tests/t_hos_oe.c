// SPDX-License-Identifier: GPL-3.0-or-later
#include "oe_messages.h"
#include "t.h"

int kern_exit_started;
void rt_log(const char *fmt, ...) { (void)fmt; }

static OeMessages blocking;
static uint32_t received;
static int popped, released;

static void wait_for_release(void *arg) {
    released = oe_wait_close(arg, 2000000000);
}

static void consume(void *arg) {
    (void)arg;
    popped = oe_receive(&blocking, &received, 1);
}

int main(void) {
    OeMessages plain = {0}, q = {0};
    uint32_t m = 0;
    oe_section(&plain, 0);
    T_CHECK(oe_request_close(&plain));
    oe_section(&plain, 1);
    T_CHECK(oe_wait_close(&plain, 0));
    T_CHECK(!oe_receive(&plain, &m, 0));

    oe_section(&q, 1);
    for (unsigned i = 0; i < 33; i++) oe_enqueue(&q, 100 + i);
    T_CHECK(oe_request_close(&q));
    T_CHECK(oe_receive(&q, &m, 0) && m == OE_MSG_EXIT_REQUEST);
    T_CHECK(!oe_request_close(&q));
    for (unsigned i = 0; i < 32; i++) T_CHECK(oe_receive(&q, &m, 0) && m == 100 + i);
    T_CHECK(!oe_receive(&q, &m, 0));
    oe_section(&q, 1);
    oe_section(&q, 0);
    T_CHECK(!oe_wait_close(&q, 1000000));
    oe_section(&q, 0);
    T_CHECK(oe_wait_close(&q, 0));

    oe_section(&blocking, 1);
    PlatThread *t = plat_thread_new(consume, NULL, "pop");
    if (!t) return 1;
    if (plat_thread_join_ns(t, 10000000)) return 1;
    T_CHECK(oe_request_close(&blocking));
    if (!plat_thread_join_ns(t, 1000000000)) return 1;
    T_CHECK(popped && received == OE_MSG_EXIT_REQUEST);
    t = plat_thread_new(wait_for_release, &blocking, "close");
    if (!t) return 1;
    if (plat_thread_join_ns(t, 10000000)) return 1;
    oe_section(&blocking, 0);
    if (!plat_thread_join_ns(t, 1000000000)) return 1;
    T_CHECK(released);
    t = plat_thread_new(consume, NULL, "stop");
    if (!t) return 1;
    if (plat_thread_join_ns(t, 10000000)) return 1;
    __atomic_store_n(&kern_exit_started, 1, __ATOMIC_RELEASE);
    if (!plat_thread_join_ns(t, 1000000000)) return 1;
    T_CHECK(!popped);
    return T_DONE();
}
