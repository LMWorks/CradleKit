// SPDX-License-Identifier: GPL-3.0-or-later
// Switch 2 controllers (Pro Controller 2, Joy-Con 2) over Bluetooth LE, which SDL does not drive (SDL 3.4 has them
// over USB only): between a transport (linux/switch2_bluez.c: BlueZ over D-Bus; win32/switch2_win.c: WinRT) and the
// session (switch2.cpp), which speaks the protocol (switch2_proto.h) and lists each pad as an input device. Internal;
// C, as the transports are carried over in C. Ported from DKB Recomp runtime/switch2.h @ 465a0f1 (itself from
// adriadam10/mkw-recomp, MIT): the SDL virtual gamepad is gone, a pad is a device of the input registry.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct S2Link S2Link;   // one connected controller, the transport's
typedef struct S2Session S2Session;

typedef struct {
    int (*write_cmd)(S2Link *l, const uint8_t *d, size_t n);   // to S2_UUID_CMD_WR, without response; 0 on failure
    int (*write_vib)(S2Link *l, const uint8_t *d, size_t n);   // to the vibration characteristic, if it has one
    int (*start_input)(S2Link *l);                              // notifications of S2_UUID_INPUT on
    void (*pump)(int ms);   // the transport's events for up to ms (replies and reports reach the session from here), and
                            // switch2_tick when it is due: every wait of the transport goes through it
    void (*log_link)(S2Link *l);   // optional: the link's own figures in the log (Windows: its connection interval)
} S2LinkOps;

void s2_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
uint64_t switch2_now_ns(void);
uint32_t switch2_random(void);
// The transport's thread (linux/, win32/; a stub that logs elsewhere). level 2 logs every advertising device once.
void switch2_transport_start(int level);

S2Session *switch2_new(S2Link *l, const S2LinkOps *ops, uint16_t pid, int use, const uint8_t host[6]);
int switch2_handshake(S2Session *s);
void switch2_reply(S2Session *s, const uint8_t *d, size_t n);               // a S2_UUID_CMD_RSP notification
void switch2_report(S2Session *s, const uint8_t *d, size_t n, uint64_t at);  // a S2_UUID_INPUT notification
void switch2_tick(void);                                                     // every ~15 ms: rumble, keep-alive
void switch2_close(S2Session *s);                                            // disconnected: its device goes

#ifdef __cplusplus
}
#endif
