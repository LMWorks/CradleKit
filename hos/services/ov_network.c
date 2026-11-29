// SPDX-License-Identifier: GPL-3.0-or-later
// nn::socket and nn::ssl on an offline host. The libraries initialise (no bsd:u or ssl session is opened); every socket
// call fails as on a console without a network, with ENETDOWN, name lookups with EAI_FAIL, and an ssl context cannot
// be made. A game that goes online later needs
// the host's sockets here (nxnative dm/host/hle_net.c maps them). The pure helpers (InetPton, InetHtonl, ...) stay the
// SDK's own code.
#include <stdint.h>
#include <string.h>

#include "host.h"
#include "platform.h"

#define NX_ENETDOWN 50   // Horizon's BSD errno
#define NX_EBADF 9
#define NX_EAI_FAIL 4

static _Thread_local int32_t last_errno;   // a guest thread is one host thread

static void fail(Cpu *c, int32_t e) {
    last_errno = e;
    ret_x(c, (uint64_t)(int64_t)-1);
}

static int told;
// Result Initialize(void *memory, size_t size, size_t allocator_pool, int concurrency) and Initialize(const Config &)
static void ov_initialize(Cpu *c) {
    if (!told++) rt_log("socket: offline host; sockets fail with ENETDOWN");
    ret_x(c, 0);
}
static void ov_finalize(Cpu *c) { ret_x(c, 0); }
static void ov_down(Cpu *c) { fail(c, NX_ENETDOWN); }
static void ov_close(Cpu *c) { fail(c, NX_EBADF); }
static void ov_get_errno(Cpu *c) { ret_x(c, (uint64_t)(uint32_t)last_errno); }
static void ov_set_errno(Cpu *c) { last_errno = (int32_t)arg_x(c, 0); }
// int GetAddrInfo(const char *, const char *, const addrinfo *, addrinfo **out) / GetNameInfo(...)
static void ov_gai(Cpu *c) { ret_x(c, NX_EAI_FAIL); }
static void ov_free_addrinfo(Cpu *c) { (void)c; }
// const char *GAIStrError(int): a string in guest-visible memory
static void ov_gai_strerror(Cpu *c) {
    static char *text;
    if (!text) {
        static const char msg[] = "the host is offline";
        char *p = mem_kernel_alloc(sizeof msg, 16);
        memcpy(p, msg, sizeof msg);
        text = p;
    }
    ret_x(c, (uint64_t)(uintptr_t)text);
}

HOST_OVERRIDE("_ZN2nn6socket10InitializeEPvmmi", ov_initialize);
HOST_OVERRIDE("_ZN2nn6socket10InitializeERKNS0_6ConfigE", ov_initialize);
HOST_OVERRIDE("_ZN2nn6socket8FinalizeEv", ov_finalize);
HOST_OVERRIDE("_ZN2nn6socket12GetLastErrnoEv", ov_get_errno);
HOST_OVERRIDE("_ZN2nn6socket12SetLastErrnoEi", ov_set_errno);
HOST_OVERRIDE("_ZN2nn6socket11GetAddrInfoEPKcS2_PK8addrinfoPPS3_", ov_gai);
HOST_OVERRIDE("_ZN2nn6socket11GetNameInfoEPK8sockaddrjPcjS4_ji", ov_gai);
HOST_OVERRIDE("_ZN2nn6socket12FreeAddrInfoEP8addrinfo", ov_free_addrinfo);
HOST_OVERRIDE("_ZN2nn6socket11GAIStrErrorEi", ov_gai_strerror);
HOST_OVERRIDE("_ZN2nn6socket5CloseEi", ov_close);
HOST_OVERRIDE("_ZN2nn6socket6SocketEiii", ov_down);
HOST_OVERRIDE("_ZN2nn6socket10SetSockOptEiiiPKvj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket11GetSockNameEiP8sockaddrPj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket4BindEiPK8sockaddrj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket4PollEP6pollfdmi", ov_down);
HOST_OVERRIDE("_ZN2nn6socket4RecvEiPvmi", ov_down);
HOST_OVERRIDE("_ZN2nn6socket4SendEiPKvmi", ov_down);
HOST_OVERRIDE("_ZN2nn6socket5FcntlEiiz", ov_down);
HOST_OVERRIDE("_ZN2nn6socket6AcceptEiP8sockaddrPj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket6ListenEii", ov_down);
HOST_OVERRIDE("_ZN2nn6socket6SelectEiP6fd_setS2_S2_P7timeval", ov_down);
HOST_OVERRIDE("_ZN2nn6socket6SendToEiPKvmiPK8sockaddrj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket7ConnectEiPK8sockaddrj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket8RecvFromEiPvmiP8sockaddrPj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket8ShutdownEii", ov_down);

// ---- nn::ssl: Result nnsslInitialize(void) / nnsslFinalize(void), nn::ssl::Context::Create(SslVersion)
#define SSL_R_UNAVAILABLE RT_RESULT(123, 201)   // module ssl; no connection can be made
static void ov_ssl_ok(Cpu *c) { ret_x(c, 0); }
static void ov_ssl_unavailable(Cpu *c) { ret_x(c, SSL_R_UNAVAILABLE); }
HOST_OVERRIDE("nnsslInitialize", ov_ssl_ok);
HOST_OVERRIDE("nnsslFinalize", ov_ssl_ok);
HOST_OVERRIDE("_ZN2nn3ssl10InitializeEv", ov_ssl_ok);
HOST_OVERRIDE("_ZN2nn3ssl8FinalizeEv", ov_ssl_ok);
HOST_OVERRIDE("_ZN2nn3ssl7Context6CreateENS1_10SslVersionE", ov_ssl_unavailable);
