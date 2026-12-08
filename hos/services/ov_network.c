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
        hos_mark_output(p, sizeof msg);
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

// ---- The typed forms of Switch 2 SDKs (Family/Type/Protocol, Level/Option, SockAddr, AddrInfo, MsgFlag), its
// Initialize variants and eventfd, from orbitals-cradle runtime/sdk/ov/ov_socket.c's names (Orbitals 0.2.0, SDK
// 21.4.2), offline as above. nn::socket::EventFd's SDK code aborts without a bsd session, so it fails with ENETDOWN
// here: Orbitals asks for one only for its online services (gRPC), after its availability check.
static void ov_is_initialized(Cpu *c) { ret_x(c, 1); }
static void ov_nothing(Cpu *c) { (void)c; }
// int GetAddrInfo(...): no resolver offline; *out is cleared so a FreeAddrInfo of it frees nothing
static void ov_gai_typed(Cpu *c) {
    void **out = arg_p(c, 3);
    if (out) *out = NULL;
    hos_mark_output(out, sizeof *out);
    ret_x(c, NX_EAI_FAIL);
}
HOST_OVERRIDE("_ZN2nn6socket8internal10InitializeEi", ov_initialize);
HOST_OVERRIDE("_ZN2nn6socket6detail10InitializeEPvmmi", ov_initialize);
HOST_OVERRIDE("_ZN2nn6socket6detail10InitializeERKNS0_6ConfigE", ov_initialize);
HOST_OVERRIDE("_ZN2nn6socket13IsInitializedEv", ov_is_initialized);
HOST_OVERRIDE("_ZN2nn6socket12SetAllocatorEPNS_14MemoryResourceE", ov_nothing);
HOST_OVERRIDE("_ZN2nn6socket12GetLastErrorEv", ov_get_errno);   // nn::socket::Errno: the same numbers
HOST_OVERRIDE("_ZN2nn6socket6SocketENS0_6FamilyENS0_4TypeENS0_8ProtocolE", ov_down);
HOST_OVERRIDE("_ZN2nn6socket4BindEiPKNS0_8SockAddrEj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket10SetSockOptEiNS0_5LevelENS0_6OptionEPKvj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket8RecvFromEiPvmNS0_7MsgFlagEPNS0_8SockAddrEPj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket6SendToEiPKvmNS0_7MsgFlagEPKNS0_8SockAddrEj", ov_down);
HOST_OVERRIDE("_ZN2nn6socket7EventFdEmNS0_12EventFdFlagsE", ov_down);
HOST_OVERRIDE("_ZN2nn6socket11EventFdReadEiPm", ov_down);
HOST_OVERRIDE("_ZN2nn6socket12EventFdWriteEim", ov_down);
HOST_OVERRIDE("_ZN2nn6socket11GetAddrInfoEPKcS2_PKNS0_8AddrInfoEPPS3_", ov_gai_typed);
HOST_OVERRIDE("_ZN2nn6socket12FreeAddrInfoEPNS0_8AddrInfoE", ov_free_addrinfo);

// ---- nn::ssl: Result nnsslInitialize(void) / nnsslFinalize(void), nn::ssl::Context::Create(SslVersion)
#define SSL_R_UNAVAILABLE RT_RESULT(123, 201)   // module ssl; no connection can be made
static void ov_ssl_ok(Cpu *c) { ret_x(c, 0); }
static void ov_ssl_unavailable(Cpu *c) { ret_x(c, SSL_R_UNAVAILABLE); }
HOST_OVERRIDE("nnsslInitialize", ov_ssl_ok);
HOST_OVERRIDE("nnsslFinalize", ov_ssl_ok);
HOST_OVERRIDE("_ZN2nn3ssl10InitializeEv", ov_ssl_ok);
HOST_OVERRIDE("_ZN2nn3ssl8FinalizeEv", ov_ssl_ok);
HOST_OVERRIDE("_ZN2nn3ssl7Context6CreateENS1_10SslVersionE", ov_ssl_unavailable);
