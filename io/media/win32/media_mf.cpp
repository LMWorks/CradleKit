// SPDX-License-Identifier: GPL-3.0-or-later
// Media Foundation (CIO_MB_MEDIA_FOUNDATION, Windows): the system's decoder MFTs (Microsoft's H.264 decoder; the HEVC,
// VP9 and AV1 ones of the Store's video extensions where installed) on a D3D11 device of this component's, through
// which they decode with DXVA on the GPU. No FFmpeg in the decode path. Only synchronous MFTs are used (Microsoft's
// are; vendors' asynchronous hardware MFTs are skipped). Output: the MFT's own NV12 / P010 texture array slices
// (CIO_GPU_D3D11), imported into the renderer's VkDevice by win32/d3d11_vk.cpp when it gave one, or CPU planes (the
// buffer's Lock2D copies it down). The D3D11 device is on the renderer's adapter (its LUID) when a VkDevice was given,
// else on device_hint[MEDIA_FOUNDATION] (a DXGI adapter index), else the first adapter.
// What Grapnel's host/mf_av1.c (GPL-3.0) does for AV1 with CPU output was the starting point for the MFT handling.
#define COBJMACROS
#include <initguid.h>
#include <windows.h>
#include <d3d10.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mftransform.h>
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

using namespace cio::media;

namespace {

// ---- the process's D3D11 device and DXGI device manager

PlatMutex g_mu = PLAT_MUTEX_INIT;
struct {
    int started;          // 1 MFStartup done, -1 failed
    ID3D11Device *dev;
    IMFDXGIDeviceManager *mgr;
    UINT token;
    LUID luid;
} G;

static bool com() {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);   // (per thread; S_FALSE or RPC_E_CHANGED_MODE: either works)
    cio::Lock l(&g_mu);
    if (!G.started) G.started = SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET)) ? 1 : -1;
    return G.started > 0;
}

static void wide_to(char *out, size_t cap, const WCHAR *w) {
    size_t i = 0;
    for (; w && w[i] && i + 1 < cap; i++) out[i] = w[i] < 128 ? (char)w[i] : '?';
    out[i] = 0;
}

// The device manager for the adapter wanted (a new reference), or NULL
static IMFDXGIDeviceManager *manager(Stream *s) {
    int adapter = -1;
    if (s->have_vk) adapter = adapter_for_vk(&s->vk);
    if (adapter < 0) {
        char hint[128];
        device_hint(CIO_MB_MEDIA_FOUNDATION, hint, sizeof hint);
        if (hint[0]) adapter = atoi(hint);
    }
    cio::Lock l(&g_mu);
    IDXGIFactory1 *f = nullptr;
    IDXGIAdapter1 *a = nullptr;
    DXGI_ADAPTER_DESC1 ad = {};
    if (SUCCEEDED(CreateDXGIFactory1(IID_IDXGIFactory1, (void **)&f))) {
        if (f->EnumAdapters1(adapter >= 0 ? (UINT)adapter : 0, &a) == S_OK) a->GetDesc1(&ad);
        f->Release();
    }
    if (G.mgr && a && !memcmp(&ad.AdapterLuid, &G.luid, sizeof G.luid)) {
        a->Release();
        G.mgr->AddRef();
        return G.mgr;
    }
    if (G.mgr) { G.mgr->Release(); G.mgr = nullptr; }
    if (G.dev) { G.dev->Release(); G.dev = nullptr; }
    static const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    HRESULT hr = D3D11CreateDevice(a, a ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE, nullptr,
                                   D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, 2,
                                   D3D11_SDK_VERSION, &G.dev, nullptr, nullptr);
    if (a) a->Release();
    if (FAILED(hr)) { cio::log("media/mf: no D3D11 video device (%#lx)", (unsigned long)hr); G.dev = nullptr; return nullptr; }
    ID3D10Multithread *mt = nullptr;
    if (SUCCEEDED(G.dev->QueryInterface(IID_ID3D10Multithread, (void **)&mt))) { mt->SetMultithreadProtected(TRUE); mt->Release(); }
    if (FAILED(MFCreateDXGIDeviceManager(&G.token, &G.mgr)) || FAILED(G.mgr->ResetDevice(G.dev, G.token))) {
        if (G.mgr) G.mgr->Release();
        G.mgr = nullptr;
        return nullptr;
    }
    G.luid = ad.AdapterLuid;
    char name[128];
    wide_to(name, sizeof name, ad.Description);
    cio::log("media/mf: D3D11 device on %s", name[0] ? name : "the default adapter");
    G.mgr->AddRef();
    return G.mgr;
}

// ---- streams

enum { kHeld = 32, kTimes = 64 };
struct Held { IMFSample *sample; IMFMediaBuffer *locked; int used; };
struct Mf {
    IMFTransform *mft;
    IMFDXGIDeviceManager *mgr;
    GUID out_sub;
    UINT32 coded_w, coded_h, vis_w, vis_h;
    int provides, eos, drained, d3d;
    DWORD out_size;
    Held held[kHeld];
    struct { int64_t t; uint64_t user; } times[kTimes];   // 100 ns sample time -> the packet's user value
    int ntimes;
};

static Mf *mf(Stream *s) { return (Mf *)s->impl; }

static const GUID *subtype(CioCodec c) {
    switch (c) {
    case CIO_CODEC_H264: return &MFVideoFormat_H264;
    case CIO_CODEC_HEVC: return &MFVideoFormat_HEVC;
    case CIO_CODEC_VP9: return &MFVideoFormat_VP90;
    case CIO_CODEC_AV1: return &MFVideoFormat_AV1;
    default: return nullptr;
    }
}

static int64_t to_100ns(Stream *s, int64_t t) {
    return t == INT64_MIN ? 0 : mul_div(t, s->cfg.time_base_num * 10000000, s->cfg.time_base_den);
}
static int64_t from_100ns(Stream *s, int64_t t) { return mul_div(t, s->cfg.time_base_den, s->cfg.time_base_num * 10000000); }

static bool set_output(Mf *m) {
    for (DWORD i = 0;; i++) {
        IMFMediaType *t = nullptr;
        if (FAILED(m->mft->GetOutputAvailableType(0, i, &t))) return false;
        GUID sub;
        bool ok = SUCCEEDED(t->GetGUID(MF_MT_SUBTYPE, &sub)) && (IsEqualGUID(sub, MFVideoFormat_NV12) || IsEqualGUID(sub, MFVideoFormat_P010)) &&
                  SUCCEEDED(m->mft->SetOutputType(0, t, 0));
        if (ok) {
            m->out_sub = sub;
            UINT64 fs = 0;
            if (SUCCEEDED(t->GetUINT64(MF_MT_FRAME_SIZE, &fs))) { m->coded_w = (UINT32)(fs >> 32); m->coded_h = (UINT32)fs; }
            MFVideoArea area;
            if (SUCCEEDED(t->GetBlob(MF_MT_MINIMUM_DISPLAY_APERTURE, (UINT8 *)&area, sizeof area, nullptr))) {
                m->vis_w = (UINT32)area.Area.cx;
                m->vis_h = (UINT32)area.Area.cy;
            } else {
                m->vis_w = m->coded_w;
                m->vis_h = m->coded_h;
            }
        }
        t->Release();
        if (ok) break;
    }
    MFT_OUTPUT_STREAM_INFO info = {};
    if (SUCCEEDED(m->mft->GetOutputStreamInfo(0, &info))) {
        m->provides = (info.dwFlags & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES)) != 0;
        m->out_size = info.cbSize;
    }
    return true;
}

static void mf_close(Stream *s) {
    Mf *m = mf(s);
    if (!m) return;
    for (int i = 0; i < kHeld; i++) {
        if (m->held[i].locked) {
            IMF2DBuffer *b2 = nullptr;
            if (SUCCEEDED(m->held[i].locked->QueryInterface(IID_IMF2DBuffer, (void **)&b2))) { b2->Unlock2D(); b2->Release(); }
            else m->held[i].locked->Unlock();
            m->held[i].locked->Release();
        }
        if (m->held[i].sample) m->held[i].sample->Release();
    }
    if (m->mft) {
        m->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
        m->mft->Release();
    }
    if (m->mgr) m->mgr->Release();
    free(m);
    s->impl = nullptr;
}

static int mf_open(Stream *s) {
    const GUID *sub = subtype(s->cfg.codec);
    if (!sub || !com()) return CIO_MEDIA_ERR_NO_BACKEND;
    MFT_REGISTER_TYPE_INFO in = {MFMediaType_Video, *sub};
    IMFActivate **acts = nullptr;
    UINT32 n = 0;
    if (FAILED(MFTEnumEx(MFT_CATEGORY_VIDEO_DECODER, MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER, &in, nullptr, &acts, &n)) || !n) {
        cio::log("media/mf: no %s decoder MFT installed", cio_media_codec_name(s->cfg.codec));
        CoTaskMemFree(acts);
        return CIO_MEDIA_ERR_NO_BACKEND;
    }
    Mf *m = (Mf *)calloc(1, sizeof(Mf));
    if (!m) {
        for (UINT32 i = 0; i < n; i++) acts[i]->Release();
        CoTaskMemFree(acts);
        return CIO_MEDIA_ERR_NOMEM;
    }
    s->impl = m;
    char name[128] = "?";
    for (UINT32 i = 0; i < n && !m->mft; i++) {
        if (SUCCEEDED(acts[i]->ActivateObject(IID_IMFTransform, (void **)&m->mft))) {
            WCHAR w[128] = L"";
            acts[i]->GetString(MFT_FRIENDLY_NAME_Attribute, w, 128, nullptr);
            wide_to(name, sizeof name, w);
        }
    }
    for (UINT32 i = 0; i < n; i++) acts[i]->Release();
    CoTaskMemFree(acts);
    if (!m->mft) { mf_close(s); return CIO_MEDIA_ERR_NO_BACKEND; }
    // DXVA on our device when the MFT takes one
    IMFAttributes *attrs = nullptr;
    UINT32 aware = 0;
    if (SUCCEEDED(m->mft->GetAttributes(&attrs)) && attrs) {
        attrs->GetUINT32(MF_SA_D3D11_AWARE, &aware);
        // Low-latency mode always: without it Microsoft's H.264 decoder holds pictures back (35 ms on average at
        // 1080p, against 3 to 5 ms with it; display order is kept either way, t_io_media checks it)
        attrs->SetUINT32(MF_LOW_LATENCY, TRUE);
        attrs->Release();
    }
    if (aware && (m->mgr = manager(s)) && SUCCEEDED(m->mft->ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, (ULONG_PTR)m->mgr))) {
        m->d3d = 1;
        IMFAttributes *oa = nullptr;
        if (SUCCEEDED(m->mft->GetOutputStreamAttributes(0, &oa)) && oa) {
            oa->SetUINT32(MF_SA_MINIMUM_OUTPUT_SAMPLE_COUNT, 16);   // frames the caller holds while the MFT goes on
            oa->SetUINT32(MF_SA_D3D11_BINDFLAGS, D3D11_BIND_DECODER | D3D11_BIND_SHADER_RESOURCE);
            oa->Release();
        }
    } else if (m->mgr) {
        m->mgr->Release();
        m->mgr = nullptr;
    }
    IMFMediaType *t = nullptr;
    MFCreateMediaType(&t);
    t->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    t->SetGUID(MF_MT_SUBTYPE, *sub);
    t->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    if (s->cfg.width > 0 && s->cfg.height > 0)
        t->SetUINT64(MF_MT_FRAME_SIZE, (UINT64)(UINT32)s->cfg.width << 32 | (UINT32)s->cfg.height);
    HRESULT hr = m->mft->SetInputType(0, t, 0);
    t->Release();
    if (FAILED(hr)) {
        cio::log("media/mf: %s refused the %s input type (%#lx)", name, cio_media_codec_name(s->cfg.codec), (unsigned long)hr);
        mf_close(s);
        return CIO_MEDIA_ERR_NO_BACKEND;
    }
    set_output(m);
    m->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
    m->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
    cio::log("media/mf: %s on %s (%s)", cio_media_codec_name(s->cfg.codec), name, m->d3d ? "DXVA, D3D11 frames" : "CPU frames");
    return CIO_MEDIA_OK;
}

static int mf_send(Stream *s, const CioMediaPacket *p) {
    Mf *m = mf(s);
    if (p->flags & CIO_PKT_EOS) {
        m->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
        m->mft->ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
        m->eos = 1;
        return CIO_MEDIA_OK;
    }
    IMFSample *smp = nullptr;
    IMFMediaBuffer *b = nullptr;
    if (FAILED(MFCreateSample(&smp)) || FAILED(MFCreateMemoryBuffer((DWORD)p->size, &b))) {
        if (smp) smp->Release();
        return CIO_MEDIA_ERR_NOMEM;
    }
    BYTE *d = nullptr;
    if (FAILED(b->Lock(&d, nullptr, nullptr))) {
        b->Release();
        smp->Release();
        return CIO_MEDIA_ERR_DECODE;
    }
    memcpy(d, p->data, p->size);
    b->Unlock();
    b->SetCurrentLength((DWORD)p->size);
    smp->AddBuffer(b);
    b->Release();
    int64_t t = to_100ns(s, p->pts);
    smp->SetSampleTime(t);
    if (p->flags & CIO_PKT_KEY) smp->SetUINT32(MFSampleExtension_CleanPoint, TRUE);
    HRESULT hr = m->mft->ProcessInput(0, smp, 0);
    smp->Release();
    if (hr == MF_E_NOTACCEPTING) return CIO_MEDIA_AGAIN;
    if (FAILED(hr)) {
        static int told;
        if (told++ < 8) cio::log("media/mf: ProcessInput: %#lx", (unsigned long)hr);
        return CIO_MEDIA_ERR_DECODE;
    }
    m->times[m->ntimes % kTimes].t = t;
    m->times[m->ntimes % kTimes].user = p->user;
    m->ntimes++;
    return CIO_MEDIA_OK;
}

static int mf_receive(Stream *s, CioMediaFrame *out) {
    Mf *m = mf(s);
    Held *h = nullptr;
    for (int i = 0; i < kHeld && !h; i++)
        if (!__atomic_load_n(&m->held[i].used, __ATOMIC_ACQUIRE)) h = &m->held[i];
    if (!h) return CIO_MEDIA_ERR_NOMEM;
    for (int tries = 0; tries < 4; tries++) {
        MFT_OUTPUT_DATA_BUFFER ob = {};
        IMFSample *own = nullptr;
        if (!m->provides) {
            IMFMediaBuffer *b = nullptr;
            DWORD size = m->out_size ? m->out_size : m->coded_w * m->coded_h * 3;
            if (FAILED(MFCreateSample(&own)) || FAILED(MFCreateMemoryBuffer(size, &b))) {
                if (own) own->Release();
                return CIO_MEDIA_ERR_NOMEM;
            }
            own->AddBuffer(b);
            b->Release();
            ob.pSample = own;
        }
        DWORD status = 0;
        HRESULT hr = m->mft->ProcessOutput(0, 1, &ob, &status);
        if (ob.pEvents) ob.pEvents->Release();
        if (hr == MF_E_TRANSFORM_STREAM_CHANGE) {
            if (own) own->Release();
            set_output(m);
            continue;
        }
        if (hr == MF_E_TRANSFORM_NEED_MORE_INPUT) {
            if (own) own->Release();
            return m->eos ? CIO_MEDIA_EOF : CIO_MEDIA_AGAIN;
        }
        if (FAILED(hr) || !ob.pSample) {
            if (own) own->Release();
            static int told;
            if (told++ < 8) cio::log("media/mf: ProcessOutput: %#lx", (unsigned long)hr);
            return CIO_MEDIA_ERR_DECODE;
        }
        h->sample = ob.pSample;   // (own, or the MFT's)
        __atomic_store_n(&h->used, 1, __ATOMIC_RELEASE);
        LONGLONG t = 0;
        h->sample->GetSampleTime(&t);
        out->pts = from_100ns(s, t);
        for (int i = 0; i < kTimes && i < m->ntimes; i++)
            if (m->times[i].t == t) { out->user = m->times[i].user; break; }
        out->duration = INT64_MIN;
        out->backend = CIO_MB_MEDIA_FOUNDATION;
        out->width = (int)(s->cfg.width > 0 && (UINT32)s->cfg.width <= m->coded_w ? (UINT32)s->cfg.width : m->vis_w);
        out->height = (int)(s->cfg.height > 0 && (UINT32)s->cfg.height <= m->coded_h ? (UINT32)s->cfg.height : m->vis_h);
        out->format = IsEqualGUID(m->out_sub, MFVideoFormat_P010) ? CIO_PIX_P010 : CIO_PIX_NV12;
        out->matrix = 2;
        out->primaries = out->transfer = 2;
        out->priv_ = h;
        IMFMediaBuffer *b = nullptr;
        IMFDXGIBuffer *dx = nullptr;
        if (SUCCEEDED(h->sample->GetBufferByIndex(0, &b)) && SUCCEEDED(b->QueryInterface(IID_IMFDXGIBuffer, (void **)&dx))) {
            ID3D11Texture2D *tex = nullptr;
            UINT idx = 0;
            if (SUCCEEDED(dx->GetResource(IID_ID3D11Texture2D, (void **)&tex)) && SUCCEEDED(dx->GetSubresourceIndex(&idx))) {
                out->gpu = CIO_GPU_D3D11;
                out->g.d3d11.texture = tex;
                out->g.d3d11.index = idx;
                tex->Release();   // (the sample keeps it)
            }
            dx->Release();
        }
        if (b) b->Release();
        return CIO_MEDIA_OK;
    }
    return CIO_MEDIA_ERR_DECODE;
}

static int mf_map(Stream *, CioMediaFrame *f) {
    Held *h = (Held *)f->priv_;
    if (!h || !h->sample) return CIO_MEDIA_ERR_INVALID;
    IMFMediaBuffer *b = nullptr;
    if (FAILED(h->sample->GetBufferByIndex(0, &b))) return CIO_MEDIA_ERR_DECODE;
    IMF2DBuffer2 *b2 = nullptr;
    BYTE *scan0 = nullptr, *start = nullptr;
    LONG pitch = 0;
    DWORD len = 0;
    UINT rows = 0;
    if (SUCCEEDED(b->QueryInterface(IID_IMF2DBuffer2, (void **)&b2)) &&
        SUCCEEDED(b2->Lock2DSize(MF2DBuffer_LockFlags_Read, &scan0, &pitch, &start, &len))) {
        rows = pitch > 0 ? (UINT)(len / (DWORD)pitch * 2 / 3) : 0;   // the luma rows the buffer has (the coded height)
        b2->Release();
    } else {
        if (b2) b2->Release();
        b->Release();
        return CIO_MEDIA_ERR_DECODE;
    }
    h->locked = b;   // (unlocked at release)
    int bpp = f->format == CIO_PIX_P010 ? 2 : 1;
    (void)bpp;
    f->n_planes = 2;
    f->planes[0] = scan0;
    f->planes[1] = scan0 + (size_t)pitch * rows;
    f->strides[0] = f->strides[1] = (int32_t)pitch;
    return CIO_MEDIA_OK;
}

static void mf_release(Stream *, CioMediaFrame *f) {
    Held *h = (Held *)f->priv_;
    if (!h) return;
    if (h->locked) {
        IMF2DBuffer *b2 = nullptr;
        if (SUCCEEDED(h->locked->QueryInterface(IID_IMF2DBuffer, (void **)&b2))) { b2->Unlock2D(); b2->Release(); }
        h->locked->Release();
        h->locked = nullptr;
    }
    if (h->sample) h->sample->Release();
    h->sample = nullptr;
    __atomic_store_n(&h->used, 0, __ATOMIC_RELEASE);
}

static int mf_flush(Stream *s) {
    Mf *m = mf(s);
    m->mft->ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
    m->mft->ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
    m->eos = 0;
    return CIO_MEDIA_OK;
}

const Backend kMf = {CIO_MB_MEDIA_FOUNDATION,
                     (CIO_MEDIA_H264 ? 1u << CIO_CODEC_H264 : 0) | (CIO_MEDIA_HEVC ? 1u << CIO_CODEC_HEVC : 0) |
                         (CIO_MEDIA_VP9 ? 1u << CIO_CODEC_VP9 : 0) | (CIO_MEDIA_AV1 ? 1u << CIO_CODEC_AV1 : 0),
                     mf_open, mf_send, mf_receive, mf_map, mf_release, mf_flush, mf_close, nullptr, nullptr};

}  // namespace

const Backend *cio::media::platform_backend(CioMediaBackend id) { return id == CIO_MB_MEDIA_FOUNDATION ? &kMf : nullptr; }
