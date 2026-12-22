// SPDX-License-Identifier: GPL-3.0-or-later
// D3D11 frames (Media Foundation's, libavcodec's D3D11VA) into the renderer's VkDevice without a trip through the CPU.
// A decoder's output textures are its own (an array it reuses, not shareable), so each frame is copied on the GPU into
// one ring slot of shareable textures (NT handles), each imported once into the VkDevice (VK_KHR_external_memory_win32,
// D3D11_TEXTURE handle type, a dedicated allocation). The planes are separate textures, R8 (luma) and R8G8 (chroma at
// half size; R16 / R16G16 for 10-bit): an imported NV12 texture's second plane is not where Vulkan's multi-planar
// format puts it on the RTX 4060 (the luma read back right, the chroma did not, and the next submission lost the
// device), so the frame is split by a compute shader (compiled at first use with d3dcompiler_47) from the decoder's
// slice, copied first into an NV12 texture the shader can read. Each slot has a shared ID3D11Fence imported as a
// timeline VkSemaphore (VK_KHR_external_semaphore_win32, D3D12_FENCE handle type): the split signals the frame's
// wait_value; the consumer waits for it and signals wait_value + 1 when done (as with Vulkan Video frames), and D3D11
// waits for that value on the GPU before writing into the slot again. A frame released without use gets its + 1
// signalled from D3D11. The decoder's frame is released as soon as the work is queued.
// The D3D11 device must be on the Vulkan device's adapter (adapter_for_vk finds it by LUID).
#include <initguid.h>
#include <windows.h>
#include <d3d10.h>
#include <d3d11_4.h>
#include <d3dcompiler.h>
#include <dxgi1_2.h>
#define VK_USE_PLATFORM_WIN32_KHR 1
#include <vulkan/vulkan.h>
#include <stdlib.h>
#include <string.h>

#include "media/media_int.h"

using namespace cio::media;

namespace {

enum { kSlots = 8 };
struct Plane {
    ID3D11Texture2D *tex;
    ID3D11UnorderedAccessView *uav;
    VkImage img;
    VkDeviceMemory mem;
};
struct Slot {
    Plane p[2];            // luma, chroma
    ID3D11Fence *fence;
    VkSemaphore sem;
    uint64_t value;        // the fence's last value: the slot may be written once it is reached
    uint64_t wait;         // the frame's wait_value while handed out
    VkImageLayout layout;  // what the consumer left the images in
    UINT w, h;
    DXGI_FORMAT fmt;
    int busy, used, made;
};

struct Bridge {
    ID3D11Device *dev;
    ID3D11Device5 *dev5;
    ID3D11DeviceContext *ctx;
    ID3D11DeviceContext4 *ctx4;
    ID3D10Multithread *mt;
    ID3D11ComputeShader *cs;
    ID3D11Texture2D *stage;            // the decoder's slice, copied where the shader can read it
    ID3D11ShaderResourceView *srv[2];
    UINT w, h;                         // the decoder's texture size (coded)
    DXGI_FORMAT fmt;
    int deep;                          // 10-bit (P010)
    Slot slot[kSlots];
    int failed;
    VkDevice vkdev;
    PFN_vkCreateImage CreateImage;
    PFN_vkDestroyImage DestroyImage;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
    PFN_vkGetMemoryWin32HandlePropertiesKHR GetMemoryWin32HandleProperties;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindImageMemory BindImageMemory;
    PFN_vkCreateSemaphore CreateSemaphore;
    PFN_vkDestroySemaphore DestroySemaphore;
    PFN_vkImportSemaphoreWin32HandleKHR ImportSemaphoreWin32Handle;
};

void *const kNoBridge = (void *)1;   // Stream.bridge when this stream cannot have one
const uintptr_t kTag = 1;            // CioMediaFrame.priv_ of a bridged frame: (slot << 1) | 1
int slot_of(const CioMediaFrame *f) { return (int)((uintptr_t)f->priv_ >> 1); }

// The split: luma and chroma of the staged NV12 / P010 slice into the slot's two textures
const char kShader[] =
    "Texture2D<float> iy : register(t0);\n"
    "Texture2D<float2> iuv : register(t1);\n"
    "RWTexture2D<unorm float> oy : register(u0);\n"
    "RWTexture2D<unorm float2> ouv : register(u1);\n"
    "[numthreads(16, 8, 1)] void main(uint3 id : SV_DispatchThreadID) {\n"
    "    uint w, h; oy.GetDimensions(w, h);\n"
    "    if (id.x < w && id.y < h) oy[id.xy] = iy[id.xy];\n"
    "    ouv.GetDimensions(w, h);\n"
    "    if (id.x < w && id.y < h) ouv[id.xy] = iuv[id.xy];\n"
    "}\n";

bool has_ext(const CioMediaVulkan &v, const char *name) {
    for (uint32_t i = 0; i < v.n_device_extensions; i++)
        if (!strcmp(v.device_extensions[i], name)) return true;
    return false;
}

// Waits until the GPU is done with the slot's last frame: the consumer's work signals its + 1, D3D11 for an unused one.
// (vkDeviceWaitIdle would need every queue of the renderer locked.)
bool slot_idle(Bridge *b, Slot *s) {
    if (!s->fence) return true;
    uint64_t until = !__atomic_load_n(&s->busy, __ATOMIC_ACQUIRE) ? s->value : s->used ? s->wait + 1 : s->wait;
    if (s->fence->GetCompletedValue() >= until) return true;
    if (b->mt) b->mt->Enter();
    b->ctx->Flush();   // D3D11's own signal may still be in the context
    if (b->mt) b->mt->Leave();
    for (int ms = 0; ms < 2000; ms++) {
        if (s->fence->GetCompletedValue() >= until) return true;
        Sleep(1);
    }
    return false;
}

void free_slot(Bridge *b, Slot *s) {
    if (!slot_idle(b, s)) {   // (a hung GPU: its objects are left rather than freed under it)
        cio::log("media/d3d11-vk: a frame is still in use after 2 s: its images are not freed");
        memset(s, 0, sizeof *s);
        return;
    }
    for (Plane &p : s->p) {
        if (p.img) b->DestroyImage(b->vkdev, p.img, nullptr);
        if (p.mem) b->FreeMemory(b->vkdev, p.mem, nullptr);
        if (p.uav) p.uav->Release();
        if (p.tex) p.tex->Release();
    }
    if (s->sem) b->DestroySemaphore(b->vkdev, s->sem, nullptr);
    if (s->fence) s->fence->Release();
    memset(s, 0, sizeof *s);
}

// One plane: a shareable texture with an unordered-access view, imported into the device
bool make_plane(Bridge *b, Plane *p, UINT w, UINT h, DXGI_FORMAT fmt, VkFormat vkfmt) {
    D3D11_TEXTURE2D_DESC d = {};
    d.Width = w;
    d.Height = h;
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = fmt;
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    d.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    HRESULT hr = b->dev->CreateTexture2D(&d, nullptr, &p->tex);
    if (SUCCEEDED(hr)) hr = b->dev->CreateUnorderedAccessView(p->tex, nullptr, &p->uav);
    if (FAILED(hr)) { cio::log("media/d3d11-vk: shared texture %ux%u: %#lx", w, h, (unsigned long)hr); return false; }
    IDXGIResource1 *res = nullptr;
    HANDLE th = nullptr;
    hr = p->tex->QueryInterface(IID_IDXGIResource1, (void **)&res);
    if (SUCCEEDED(hr)) hr = res->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &th);
    if (res) res->Release();
    if (FAILED(hr)) { cio::log("media/d3d11-vk: no shared handle (%#lx)", (unsigned long)hr); return false; }
    const VkExternalMemoryHandleTypeFlagBits ht = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
    VkExternalMemoryImageCreateInfo ext = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr, (VkExternalMemoryHandleTypeFlags)ht};
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &ext, 0, VK_IMAGE_TYPE_2D, vkfmt, {w, h, 1}, 1, 1,
                             VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr,
                             VK_IMAGE_LAYOUT_UNDEFINED};
    VkResult r = b->CreateImage(b->vkdev, &ici, nullptr, &p->img);
    VkMemoryWin32HandlePropertiesKHR hp = {VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
    if (r == VK_SUCCESS) r = b->GetMemoryWin32HandleProperties(b->vkdev, ht, th, &hp);
    if (r == VK_SUCCESS) {
        VkMemoryRequirements mr;
        b->GetImageMemoryRequirements(b->vkdev, p->img, &mr);
        uint32_t bits = mr.memoryTypeBits & hp.memoryTypeBits, type = 0;
        while (bits && !(bits >> type & 1)) type++;
        VkMemoryDedicatedAllocateInfo ded = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, p->img, VK_NULL_HANDLE};
        VkImportMemoryWin32HandleInfoKHR imp = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &ded, ht, th, nullptr};
        VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &imp, mr.size, type};
        r = bits ? b->AllocateMemory(b->vkdev, &mai, nullptr, &p->mem) : VK_ERROR_FORMAT_NOT_SUPPORTED;
        if (r == VK_SUCCESS) r = b->BindImageMemory(b->vkdev, p->img, p->mem, 0);
    }
    CloseHandle(th);   // (importing a D3D handle does not take it over)
    if (r != VK_SUCCESS) { cio::log("media/d3d11-vk: importing a plane into the VkDevice failed (%d)", (int)r); return false; }
    return true;
}

bool make_slot(Bridge *b, Slot *s) {
    if (!make_plane(b, &s->p[0], b->w, b->h, b->deep ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R8_UNORM,
                    b->deep ? VK_FORMAT_R16_UNORM : VK_FORMAT_R8_UNORM) ||
        !make_plane(b, &s->p[1], b->w / 2, b->h / 2, b->deep ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R8G8_UNORM,
                    b->deep ? VK_FORMAT_R16G16_UNORM : VK_FORMAT_R8G8_UNORM))
        return false;
    HANDLE fh = nullptr;
    HRESULT hr = b->dev5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, IID_ID3D11Fence, (void **)&s->fence);
    if (SUCCEEDED(hr)) hr = s->fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &fh);
    if (FAILED(hr)) { cio::log("media/d3d11-vk: no shared fence (%#lx)", (unsigned long)hr); return false; }
    VkSemaphoreTypeCreateInfo tci = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &tci, 0};
    VkResult r = b->CreateSemaphore(b->vkdev, &sci, nullptr, &s->sem);
    if (r == VK_SUCCESS) {
        VkImportSemaphoreWin32HandleInfoKHR isi = {VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR, nullptr, s->sem, 0,
                                                   VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT, fh, nullptr};
        r = b->ImportSemaphoreWin32Handle(b->vkdev, &isi);
    }
    CloseHandle(fh);
    if (r != VK_SUCCESS) { cio::log("media/d3d11-vk: importing the fence failed (%d)", (int)r); return false; }
    s->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    s->w = b->w;
    s->h = b->h;
    s->fmt = b->fmt;
    s->made = 1;
    return true;
}

void free_stage(Bridge *b) {
    for (auto &v : b->srv) if (v) { v->Release(); v = nullptr; }
    if (b->stage) { b->stage->Release(); b->stage = nullptr; }
}

bool make_stage(Bridge *b) {
    D3D11_TEXTURE2D_DESC d = {};
    d.Width = b->w;
    d.Height = b->h;
    d.MipLevels = 1;
    d.ArraySize = 1;
    d.Format = b->fmt;
    d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_DEFAULT;
    d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(b->dev->CreateTexture2D(&d, nullptr, &b->stage))) return false;
    D3D11_SHADER_RESOURCE_VIEW_DESC v = {};
    v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    v.Texture2D.MipLevels = 1;
    v.Format = b->deep ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R8_UNORM;
    if (FAILED(b->dev->CreateShaderResourceView(b->stage, &v, &b->srv[0]))) return false;
    v.Format = b->deep ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R8G8_UNORM;
    return SUCCEEDED(b->dev->CreateShaderResourceView(b->stage, &v, &b->srv[1]));
}

void close_bridge(Bridge *b) {
    for (int i = 0; i < kSlots; i++) free_slot(b, &b->slot[i]);
    free_stage(b);
    if (b->cs) b->cs->Release();
    if (b->mt) b->mt->Release();
    if (b->ctx4) b->ctx4->Release();
    if (b->ctx) b->ctx->Release();
    if (b->dev5) b->dev5->Release();
    if (b->dev) b->dev->Release();
    free(b);
}

ID3D11ComputeShader *compile(ID3D11Device *dev) {
    // (the system's copy: a bare name would be looked for in the application's and the current directory first)
    HMODULE lib = LoadLibraryExA("d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    pD3DCompile fn = lib ? (pD3DCompile)(void (*)(void))GetProcAddress(lib, "D3DCompile") : nullptr;
    if (!fn) { cio::log("media/d3d11-vk: no d3dcompiler_47.dll"); return nullptr; }
    ID3DBlob *code = nullptr, *err = nullptr;
    HRESULT hr = fn(kShader, sizeof kShader - 1, "cio_media_split", nullptr, nullptr, "main", "cs_5_0",
                    D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
    if (err) {
        if (FAILED(hr)) cio::log("media/d3d11-vk: the split shader: %s", (const char *)err->GetBufferPointer());
        err->Release();
    }
    ID3D11ComputeShader *cs = nullptr;
    if (SUCCEEDED(hr)) dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &cs);
    if (code) code->Release();
    return cs;
}

Bridge *open_bridge(Stream *s, ID3D11Device *dev) {
    if (!has_ext(s->vk, "VK_KHR_external_memory_win32") || !has_ext(s->vk, "VK_KHR_external_semaphore_win32")) {
        cio::log("media/d3d11-vk: the VkDevice lacks VK_KHR_external_memory_win32 / _semaphore_win32: D3D11 frames stay D3D11");
        return nullptr;
    }
    Bridge *b = (Bridge *)calloc(1, sizeof(Bridge));
    if (!b) return nullptr;
    b->dev = dev;
    dev->AddRef();
    dev->GetImmediateContext(&b->ctx);
    if (FAILED(dev->QueryInterface(IID_ID3D11Device5, (void **)&b->dev5)) ||
        FAILED(b->ctx->QueryInterface(IID_ID3D11DeviceContext4, (void **)&b->ctx4))) {
        cio::log("media/d3d11-vk: no ID3D11Device5 / ID3D11DeviceContext4 (shared fences need Windows 10 1703)");
        close_bridge(b);
        return nullptr;
    }
    dev->QueryInterface(IID_ID3D10Multithread, (void **)&b->mt);
    if (!(b->cs = compile(dev))) { close_bridge(b); return nullptr; }
    PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)s->vk.get_instance_proc_addr(s->vk.instance, "vkGetDeviceProcAddr");
    b->vkdev = s->vk.device;
#define DFN(n, f) b->n = (PFN_##f)gdpa(b->vkdev, #f)
    DFN(CreateImage, vkCreateImage);
    DFN(DestroyImage, vkDestroyImage);
    DFN(GetImageMemoryRequirements, vkGetImageMemoryRequirements);
    DFN(GetMemoryWin32HandleProperties, vkGetMemoryWin32HandlePropertiesKHR);
    DFN(AllocateMemory, vkAllocateMemory);
    DFN(FreeMemory, vkFreeMemory);
    DFN(BindImageMemory, vkBindImageMemory);
    DFN(CreateSemaphore, vkCreateSemaphore);
    DFN(DestroySemaphore, vkDestroySemaphore);
    DFN(ImportSemaphoreWin32Handle, vkImportSemaphoreWin32HandleKHR);
#undef DFN
    if (!b->GetMemoryWin32HandleProperties || !b->ImportSemaphoreWin32Handle) { close_bridge(b); return nullptr; }
    return b;
}

}  // namespace

int cio::media::adapter_for_vk(const CioMediaVulkan *vk) {
    if (!vk || !vk->get_instance_proc_addr) return -1;
    PFN_vkGetPhysicalDeviceProperties2 props =
        (PFN_vkGetPhysicalDeviceProperties2)vk->get_instance_proc_addr(vk->instance, "vkGetPhysicalDeviceProperties2");
    if (!props) return -1;
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    props(vk->physical, &p2);
    if (!id.deviceLUIDValid) return -1;
    IDXGIFactory1 *f = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_IDXGIFactory1, (void **)&f))) return -1;
    int found = -1;
    IDXGIAdapter1 *a = nullptr;
    for (UINT i = 0; found < 0 && f->EnumAdapters1(i, &a) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 d;
        if (SUCCEEDED(a->GetDesc1(&d)) && !memcmp(&d.AdapterLuid, id.deviceLUID, sizeof d.AdapterLuid)) found = (int)i;
        a->Release();
    }
    f->Release();
    return found;
}

bool cio::media::bridge_owns(const CioMediaFrame *f) { return f && ((uintptr_t)f->priv_ & kTag) && f->gpu == CIO_GPU_VULKAN; }

int cio::media::bridge_take(Stream *s, CioMediaFrame *f) {
    ID3D11Texture2D *src = (ID3D11Texture2D *)f->g.d3d11.texture;
    if (!src || s->bridge == kNoBridge) return 0;
    Bridge *b = (Bridge *)s->bridge;
    if (!b) {
        ID3D11Device *dev = nullptr;
        src->GetDevice(&dev);
        b = open_bridge(s, dev);
        dev->Release();
        if (!b) { s->bridge = kNoBridge; return 0; }
        s->bridge = b;
    }
    if (b->failed) return 0;
    D3D11_TEXTURE2D_DESC sd;
    src->GetDesc(&sd);
    if (sd.Width != b->w || sd.Height != b->h || sd.Format != b->fmt) {   // a new size: a new ring (slots not handed out now)
        for (int i = 0; i < kSlots; i++)
            if (!__atomic_load_n(&b->slot[i].busy, __ATOMIC_ACQUIRE)) free_slot(b, &b->slot[i]);
        free_stage(b);
        b->w = sd.Width;
        b->h = sd.Height;
        b->fmt = sd.Format;
        b->deep = sd.Format == DXGI_FORMAT_P010;
        if (!make_stage(b)) { cio::log("media/d3d11-vk: no staging texture"); b->failed = 1; return 0; }
    }
    int k = -1;
    for (int i = 0; i < kSlots && k < 0; i++)
        if (!__atomic_load_n(&b->slot[i].busy, __ATOMIC_ACQUIRE)) k = i;
    if (k < 0) return 0;   // the caller holds every slot: the frame stays D3D11
    Slot *sl = &b->slot[k];
    if (sl->made && (sl->w != b->w || sl->h != b->h || sl->fmt != b->fmt)) free_slot(b, sl);
    if (!sl->made && !make_slot(b, sl)) {
        free_slot(b, sl);
        b->failed = 1;
        return 0;
    }
    if (b->mt) b->mt->Enter();
    if (sl->value) b->ctx4->Wait(sl->fence, sl->value);   // the consumer's use of the slot's last frame
    b->ctx->CopySubresourceRegion(b->stage, 0, 0, 0, 0, src, f->g.d3d11.index, nullptr);
    ID3D11UnorderedAccessView *uav[2] = {sl->p[0].uav, sl->p[1].uav};
    b->ctx->CSSetShader(b->cs, nullptr, 0);
    b->ctx->CSSetShaderResources(0, 2, b->srv);
    b->ctx->CSSetUnorderedAccessViews(0, 2, uav, nullptr);
    b->ctx->Dispatch((b->w + 15) / 16, (b->h + 7) / 8, 1);
    ID3D11ShaderResourceView *no_srv[2] = {};
    ID3D11UnorderedAccessView *no_uav[2] = {};
    b->ctx->CSSetShaderResources(0, 2, no_srv);
    b->ctx->CSSetUnorderedAccessViews(0, 2, no_uav, nullptr);
    sl->wait = sl->value + 1;
    b->ctx4->Signal(sl->fence, sl->wait);
    b->ctx->Flush();
    if (b->mt) b->mt->Leave();
    __atomic_store_n(&sl->busy, 1, __ATOMIC_RELEASE);
    sl->used = 0;
    CioMediaFrame orig = *f;
    s->be->release(s, &orig);   // the work is queued: the decoder may have its texture back
    f->gpu = CIO_GPU_VULKAN;
    f->g.vk.image = sl->p[0].img;
    f->g.vk.format = b->deep ? VK_FORMAT_R16_UNORM : VK_FORMAT_R8_UNORM;
    f->g.vk.image_uv = sl->p[1].img;
    f->g.vk.format_uv = b->deep ? VK_FORMAT_R16G16_UNORM : VK_FORMAT_R8G8_UNORM;
    f->g.vk.layout = sl->layout;
    f->g.vk.semaphore = sl->sem;
    f->g.vk.wait_value = sl->wait;
    f->g.vk.queue_family = VK_QUEUE_FAMILY_EXTERNAL;   // acquire them from the external owner
    f->priv_ = (void *)((uintptr_t)k << 1 | kTag);
    return 1;
}

void cio::media::bridge_begin(Stream *s, CioMediaFrame *f) {
    Slot *sl = &((Bridge *)s->bridge)->slot[slot_of(f)];
    f->g.vk.layout = sl->layout;
    f->g.vk.wait_value = sl->wait;
}

void cio::media::bridge_end(Stream *s, CioMediaFrame *f, int used) {
    Slot *sl = &((Bridge *)s->bridge)->slot[slot_of(f)];
    if (used) { sl->used = 1; sl->layout = f->g.vk.layout; }
}

void cio::media::bridge_release(Stream *s, CioMediaFrame *f) {
    Bridge *b = (Bridge *)s->bridge;
    Slot *sl = &b->slot[slot_of(f)];
    if (!sl->used) {   // nobody signals the + 1: D3D11 does
        if (b->mt) b->mt->Enter();
        b->ctx4->Signal(sl->fence, sl->wait + 1);
        if (b->mt) b->mt->Leave();
    }
    sl->value = sl->wait + 1;
    __atomic_store_n(&sl->busy, 0, __ATOMIC_RELEASE);
}

void cio::media::bridge_close(Stream *s) {
    if (s->bridge && s->bridge != kNoBridge) close_bridge((Bridge *)s->bridge);
    s->bridge = nullptr;
}
