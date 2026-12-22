// SPDX-License-Identifier: GPL-3.0-or-later
// The Vulkan back end of the core: its Backend (core_int.h), one call per batch. The files: vk_dev.cpp (loader,
// instance, device, swapchain, present), vk_mem.cpp (pool copies, staging ring, uploads), vk_img.cpp (images, views,
// samplers, readback), vk_prog.cpp (shader objects), vk_exec.cpp (the schedule into a command buffer),
// vk_format.cpp (formats).
#include "vk_int.h"
#include "../submit_trace.h"
#ifdef __PROSPERO__
#include "cradlegfx/diagnostics_ps5.h"
#endif

namespace cg {

static Vk *V(void *s) { return (Vk *)s; }

static bool be_execute(void *self, Batch &b) {
    Vk *v = V(self);
    const bool ok = vk_execute(v, b);
    if (v->diag_pools && ++v->diag_pool_batches % 120 == 0) vk_mem_pool_diag(v);
    return ok;
}
static void be_drain_encode(void *self) { vk_submit_drain(V(self)); }
static int be_fence_failed(void *self, uint64_t value) {
    return vk_submit_failed(V(self), value);
}
static void be_submit_trace(void *self, SubmitTrace *trace) { V(self)->submit_trace = trace; }
static uint64_t be_fence_done(void *self) {
    Vk *v = V(self);
    if (v->strict_import && vk_submit_terminal(v)) return v->completed.load(std::memory_order_acquire);
    uint64_t done = 0;
    VkResult r = vk_timeline_poll(v->dev, v->timeline, &done);
    if (vk_sync_failed(v, r, "poll batch completion")) return 0;
    if (v->strict_import && v->async_parts) done = std::min(done, v->issued_fence.load(std::memory_order_acquire));
    done = vk_submit_completed(v, done);
    if (v->submit_trace) v->submit_trace->gpu(done);
    vk_mem_readback_drain(v, done);
    return done;
}
int vk_fence_wait(Vk *v, uint64_t value, uint64_t timeout_ns) {
    if (v->strict_import && value && vk_submit_failed(v, value)) return 0;
    const uint64_t start = timeout_ns != UINT64_MAX ? plat_now_ns() : 0;
    if (v->strict_import && v->async_parts && value > v->completed.load(std::memory_order_acquire)) {
        const VkResult issued = vk_submit_wait_issue(v, value, true, timeout_ns);
        if (issued == VK_NOT_READY || vk_sync_failed(v, issued, "wait for batch issue")) return 0;
    }
    VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &v->timeline, &value};
    if (timeout_ns == UINT64_MAX) {
        if (vk_submit_failed(v, value)) return 0;
        VkResult r = vk_wait_retirement(v, wi);
        if (vk_sync_failed(v, r, "wait for batch fence") || vk_submit_failed(v, value)) return 0;
        vk_submit_completed(v, value);
        if (v->submit_trace) v->submit_trace->gpu(value);
        vk_mem_readback_drain(v, value);
        return 1;
    }
    for (;;) {
        if (value && vk_submit_failed(v, value)) return 0;
        const uint64_t elapsed = plat_now_ns() - start;
        const uint64_t remaining = elapsed < timeout_ns ? timeout_ns - elapsed : 0;
        const uint64_t slice = std::min(remaining, uint64_t{10000000});
        VkResult r = vkWaitSemaphores(v->dev, &wi, slice);
        if (r == VK_SUCCESS) {
            if (v->strict_import && value && vk_submit_failed(v, value)) return 0;
            vk_submit_completed(v, value);
            if (value && vk_submit_failed(v, value)) return 0;
            if (v->submit_trace) v->submit_trace->gpu(value);
            vk_mem_readback_drain(v, value);
            return 1;
        }
        if (r != VK_TIMEOUT) { vk_sync_failed(v, r, "wait for batch fence"); return 0; }
        if (slice == remaining) return 0;
    }
}
static void be_present(void *self, const CgImage *img, const int crop[4], const CgCorePresentRequest *request,
                       CgCorePresentTiming *timing) {
    Vk *v = V(self);
    auto it = v->imgs.find(cg_image_key(img));
    if (it == v->imgs.end()) return;   // never drawn: nothing to show
    v->last_present = *img, v->has_present = 1;
    vk_present(v, it->second, crop, request, timing);
}
static void be_present_acquire(void *self, CgCorePresentTiming *timing) { vk_present_acquire(V(self), timing); }
static int be_read_image(void *self, const CgImage *img, const CgView *view, const CgRegion *r, uint8_t *dst,
                         uint64_t row, uint64_t bytes) {
    return vk_img_read(V(self), img, view, r, dst, row, bytes, true);
}
static void be_pool_add(void *self, uint64_t addr, uint64_t size, uint32_t flags, void *prepared) {
    vk_mem_pool_add(V(self), addr, size, flags, (PoolBuf *)prepared);
}
static void *be_pool_prepare(void *self, uint64_t addr, uint64_t size, uint32_t flags) {
    return vk_mem_pool_prepare(V(self), addr, size, flags);
}
static uint64_t be_pool_remove_fence(void *self, uint64_t addr) {
    Vk *v = V(self);
    const PoolBuf *p = vk_mem_find(v, addr, 1);
    return p && p->addr == addr && (p->kind == POOL_PLACED || !v->defer_pool_retire) ? v->submitted : 0;
}
static void be_pool_remove(void *self, uint64_t addr, uint64_t fence) { vk_mem_pool_remove(V(self), addr, fence); }
static void be_pool_map(void *self, const VirtMap *m, uint64_t vaddr, uint64_t size) {
    Vk *v = V(self);
    if (!vk_mem_virt_map(v, m, vaddr, size) && v->strict_import) {
        vk_log(v, "core: virtual pool [%#llx,+%#llx) could not publish its mapping",
               (unsigned long long)vaddr, (unsigned long long)size);
        vk_sync_failed(v, VK_ERROR_OUT_OF_DEVICE_MEMORY, "virtual pool import publication");
    }
    if (v->strict_import && !vk_img_remap(v, vaddr, size))
        vk_sync_failed(v, VK_ERROR_INITIALIZATION_FAILED, "virtual image writeback before remap");
}
static void be_written(void *self, uint64_t addr, uint64_t size, bool texels) {
    auto *v = V(self);
    if (texels && v->host.written &&
        __atomic_load_n(&plat_mirror_write_bitmap, __ATOMIC_ACQUIRE)) {
        if (const PoolBuf *p = vk_mem_find(v, addr, size); p && p->kind == POOL_COPY && !p->no_cpu_write) {
            v->host_texels.push_back({addr, size});
            return;
        }
    }
    v->host_written.push_back({addr, size});
}
static void be_memory_changing(void *self, uint64_t addr, uint64_t size) {
    vk_mem_spares_drop(V(self), addr, size, "the guest's memory under it changes");
    vk_mem_retire_memory_changing(V(self), addr, size);
}
static int be_write_back(void *self, uint64_t addr, uint64_t size) {
    Vk *v = V(self);
    return !vk_submit_terminal(v) && vk_mem_readback_invalidate(v, addr, size) &&
           vk_img_write_back(v, addr, size);
}
static int be_write_back_import(void *self, uint64_t addr, uint64_t size) {
    return vk_mem_import_cpu_access(V(self), addr, size, false, IMPORT_WAIT_CPU_INVALIDATE) &&
           be_write_back(self, addr, size);
}
static void be_import_copy_write_back(void *self, uint64_t addr, uint64_t size, CgRange *owned) {
    Vk *v = V(self);
    if (vk_submit_terminal(v)) return;
    vk_mem_readback_invalidate(v, addr, size);
    if (!vk_submit_terminal(v)) {
        if (v->observe_images) vk_img_observe(v, 1u << IMG_OBS_CPU, addr, size);
        vk_img_write_back(v, addr, size, owned);
    }
}
static bool be_may_access_import(void *self, uint64_t addr, uint64_t size) {
    return vk_mem_may_access_import(V(self), addr, size);
}
static bool be_import_cpu_access(void *self, uint64_t addr, uint64_t size, bool write) {
    return vk_mem_import_cpu_access(V(self), addr, size, write);
}
static uint64_t be_gpu_images(void *self, CgCoreImageFn fn, void *u, uint64_t *skipped) {
    return vk_img_gpu_images(V(self), fn, u, skipped);
}
static int be_restore_image(void *self, const CgImage *img, uint32_t levels, const uint8_t *texels, uint64_t n) {
    return vk_img_restore(V(self), img, levels, texels, n);
}
static uint64_t be_gpu_pools(void *self, CgCorePoolFn fn, void *u) { return vk_mem_gpu_pools(V(self), fn, u); }
static int be_pool_restore(void *self, uint64_t pool, uint64_t offset, const uint8_t *bytes, uint64_t n) {
    return vk_mem_pool_restore(V(self), pool, offset, bytes, n);
}
static int be_may_write_back(void *self, uint64_t addr, uint64_t size) { return vk_may_write_back(V(self), addr, size); }
static int be_may_write_back_import(void *self, uint64_t addr, uint64_t size) {
    return be_may_access_import(self, addr, size) || be_may_write_back(self, addr, size);
}
static bool be_may_readback(void *self, uint64_t addr, uint64_t size) { return vk_mem_may_readback(V(self), addr, size); }
static int be_cpu_visible(void *self, uint64_t addr, uint64_t size) {
    Vk *v = V(self);
    SubmitSample *profile = submit_profiler();
    const PoolBuf *p = profile && profile->handle_search
        ? vk_mem_handle_pool(v, addr, size, profile) : vk_mem_find(v, addr, size);
    return p && p->cpu_visible && vk_mem_import_cpu(v, vk_mem_import_writer(v, addr, size, p), IMPORT_WAIT_VISIBILITY) && vk_mem_readback_cpu(v, addr, size);
}
static bool be_cpu_handle_range(void *self, uint64_t addr, uint64_t size, CgRange &range) {
    Vk *v = V(self);
    range = {};
    const PoolBuf *p = vk_mem_handle_pool(v, addr, size, submit_profiler(), &range);
    if (p && p->cpu_visible) {
        if (v->strict_import ? vk_mem_import_pending(v, p) : v->import_write_seq > v->import_cpu_done) {
            // A cached range must cover no outstanding writer beyond the word just fetched.
            if (range.size) range = {addr, size};
            if (!vk_mem_import_cpu(v, vk_mem_import_writer(v, addr, size, p), IMPORT_WAIT_HANDLE)) return false;
        }
        if (vk_mem_readback_cpu(v, addr, size, &range)) return true;
    }
    range = {};
    return false;
}
static bool be_quiesce(void *self) {
    Vk *v = V(self);
    if (!v->shutdown_idle && vk_idle(v, "quiesce") != VK_SUCCESS) return false;
    vk_watch_idle(v);
    return true;
}
static void report_residency_builds(Vk *v) {
    if (!v->residency_report) return;
    PipeStats real{}, standin{};
    vk_pipe_stats(v, &real, &standin);
    const uint64_t graphics = real.cached_builds + standin.cached_builds;
    const uint64_t shader_sets = v->sobin_load_sets.load(std::memory_order_relaxed);
    vk_log(v, "core: residency distinct_restores programs=%llu graphics=%llu; cache hits graphics=%llu avg=%.3f max=%.3f ms "
              "shader_sets=%llu avg=%.3f max=%.3f ms",
           (unsigned long long)programs_restored(v->progs_ref),
           (unsigned long long)(real.restored + standin.restored), (unsigned long long)graphics, graphics ? (real.cached_build_ns + standin.cached_build_ns) / 1e6 / graphics : 0.0,
           std::max(real.cached_build_max_ns, standin.cached_build_max_ns) / 1e6,
           (unsigned long long)shader_sets,
           shader_sets ? v->sobin_load_ns.load(std::memory_order_relaxed) / 1e6 / shader_sets : 0.0,
           v->sobin_load_max_ns.load(std::memory_order_relaxed) / 1e6);
}

static void be_destroy(void *self) {
    Vk *v = V(self);
    if (v->dev) {
        vk_submit_stop(v);
        if (v->strict_import && v->quarantine) return;
        vk_watch_stop(v);
        vk_mem_pool_diag(v);
        if (v->quarantine || (!v->shutdown_idle && vk_idle(v, "shutdown") != VK_SUCCESS)) {
            vk_log(v, "core: GPU retirement unproven; retaining Vulkan resources");
            return;
        }
        v->readbacks.clear();
        __atomic_store_n(&v->has_readbacks, 0, __ATOMIC_RELEASE);
        if (!v->sobin_dir.empty())
            vk_log(v, "core: shader objects: %llu stages made from the kept binaries (%s), %llu compiled (%llu sets kept, "
                   "%llu sets' binaries the driver refused)", (unsigned long long)v->sobin_hits, v->sobin_dir.c_str(),
                   (unsigned long long)v->sobin_compiled, (unsigned long long)v->sobin_written,
                   (unsigned long long)v->sobin_refused);
        if (submit_profile_enabled) {
            const auto &r = v->pool_retire_stats;
            vk_log(v, "core: submit profile pool retirement total: blocking waits %llu (%.3f ms), "
                      "deferred %llu, pending %zu, peak %zu",
                   (unsigned long long)r.waits, r.wait_ns / 1e6, (unsigned long long)r.deferred, r.pending, r.peak);
        }
        if (v->shader_access) {
            vkDestroyBuffer(v->dev, v->shader_access, nullptr);
            vk_free(v, &v->shader_access_alloc);
        }
        vk_pool_free(v);
        v->present_src = VK_NULL_HANDLE;   // vk_idle also completed presentation
        vk_mem_reclaim_pools(v, UINT64_MAX);
        vk_img_destroy_all(v);
        vk_img_transcoder_destroy(v);
        vk_pipe_free(v);   // (before the programs go: the pipelines hold their modules)
        vk_prog_free_layouts(v);
        vk_exec_free(v);
        vk_query_free(v);
        vk_mem_free(v);   // (placed maps undone: the guest pages outlive the core)
        for (Vk::GPagesSlab &s : v->gpages_slabs) vkDestroyBuffer(v->dev, s.buf, nullptr), vk_free(v, &s.a);
        v->gpages_slabs.clear();
        v->gpages_l2.clear();
        v->gpages_l2_shadow.clear();
        v->gpages_l1_shadow.clear();
        for (const auto &root : v->gpages_old_roots) {
            vkDestroyBuffer(v->dev, root.buf, nullptr);
            Alloc allocation = root.a;
            vk_free(v, &allocation);
        }
        if (v->gpages) vkDestroyBuffer(v->dev, v->gpages, nullptr), vk_free(v, &v->gpages_a);
        v->gpages = VK_NULL_HANDLE;
        vk_dev_destroy(v, true);
    }
    delete v->owner;
    delete v;
}
static void be_mem_info(void *self, CgCoreMemInfo *o) {
    Vk *v = V(self);
    if (v->async_encode) vk_submit_drain(v);
    o->mode = (CgMemMode)v->mem_mode;
    for (const PoolBuf &p : v->pools) {
        if (p.kind == POOL_PLACED) o->pools_placed++;
        else if (p.kind == POOL_IMPORTED) o->pools_imported++;
        else if (p.buf) o->pools_copied++;
        else o->pools_unbacked++;
    }
    o->spares = (uint64_t)__atomic_load_n(&v->spare_n, __ATOMIC_ACQUIRE);
    o->spare_hits = v->spare_hits, o->spare_dropped = v->spare_dropped;
}
static uint32_t be_counter_results(void *self, uint64_t fence, uint64_t *out, uint32_t max) {
    return vk_query_results(V(self), fence, out, max);
}
static const char *be_upscaler(void *self) { return vk_dlss_name(V(self)); }
static int be_upscale_sizes(void *self, int method, uint32_t w, uint32_t h, uint32_t out[6]) {
    return vk_dlss_sizes(V(self), method, w, h, out);
}
static const char *be_name(void *self) { return V(self)->name; }
static const char *be_device_id(void *self) { return V(self)->device_id; }
static void be_object_stats(void *self, uint64_t *cached, uint64_t *compiled) {
    *cached = __atomic_load_n(&V(self)->sobin_hits, __ATOMIC_RELAXED);
    *compiled = __atomic_load_n(&V(self)->sobin_compiled, __ATOMIC_RELAXED);
}
static void be_set_programs(void *self, Programs *ps) {
    Vk *v = V(self);
    v->progs_ref = ps;
    v->residency = residency_enabled(*v->cfg, CgMemMode(v->mem_mode));
    const char *report = getenv("CG_VK_RESIDENCY_REPORT");
    v->residency_report = report && !strcmp(report, "1");
    if (v->cfg->cache_dir && *v->cfg->cache_dir) {
        const std::string path = residency_usage_path(*v->cfg, v->device_id);
        plat_file_atomic_cleanup(path.c_str());
    }
    if (vk_pipeline_store_enabled(v)) vk_pipeline_store_init(v);
    if (v->residency) vk_pipeline_usage_load(v);
    if (v->pipe_mode) vk_pipe_init(v);   // (before a prebuild asks for pipelines ahead of the first batch)
}
static int be_vulkan(void *self, CgCoreVulkan *o) {
    Vk *v = V(self);
    o->instance = v->inst, o->physical_device = v->pd, o->device = v->dev;
#ifdef __PROSPERO__
    o->get_instance_proc_addr = (void *)vk_gipa();
#else
    o->get_instance_proc_addr = (void *)plat_lib_sym(v->lib, "vkGetInstanceProcAddr");
#endif
    o->graphics_queue = v->q, o->graphics_family = v->qfam;
    o->video_queue = v->vq, o->video_family = v->vfam;
    o->api_version = v->props.apiVersion;
    return 1;
}
static void be_queue_lock(void *self, int lock) {
    Vk *v = V(self);
    if (lock) {
        // Direct queue callers cannot report a lock failure.
        if (vk_submit_drain(v) != VK_SUCCESS) plat_exit(EXIT_FAILURE);
        plat_mutex_lock(&v->qlock);
    } else plat_mutex_unlock(&v->qlock);
}

Backend *vk_backend_new(const CgCoreConfig *cfg, const CgCoreHost *host, const char **why) {
    Vk *v = new Vk;
    v->cfg = cfg;
    if (host) v->host = *host;
    else memset(&v->host, 0, sizeof v->host);
    if (!vk_dev_init(v, why)) {
        vk_dev_destroy(v);
        delete v;
        return nullptr;
    }
    vk_watch_start(v);
    Backend *b = new Backend;
    memset(b, 0, sizeof *b);
    b->name = "vulkan", b->self = v;
    b->execute = be_execute, b->fence_done = be_fence_done, b->present = be_present;
    b->fence_wait = [](void *self, uint64_t value, uint64_t timeout_ns) {
        return vk_fence_wait(V(self), value, timeout_ns);
    };
    b->present_acquire = be_present_acquire;
    const char *causes = getenv("CG_VK_PASS_CAUSES");
    if (causes && !strcmp(causes, "1")) {
        const char *every = getenv("CG_VK_PASS_CAUSES_EVERY");
        char *end;
        const unsigned long n = every ? strtoul(every, &end, 10) : 0;
        v->pass_causes_every = n && !*end && n <= UINT32_MAX ? (uint32_t)n : 120;
        b->frame_stats = vk_exec_pass_frame;
    }
    if (v->diag_watch_ranges || v->import_stats) b->frame_stats = [](void *self, uint64_t present) {
        if (V(self)->pass_causes_every) vk_exec_pass_frame(self, present);
        if (V(self)->diag_watch_ranges) vk_watch_diag_present(V(self), present);
        if (V(self)->import_stats) vk_mem_import_stats_present(V(self), present);
    };
    if (v->wait_present || v->past_timing) b->present_feedback = [](void *self) { vk_present_feedback(V(self)); };
    b->drain_encode = be_drain_encode;
    b->fence_failed = be_fence_failed, b->set_submit_trace = be_submit_trace;
    b->read_image = be_read_image, b->pool_add = be_pool_add, b->pool_remove = be_pool_remove, b->written = be_written;
    b->mirror_stats = [](void *self, uint64_t *ranges, uint64_t *untracked) {
        *ranges = V(self)->mirror_upload_ranges;
        *untracked = V(self)->mirror_untracked;
        vk_mem_mirror_report(V(self));
    };
    b->pool_retire_stats = [](void *self) { return V(self)->pool_retire_stats; };
    b->memory_changing = be_memory_changing;
    b->scratch_prepare = [](void *self, uint64_t address, uint64_t size) {
        Vk *v = V(self);
        if (!vk_mem_find(v, address, size)) vk_mem_pool_add(v, address, size, 0);
        return vk_mem_buf(v, address, size) != nullptr;
    };
    b->pool_prepare = be_pool_prepare;
    if (v->mem_mode == CG_MEM_MIRROR && v->group_pool_upload)
        b->pool_add_group = [](void *self, const CgRange *ranges, size_t count, uint32_t flags) {
            return vk_mem_pool_add_group(V(self), ranges, count, flags);
        };
    b->write_back = be_write_back;
    b->gpu_images = be_gpu_images, b->restore_image = be_restore_image;
    b->gpu_pools = be_gpu_pools, b->pool_restore = be_pool_restore;
    b->may_write_back = be_may_write_back;
    b->may_readback = be_may_readback;
    b->cpu_visible = be_cpu_visible;
    b->cpu_handle_range = be_cpu_handle_range;
    b->quiesce = be_quiesce;
    b->destroy = be_destroy, b->device_name = be_name, b->program_build = vk_program_build;
    b->program_release = vk_program_release, b->vulkan = be_vulkan, b->queue_lock = be_queue_lock;
    b->emulate_geometry = v->emulate_gs;
    b->standins = v->standins;
    b->fs_guard_by_blend = v->nan_guard_blend;
    b->static_blend = !!(v->statics & PS_BLEND);
    if (v->pipe_mode) b->prebuild_builtins = [](void *self) {
        Vk *v = V(self);
        const bool indirect = vk_indirect_init(v);
        const bool detile = vk_import_detile_init(v, true);
        const bool retile = vk_import_retile_init(v, true);
        return indirect && detile && retile;
    };
    b->prebuild_draw = v->pipe_mode ? vk_prebuild_draw : nullptr;
    b->prebuild_shader_draw = v->pipe_mode ? nullptr : vk_prebuild_shader_draw;
    b->pipe_stats = vk_pipe_stats, b->device_id = be_device_id, b->set_programs = be_set_programs;
    b->object_stats = v->pipe_mode ? nullptr : be_object_stats;
    b->stop_programs = [](void *self) {
        Vk *v = V(self);
        pipelines_stop(v->standin_pipes);
        pipelines_stop(v->pipes);
        vk_submit_stop(v);
        if (v->strict_import && v->quarantine) return;
#ifdef __PROSPERO__
        if (v->swapchain) vk_sync_failed(v, cg_ps5_finish_display(0), "final VideoOut drain");
#endif
        v->shutdown_idle = vk_idle(v, "shutdown") == VK_SUCCESS;
        v->quarantine = !v->shutdown_idle;
        if (v->quarantine) return;
        vk_pipeline_usage_save(v);
        report_residency_builds(v);
        vk_pipe_free(v);
    };
    b->checkpoint_usage = [](void *self) {
        Vk *v = V(self);
        const uint64_t now = plat_now_ns();
        if (now >= v->pipeline_usage_saved_at + 10000000000ull) {
            v->pipeline_usage_saved_at = now;
            vk_pipeline_usage_save(v);
            report_residency_builds(v);
        }
    };
    b->mem_info = be_mem_info;
    b->pool_map = be_pool_map;
    b->pool_remove_fence = be_pool_remove_fence;
    b->counter_results = be_counter_results;
    b->upscaler = be_upscaler, b->upscale_sizes = be_upscale_sizes;
    v->owner = b;
    vk_submit_start(v);
    if (v->strict_import) {
        b->write_virtual_image = [](void *self, const CgImage *d, const CgView *view, const CgRegion *r,
                                    const uint8_t *src, uint64_t row, uint64_t slice) {
            return vk_img_virtual_texels(V(self), d, view, r, const_cast<uint8_t *>(src), row, slice, true);
        };
        b->may_access_import = be_may_access_import;
        b->import_cpu_access = be_import_cpu_access;
        b->import_begin = [](void *self) { return vk_mem_import_begin(V(self)); };
        b->import_end = [](void *self, uint64_t epoch) { vk_mem_import_end(V(self), epoch); };
        b->import_probe = [](void *self, uint64_t epoch, uint64_t addr, uint64_t size) {
            return vk_mem_import_probe(V(self), epoch, addr, size);
        };
        b->import_copy_hazard = [](void *self, uint64_t addr, uint64_t size) {
            if (const int reason = vk_img_native_copy_hazard(V(self), addr, size, false)) return reason;
            return vk_mem_may_readback(V(self), addr, size) ? 4 : 0;
        };
        b->import_copy_hazard_detail = [](void *self, uint64_t addr, uint64_t size) {
            return vk_img_native_copy_hazard(V(self), addr, size, true) | (vk_mem_may_readback(V(self), addr, size) ? 4 : 0);
        };
        b->write_back = be_write_back_import;
        b->import_copy_write_back = be_import_copy_write_back;
        b->may_write_back = be_may_write_back_import;
    }
    return b;
}

}   // namespace cg
