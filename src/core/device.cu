// src/core/device.cu - the CUDA side of the runtime core.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/tensor_cores.hpp"
#include "basalt/core/cuda_cc.hpp"
// TEGEL-BEGIN: old-GPU backend capability probe (T2)
#if defined(BASALT_TEGEL_OLDGPU)
#include "basalt/backend/cuda/probe.hpp"
#endif
// TEGEL-END
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>

namespace basalt::core {

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        // the driver charges GPU memory to the commit charge, so a card with room can refuse for want of that
        throw CudaError(std::string(what) + ": " + cudaGetErrorString(e) +
                            (e == cudaErrorMemoryAllocation ? platform::commit_headroom_note() : ""), (int) e);
    }
}

// A NaN pattern, not zero.  Zeros read from uninitialised memory are indistinguishable from real zeros in a
// dequantized weight or a masked attention score, which is exactly the kind of wrong-but-plausible value the
// Phase 1 harnesses kept catching.
__global__ void poison_kernel(float* p, uint64_t n_floats) {
    const uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_floats) p[i] = __int_as_float(0x7fc00000);
}


}  // namespace

namespace {
std::atomic<int> g_plan_device{-1};   // plan_sms_device
std::atomic<int> g_plan_sms[64];      // per ordinal, 0 until read
}  // namespace

void plan_sms_device(int ordinal) { g_plan_device.store(ordinal, std::memory_order_relaxed); }

int plan_sms(int ordinal) {
    int dev = g_plan_device.load(std::memory_order_relaxed);
    if (dev < 0) dev = ordinal;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 64) dev = 0;
    int v = g_plan_sms[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            cudaGetLastError();
            v = 1;
        }
        g_plan_sms[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

namespace {
/// What the rule of tensor_cores.hpp needs of a card, read once; zeros, which has none, when the runtime cannot say.
CardChip chip_of(int ordinal) {
    struct Card {
        std::once_flag once;
        cudaDeviceProp prop{};
    };
    static Card cards[64];
    if ((ordinal < 0 && cudaGetDevice(&ordinal) != cudaSuccess) || ordinal < 0 || ordinal >= 64) {
        cudaGetLastError();
        return {};
    }
    cudaDeviceProp& p = cards[ordinal].prop;
    const auto chip = [&p] { return CardChip{10 * p.major + p.minor, p.multiProcessorCount, p.name}; };
    std::call_once(cards[ordinal].once, [&] {
        if (cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
            cudaGetLastError();
            p = {};
        }
        if (chip().cc == 75 && !has_tensor_cores(chip()))
            log::info("basalt", "CUDA%d has no tensor cores: it reads prompts as a GTX 10 card does, with byte dot products and FP32 attention", ordinal);
    });
    return chip();
}
}  // namespace

bool device_tensor_cores(int ordinal) { return has_tensor_cores(chip_of(ordinal)); }

bool devices_tensor_cores(const std::vector<int>& ordinals) {
    std::vector<CardChip> chips;
    for (const int o : ordinals) chips.push_back(chip_of(o));
    return all_have_tensor_cores(chips);
}

int devices_least_cc(const std::vector<int>& ordinals) {
    int least = 0;
    for (size_t i = 0; i < ordinals.size(); ++i) {
        const int cc = chip_of(ordinals[i]).cc;
        least = i == 0 ? cc : std::min(least, cc);
    }
    return least;
}

int device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return count < 0 ? 0 : count;
}

bool device_summary(int ordinal, std::string& name, std::string& detail) {
    cudaDeviceProp p{};
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "compute capability %d.%d, %.1f GiB", p.major, p.minor,
                  (double) p.totalGlobalMem / (1024.0 * 1024 * 1024));
    name = p.name;
    detail = buf;
    return true;
}

bool device_pci_bus_id(int ordinal, std::string& id) {
    char buf[64] = {};
    if (ordinal < 0 || cudaDeviceGetPCIBusId(buf, sizeof buf, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    id = buf;
    return true;
}

bool device_is_integrated(int ordinal) {
    if (ordinal < 0) return false;
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

double device_mem_bytes(int ordinal) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, ordinal) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, ordinal) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0.0;
    }
    return (khz > 0 && bits > 0) ? 2.0 * (double) khz * 1e3 * (double) bits / 8.0 : 0.0;
}

DeviceRates device_rates(int ordinal) {
    DeviceRates r;
    r.mem_bytes = device_mem_bytes(ordinal);
    std::string bus;
    int sms = 0;
    if (!device_pci_bus_id(ordinal, bus) || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal) != cudaSuccess) {
        cudaGetLastError();
        return r;
    }
    const platform::DynLib lib = platform::DynLib::open_nvml();
    if (!lib) return r;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto gen = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetMaxPcieLinkGeneration");
    const auto width = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
    const auto clk = lib.sym<int (*)(void*, int, unsigned*)>("nvmlDeviceGetMaxClockInfo");
    if (!init || !by_bus || init() != 0) return r;
    void* h = nullptr;
    unsigned g = 0, w = 0, mhz = 0;
    if (by_bus(bus.c_str(), &h) == 0) {
        // per lane and direction, after line encoding: 8b/10b to generation 2, 128b/130b from generation 3 on
        static constexpr double kLaneBytes[] = {0, 0.25e9, 0.5e9, 0.985e9, 1.969e9, 3.938e9, 7.877e9};
        // an integrated GPU hangs off no PCIe link, yet its driver answers generation 1 at width x1, both with
        // NVML_SUCCESS: a plan built on that 0.25 GB/s "link" is worse off than on nothing, which is what a card
        // NVML cannot open leaves as unknown.
        const bool on_link = !device_is_integrated(ordinal);
        if (on_link && gen && width && gen(h, &g) == 0 && width(h, &w) == 0 && g >= 1 && g <= 6)
            r.link_bytes = kLaneBytes[g] * w;
        if (clk && clk(h, 1 /* NVML_CLOCK_SM */, &mhz) == 0) r.sm_hz = (double) sms * mhz * 1e6;
    }
    if (shut) shut();
    return r;
}

std::string device_state_words(int ordinal) {
    std::string name, detail, bus;
    device_summary(ordinal, name, detail);
    if (!device_pci_bus_id(ordinal, bus)) return name;
    std::string words = name + " at " + bus;
    const platform::DynLib lib = platform::DynLib::open_nvml();
    if (!lib) return words;
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto driver = lib.sym<int (*)(char*, unsigned)>("nvmlSystemGetDriverVersion");
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto limit = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetEnforcedPowerLimit");
    const auto width = lib.sym<int (*)(void*, unsigned*)>("nvmlDeviceGetCurrPcieLinkWidth");
    if (!init || init() != 0) return words;
    char version[96] = {0};
    void* h = nullptr;
    unsigned v = 0;
    if (driver && driver(version, sizeof version) == 0) words += std::string(", driver ") + version;
    if (by_bus && by_bus(bus.c_str(), &h) == 0) {
        if (limit && limit(h, &v) == 0) words += ", limit " + std::to_string(v) + " mW";
        if (width && width(h, &v) == 0) words += ", link x" + std::to_string(v);
    }
    if (shut) shut();
    return words;
}

namespace {

std::string device_fault(const char* call, cudaError_t e, int ordinal) {
    return std::string(call) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + "), device " +
           std::to_string(ordinal) + " of " + std::to_string(device_count());
}

}  // namespace

bool device_memory(int ordinal, uint64_t& free_bytes, uint64_t& total_bytes, std::string& why) {
    int prev = 0;
    cudaError_t e = cudaGetDevice(&prev);
    const int at = ordinal < 0 ? prev : ordinal;
    const char* call = "cudaGetDevice";
    if (e == cudaSuccess && ordinal >= 0 && ordinal != prev) {
        call = "cudaSetDevice";
        e = cudaSetDevice(ordinal);
    }
    size_t f = 0, t = 0;
    if (e == cudaSuccess) {
        call = "cudaMemGetInfo";
        e = basalt::core::gpu_mem_info(&f, &t);
        if (ordinal >= 0 && ordinal != prev) cudaSetDevice(prev);
    }
    if (e != cudaSuccess) {
        why = device_fault(call, e, at);
        cudaGetLastError();
        return false;
    }
    free_bytes = f;
    total_bytes = t;
    return true;
}

bool devices_allocate(const std::vector<int>& ordinals, std::string& why) {
    for (int ordinal : ordinals) {
        uint64_t f = 0, t = 0;
        if (!device_memory(ordinal, f, t, why)) return false;
        int prev = 0;
        cudaGetDevice(&prev);
        const int d = ordinal < 0 ? prev : ordinal;
        void* p = nullptr;
        cudaError_t e = d == prev ? cudaSuccess : cudaSetDevice(d);
        if (e == cudaSuccess) {
            e = cudaMalloc(&p, 1ull << 20);
            if (e == cudaSuccess) cudaFree(p);
            if (d != prev) cudaSetDevice(prev);
        }
        if (e != cudaSuccess) {
            why = device_fault("cudaMalloc of 1 MiB", e, d);
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

double device_h2d_gbps(int ordinal) {
    // The timed rate does not change in a run: probe once per card.
    static std::atomic<double> cached[64];
    if (ordinal >= 0 && ordinal < 64) {
        const double rate = cached[ordinal].load(std::memory_order_relaxed);
        if (rate > 0.0) return rate;
    }
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kCopies = 6;
    int prev = 0;
    if (ordinal < 0 || ordinal >= device_count() || cudaGetDevice(&prev) != cudaSuccess || cudaSetDevice(ordinal) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    void* host = nullptr;
    void* dev = nullptr;
    cudaStream_t st = nullptr;
    cudaEvent_t ev[kCopies + 1] = {};
    bool ok = cudaHostAlloc(&host, kBytes, cudaHostAllocPortable) == cudaSuccess;
    ok = ok && cudaMalloc(&dev, kBytes) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess;
    for (cudaEvent_t& e : ev) ok = ok && cudaEventCreate(&e) == cudaSuccess;
    double best = 0;
    if (ok) {
        cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, st);   // the copy engine and the link up
        cudaStreamSynchronize(st);
        cudaEventRecord(ev[0], st);
        for (int i = 0; i < kCopies; ++i) {
            cudaMemcpyAsync(dev, host, kBytes, cudaMemcpyHostToDevice, st);
            cudaEventRecord(ev[i + 1], st);
        }
        if (cudaEventSynchronize(ev[kCopies]) == cudaSuccess)
            for (int i = 0; i < kCopies; ++i) {
                float ms = 0.f;
                if (cudaEventElapsedTime(&ms, ev[i], ev[i + 1]) == cudaSuccess && ms > 0.01f)
                    best = std::max(best, (double) kBytes / ((double) ms * 1e-3) / 1e9);
            }
    }
    for (cudaEvent_t e : ev)
        if (e) cudaEventDestroy(e);
    if (st) cudaStreamDestroy(st);
    if (dev) cudaFree(dev);
    if (host) cudaFreeHost(host);
    cudaGetLastError();
    cudaSetDevice(prev);
    if (best > 0.0 && ordinal >= 0 && ordinal < 64) cached[ordinal].store(best, std::memory_order_relaxed);
    return best;
}

}  // namespace basalt::core


namespace basalt::core {

std::string device_code_error() {
    // every .cu of the engine is compiled for the same CMAKE_CUDA_ARCHITECTURES, so this kernel stands for all
    cudaFuncAttributes a{};
    const cudaError_t e = cudaFuncGetAttributes(&a, poison_kernel);
    if (e == cudaSuccess) return {};
    cudaGetLastError();
    return cudaGetErrorString(e);
}

DeviceInfo device_info(int ordinal) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        // TEGEL-BEGIN: profile-aware diagnostics (old-GPU profiles have no single compute capability)
#if defined(BASALT_TEGEL_OLDGPU)
        throw CudaError("no CUDA device is present; this " + cuda_cc_profile_name() +
                            " Tegel build supports NVIDIA compute capability " + cuda_cc_dotted(),
                        -1);
#else
        throw CudaError("no CUDA device is present; this build needs an NVIDIA GPU of compute capability " + cuda_cc_dotted(), -1);
#endif
        // TEGEL-END
    }
    if (ordinal < 0 || ordinal >= count) {
        throw CudaError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                            std::to_string(count) + ")",
                        -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(cudaSetDevice(ordinal), "cudaSetDevice");

    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, ordinal), "cudaGetDeviceProperties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multiProcessorCount;

    size_t free_b = 0, total_b = 0;
    check(basalt::core::gpu_mem_info(&free_b, &total_b), "cudaMemGetInfo");
    d.free_bytes = free_b;
    d.total_bytes = total_b;

    check(cudaDriverGetVersion(&d.driver_version), "cudaDriverGetVersion");
    check(cudaRuntimeGetVersion(&d.runtime_version), "cudaRuntimeGetVersion");

    // The binary holds code for one compute capability only; a card of another compute capability is refused here rather than failing
    // at its first kernel launch.
    // TEGEL-BEGIN: old-GPU profiles check the device against the backend capability mapping/profile target set
#if defined(BASALT_TEGEL_OLDGPU)
    {
        basalt::backend::cuda::CudaDeviceProps props;
        props.ordinal = ordinal;
        props.name = d.name;
        props.cc_major = d.cc_major;
        props.cc_minor = d.cc_minor;
        props.sms = p.multiProcessorCount;
        props.max_threads_per_block = p.maxThreadsPerBlock;
        props.max_smem_per_block = (int) p.sharedMemPerBlock;
        props.max_smem_optin = (int) p.sharedMemPerBlockOptin;
        props.l2_bytes = (int) p.l2CacheSize;
        props.mem_bytes = total_b;
        props.integrated = p.integrated != 0;
        basalt::backend::DeviceCaps caps;
        std::string why;
        if (const basalt::backend::Result caps_result = basalt::backend::cuda::cuda_caps_from_props(props, caps, &why);
            !caps_result.ok())
            throw CudaError(why, -1);
    }
#else
    if (!cuda_cc_is_ours(d.cc_major, d.cc_minor)) {
        const std::string hint = cuda_cc_package_hint(d.cc_major, d.cc_minor, kCudaCC);
        if (!hint.empty()) throw CudaError("device " + d.name + " is " + hint, -1);
        throw CudaError("device " + d.name + " reports compute capability " + std::to_string(d.cc_major) + "." +
                            std::to_string(d.cc_minor) + "; this build needs an NVIDIA GPU of compute capability " +
                            cuda_cc_dotted(),
                        -1);
    }
#endif
    // TEGEL-END
    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw CudaError("DeviceArena of 0 bytes", -1);
    check(cudaSetDevice(ordinal), "cudaSetDevice");
    // One allocation for the whole region.  cudaMalloc of a large block is the thing that can fail late, so it
    // happens once, here, before anything depends on it.
    check(cudaMalloc(&base_, (size_t) bytes), "cudaMalloc");
    if (poison_) {
        try {
            const int threads = 256;
            const uint64_t n = bytes / sizeof(float);
            const uint64_t blocks = (n + threads - 1) / threads;
            // gridDim.x is 32-bit, so a large region needs a loop.  12 GB of floats is 3e9 elements = 1.2e7
            // blocks, which fits, but the loop keeps it correct for any size rather than for today's sizes.
            const uint64_t max_blocks = 0x7FFFFFFFull;
            for (uint64_t b = 0; b < blocks; b += max_blocks) {
                const uint64_t chunk = (blocks - b < max_blocks) ? (blocks - b) : max_blocks;
                poison_kernel<<<(unsigned) chunk, threads>>>((float*) base_ + b * threads, n - b * threads);
                check(cudaGetLastError(), "poison_kernel");
            }
            check(cudaDeviceSynchronize(), "poison sync");
        } catch (...) {
            (void) cudaDeviceSynchronize();
            cudaFree(base_);
            base_ = nullptr;
            throw;
        }
    }
}

DeviceArena::~DeviceArena() {
    if (!base_) return;
    const OnDevice on(ordinal_);
    cudaFree(base_);          // best effort: a destructor must not throw
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw CudaError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const bool align_overflow = used_ > std::numeric_limits<uint64_t>::max() - (align - 1);
    const uint64_t start = align_overflow ? 0 : (used_ + align - 1) & ~(align - 1);
    if (align_overflow || start > capacity_ || bytes > capacity_ - start) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region - the memory plan did not close",
                      (unsigned long long) bytes, (unsigned long long) (align_overflow ? used_ : start),
                      (unsigned long long) align, (unsigned long long) capacity_);
        throw CudaError(msg, -1);
    }
    used_ = start + bytes;
    return (char*) base_ + start;
}

}  // namespace basalt::core
