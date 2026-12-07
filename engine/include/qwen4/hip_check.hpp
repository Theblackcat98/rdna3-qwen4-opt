#pragma once

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +    \
                                     std::to_string(__LINE__) + " (" #expr "): " +      \
                                     hipGetErrorString(_err));                          \
        }                                                                               \
    } while (0)

namespace qwen4 {

struct DeviceBuffer {
    void * ptr   = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n) { alloc(n); }
    ~DeviceBuffer() { free(); }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer & operator=(const DeviceBuffer &) = delete;
    DeviceBuffer(DeviceBuffer && o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    DeviceBuffer & operator=(DeviceBuffer && o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            HIP_CHECK(hipMalloc(&ptr, n));
            bytes = n;
        }
    }
    void zero(hipStream_t s = nullptr) {
        if (ptr && bytes) HIP_CHECK(hipMemsetAsync(ptr, 0, bytes, s));
    }
    void free() {
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T * as() const { return reinterpret_cast<T *>(ptr); }
};

struct PinnedBuffer {
    void * ptr   = nullptr;
    size_t bytes = 0;

    PinnedBuffer() = default;
    explicit PinnedBuffer(size_t n) { alloc(n); }
    ~PinnedBuffer() { free(); }

    PinnedBuffer(const PinnedBuffer &) = delete;
    PinnedBuffer & operator=(const PinnedBuffer &) = delete;
    PinnedBuffer(PinnedBuffer && o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    PinnedBuffer & operator=(PinnedBuffer && o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            HIP_CHECK(hipHostMalloc(&ptr, n, hipHostMallocDefault));
            bytes = n;
        }
    }
    void free() {
        if (ptr) { (void)hipHostFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T * as() const { return reinterpret_cast<T *>(ptr); }
};

struct CoherentPinnedBuffer {
    void * ptr     = nullptr;
    void * dev_ptr = nullptr;
    size_t bytes   = 0;

    CoherentPinnedBuffer() = default;
    explicit CoherentPinnedBuffer(size_t n) { alloc(n); }
    ~CoherentPinnedBuffer() { free(); }

    CoherentPinnedBuffer(const CoherentPinnedBuffer &) = delete;
    CoherentPinnedBuffer & operator=(const CoherentPinnedBuffer &) = delete;
    CoherentPinnedBuffer(CoherentPinnedBuffer && o) noexcept
        : ptr(o.ptr), dev_ptr(o.dev_ptr), bytes(o.bytes) {
        o.ptr = nullptr; o.dev_ptr = nullptr; o.bytes = 0;
    }
    CoherentPinnedBuffer & operator=(CoherentPinnedBuffer && o) noexcept {
        if (this != &o) {
            free();
            ptr = o.ptr; dev_ptr = o.dev_ptr; bytes = o.bytes;
            o.ptr = nullptr; o.dev_ptr = nullptr; o.bytes = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            HIP_CHECK(hipHostMalloc(&ptr, n, hipHostMallocMapped | hipHostMallocCoherent));
            HIP_CHECK(hipHostGetDevicePointer(&dev_ptr, ptr, 0));
            bytes = n;
        }
    }
    void free() {
        if (ptr) { (void)hipHostFree(ptr); ptr = nullptr; dev_ptr = nullptr; bytes = 0; }
    }
    template <typename T> T * as() const { return reinterpret_cast<T *>(ptr); }
    template <typename T> T * dev_as() const { return reinterpret_cast<T *>(dev_ptr); }
};

// GPU-cacheable Zero-Copy pinned host buffer (L2 + 80 MiB Infinity Cache enabled on RDNA3!)
// Ideal for immutable host-resident weights: 229 GB/s IC hit, 28.5 GB/s cold PCIe stream!
struct NonCoherentPinnedBuffer {
    void * ptr     = nullptr;
    void * dev_ptr = nullptr;
    size_t bytes   = 0;

    NonCoherentPinnedBuffer() = default;
    explicit NonCoherentPinnedBuffer(size_t n) { alloc(n); }
    ~NonCoherentPinnedBuffer() { free(); }

    NonCoherentPinnedBuffer(const NonCoherentPinnedBuffer &) = delete;
    NonCoherentPinnedBuffer & operator=(const NonCoherentPinnedBuffer &) = delete;
    NonCoherentPinnedBuffer(NonCoherentPinnedBuffer && o) noexcept
        : ptr(o.ptr), dev_ptr(o.dev_ptr), bytes(o.bytes) {
        o.ptr = nullptr; o.dev_ptr = nullptr; o.bytes = 0;
    }
    NonCoherentPinnedBuffer & operator=(NonCoherentPinnedBuffer && o) noexcept {
        if (this != &o) {
            free();
            ptr = o.ptr; dev_ptr = o.dev_ptr; bytes = o.bytes;
            o.ptr = nullptr; o.dev_ptr = nullptr; o.bytes = 0;
        }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n > 0) {
            HIP_CHECK(hipHostMalloc(&ptr, n, hipHostMallocMapped | hipHostMallocNonCoherent));
            HIP_CHECK(hipHostGetDevicePointer(&dev_ptr, ptr, 0));
            bytes = n;
        }
    }
    void free() {
        if (ptr) { (void)hipHostFree(ptr); ptr = nullptr; dev_ptr = nullptr; bytes = 0; }
    }
    template <typename T> T * as() const { return reinterpret_cast<T *>(ptr); }
    template <typename T> T * dev_as() const { return reinterpret_cast<T *>(dev_ptr); }
};

} // namespace qwen4
