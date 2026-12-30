#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

template<class T> class WriteOnlyPeerPtr {
    static_assert(std::is_same_v<std::remove_volatile_t<T>, uint32_t>);
    T* ptr_ = nullptr;
public:
    __host__ __device__ constexpr WriteOnlyPeerPtr() = default;
    __host__ __device__ explicit constexpr WriteOnlyPeerPtr(T* ptr) : ptr_(ptr) {}
    __host__ __device__ explicit constexpr operator bool() const { return ptr_ != nullptr; }
    __host__ __device__ constexpr WriteOnlyPeerPtr operator+(std::ptrdiff_t i) const { return WriteOnlyPeerPtr(ptr_ + i); }
    __host__ __device__ T& operator*() const = delete;
    __host__ __device__ T& operator[](std::size_t) const = delete;
#if defined(__HIPCC__)
    __device__ __forceinline__ void store(uint32_t word) const {
        asm volatile("global_store_dword %0, %1, off glc slc dlc" :: "v"(ptr_), "v"(word) : "memory");
    }
    template<class V> __device__ __forceinline__ void store4(V value) const {
        using Words = uint32_t __attribute__((ext_vector_type(4)));
        const Words words = __builtin_bit_cast(Words, value);
        asm volatile("global_store_dwordx4 %0, %1, off glc slc dlc" :: "v"(ptr_), "v"(words) : "memory");
    }
#endif
};
