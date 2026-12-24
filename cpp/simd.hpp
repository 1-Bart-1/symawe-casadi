/// Memory and registers of the driver's inner loops.
#pragma once

#include <cstring>
#include <new>
#include <vector>

namespace symawe {

/// Four doubles the compiler keeps in one register.
typedef double quad __attribute__((vector_size(4 * sizeof(double))));

inline quad load(const double *from) {
    quad four;
    std::memcpy(&four, from, sizeof four);
    return four;
}
inline void store(double *to, quad four) { std::memcpy(to, &four, sizeof four); }

template <typename Value>
struct CacheLineAllocator {
    using value_type = Value;
    CacheLineAllocator() = default;
    template <typename Other>
    CacheLineAllocator(const CacheLineAllocator<Other> &) {}
    Value *allocate(std::size_t n) {
        return static_cast<Value *>(::operator new(n * sizeof(Value), std::align_val_t(64)));
    }
    void deallocate(Value *memory, std::size_t) {
        ::operator delete(memory, std::align_val_t(64));
    }
    bool operator==(const CacheLineAllocator &) const { return true; }
};

/// Numbers that start at a cache line.
using Numbers = std::vector<double, CacheLineAllocator<double>>;

} // namespace symawe
