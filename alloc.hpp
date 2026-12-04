#pragma once
// Buffer-reuse allocator for tensor storage.
// Big buffers (>= 16 KB) that are freed go into a small cache and are handed out again, so the
// OS does not have to hand us fresh pages (page faults + zeroing) on every operation.
// The cache is capped (default 16 MB) so memory stays bounded. Small buffers use plain malloc.
#include <cstdlib>
#include <cstddef>
#include <new>
#include <mutex>
#include <vector>

namespace mt {

class BufCache {
    struct Entry { void* p; size_t cap; };
    std::mutex m_;
    std::vector<Entry> free_;
    size_t cached_ = 0, limit_ = (size_t)16 << 20;
    static constexpr size_t kMin = 16 * 1024;

    // round up to 1/8-octave steps: at most 12.5% slack (untouched tail), and equal sizes always match
    static size_t cls(size_t b) {
        size_t hi = 1;
        while ((hi << 1) <= b) hi <<= 1;
        size_t step = hi >> 3;
        return (b + step - 1) / step * step;
    }

   public:
    static BufCache& get() { static BufCache* c = new BufCache(); return *c; }  // never destroyed: safe at exit

    void* alloc(size_t bytes) {
        if (bytes < kMin) {
            void* p = std::malloc(bytes ? bytes : 1);
            if (!p) throw std::bad_alloc();
            return p;
        }
        size_t c = cls(bytes);
        {
            std::lock_guard<std::mutex> lk(m_);
            for (size_t i = free_.size(); i-- > 0;)
                if (free_[i].cap == c) {
                    void* p = free_[i].p;
                    free_[i] = free_.back();
                    free_.pop_back();
                    cached_ -= c;
                    return p;
                }
        }
        void* p = std::malloc(c);
        if (!p) throw std::bad_alloc();
        return p;
    }
    void release(void* p, size_t bytes) {
        if (!p) return;
        if (bytes < kMin) { std::free(p); return; }
        size_t c = cls(bytes);
        {
            std::lock_guard<std::mutex> lk(m_);
            if (cached_ + c <= limit_) {
                free_.push_back({p, c});
                cached_ += c;
                return;
            }
        }
        std::free(p);
    }
    void set_limit(size_t bytes) {
        std::lock_guard<std::mutex> lk(m_);
        limit_ = bytes;
        while (cached_ > limit_ && !free_.empty()) {
            cached_ -= free_.back().cap;
            std::free(free_.back().p);
            free_.pop_back();
        }
    }
    void clear() { set_limit(0); }
    size_t cached_bytes() { std::lock_guard<std::mutex> lk(m_); return cached_; }
    size_t limit() { std::lock_guard<std::mutex> lk(m_); return limit_; }
};

// std::allocator replacement. construct() with no arguments leaves floats uninitialized, so
// vector(n) / resize(n) skip the zero fill; assign(n, 0.f) still zero-fills as usual.
template <class T>
struct CacheAlloc {
    using value_type = T;
    CacheAlloc() = default;
    template <class U> CacheAlloc(const CacheAlloc<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(BufCache::get().alloc(n * sizeof(T))); }
    void deallocate(T* p, size_t n) { BufCache::get().release(p, n * sizeof(T)); }
    template <class U> void construct(U* p) { ::new ((void*)p) U; }
    template <class U, class... A> void construct(U* p, A&&... a) { ::new ((void*)p) U(static_cast<A&&>(a)...); }
    template <class U> bool operator==(const CacheAlloc<U>&) const { return true; }
    template <class U> bool operator!=(const CacheAlloc<U>&) const { return false; }
};

using FVec = std::vector<float, CacheAlloc<float>>;

inline void set_cache_limit_mb(int mb) { BufCache::get().set_limit((size_t)(mb < 0 ? 0 : mb) << 20); }
inline void release_cache() { BufCache::get().clear(); }

}  // namespace mt
