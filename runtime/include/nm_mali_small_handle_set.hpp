// SPDX-License-Identifier: MIT
// Stage-10 Wave 2.3 SnapOpt: 32-Slot Stack-Inline SmallHandleSet & Bindless DirtyRange
// Eliminates per-CommandBuffer heap jitter on 120 Hz backboardd/SpringBoard hot paths.
#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace nm::mali::rt {

/* Fixed-capacity stack-inline unique handle set with lazy heap overflow (> kInlineCap).
 * Keeps contiguous storage in both inline and overflow modes so data()/size() work with
 * zero extra copies when forwarding arrays to backend/IOKit calls. */
template <typename T, uint32_t kInlineCap = 32u>
class NmSmallHandleSet {
public:
    static constexpr uint32_t inline_capacity() noexcept { return kInlineCap; }

    NmSmallHandleSet() noexcept = default;

    NmSmallHandleSet(const NmSmallHandleSet &other) : count_(other.count_) {
        if (other.overflow_) {
            overflow_ = std::make_unique<std::vector<T>>(*other.overflow_);
        } else if (count_ > 0u) {
            std::memcpy(inline_buf_, other.inline_buf_, sizeof(T) * count_);
        }
    }

    NmSmallHandleSet &operator=(const NmSmallHandleSet &other) {
        if (this == &other) return *this;
        count_ = other.count_;
        if (other.overflow_) {
            overflow_ = std::make_unique<std::vector<T>>(*other.overflow_);
        } else {
            overflow_.reset();
            if (count_ > 0u) {
                std::memcpy(inline_buf_, other.inline_buf_, sizeof(T) * count_);
            }
        }
        return *this;
    }

    NmSmallHandleSet(NmSmallHandleSet &&other) noexcept
        : count_(other.count_), overflow_(std::move(other.overflow_)) {
        if (!overflow_ && count_ > 0u) {
            std::memcpy(inline_buf_, other.inline_buf_, sizeof(T) * count_);
        }
        other.count_ = 0u;
    }

    NmSmallHandleSet &operator=(NmSmallHandleSet &&other) noexcept {
        if (this == &other) return *this;
        count_ = other.count_;
        overflow_ = std::move(other.overflow_);
        if (!overflow_ && count_ > 0u) {
            std::memcpy(inline_buf_, other.inline_buf_, sizeof(T) * count_);
        }
        other.count_ = 0u;
        return *this;
    }

    bool insert(T v) {
        if (!overflow_) {
            for (uint32_t i = 0u; i < count_; ++i) {
                if (inline_buf_[i] == v) return false;
            }
            if (count_ < kInlineCap) {
                inline_buf_[count_++] = v;
                return true;
            }
            overflow_ = std::make_unique<std::vector<T>>();
            overflow_->reserve(static_cast<size_t>(kInlineCap) * 2u);
            overflow_->insert(overflow_->end(), inline_buf_, inline_buf_ + kInlineCap);
            overflow_->push_back(v);
            count_ = static_cast<uint32_t>(overflow_->size());
            return true;
        }
        for (const T &x : *overflow_) {
            if (x == v) return false;
        }
        overflow_->push_back(v);
        count_ = static_cast<uint32_t>(overflow_->size());
        return true;
    }

    bool contains(T v) const noexcept {
        const T *p = data();
        const uint32_t n = size();
        for (uint32_t i = 0u; i < n; ++i) {
            if (p[i] == v) return true;
        }
        return false;
    }

    void clear() noexcept {
        count_ = 0u;
        if (overflow_) overflow_->clear();
    }

    void reset_to_inline() noexcept {
        count_ = 0u;
        overflow_.reset();
    }

    uint32_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0u; }
    bool is_inline() const noexcept { return overflow_ == nullptr; }
    bool overflowed() const noexcept { return overflow_ != nullptr; }

    const T *data() const noexcept {
        return overflow_ ? overflow_->data() : inline_buf_;
    }
    const T *begin() const noexcept { return data(); }
    const T *end() const noexcept { return data() + count_; }

    const T &operator[](uint32_t idx) const noexcept { return data()[idx]; }

private:
    T inline_buf_[kInlineCap]{};
    uint32_t count_ = 0u;
    std::unique_ptr<std::vector<T>> overflow_;
};

/* Tracks the minimal 32B-aligned modified byte sub-range inside a bindless descriptor table
 * or payload slab so sync_cpu_to_gpu / EL0 dc cvac flushes ONLY modified entries. */
struct NmBindlessDirtyRange {
    uint64_t begin = UINT64_MAX;
    uint64_t end = 0u;

    bool empty() const noexcept { return begin >= end; }
    uint64_t size() const noexcept { return empty() ? 0u : (end - begin); }
    uint64_t begin_offset() const noexcept { return empty() ? 0u : begin; }
    uint64_t end_offset() const noexcept { return empty() ? 0u : end; }

    void reset() noexcept {
        begin = UINT64_MAX;
        end = 0u;
    }

    void mark(uint64_t off, uint64_t len) noexcept {
        if (len == 0u) return;
        const uint64_t lo = off & ~31ULL;
        const uint64_t hi = (off + len + 31ULL) & ~31ULL;
        if (lo < begin) begin = lo;
        if (hi > end) end = hi;
    }
};

} // namespace nm::mali::rt
