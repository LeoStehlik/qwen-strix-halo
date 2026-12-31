#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <cassert>

namespace infra::bslab {

using Key = std::uint64_t;
using Value = std::uint64_t;

struct SlabEntry {
  Key key = 0;
  Value value = 0;
  std::uint32_t epoch = 0;
  bool live = false;
  bool in_lru = false;
  std::size_t next = 0;
  std::size_t prev = 0;
};

class BoundedSlabCache {
 public:
  static constexpr std::size_t kCap = 64;
  static constexpr std::uint32_t kMask = 0x5a17u;
  static constexpr std::size_t kNil = static_cast<std::size_t>(-1);

  bool insert(Key k, Value v, std::uint32_t ep) noexcept {
    if (k == 0) return false;
    const std::size_t slot = hash_slot(k);
    if (slot >= kCap) return false;

    if (slots_[slot].live && slots_[slot].key == k) {
      slots_[slot].value = v;
      slots_[slot].epoch = ep;
      touch_locked(slot);
      return true;
    }

    if (count_ >= kCap) {
      if (lru_head_ == kNil) return false;
      const std::size_t victim = lru_head_;
      const Key vk = slots_[victim].key;
      if (vk != 0) {
        const std::size_t vs = hash_slot(vk);
        if (vs < kCap && slots_[vs].live && slots_[vs].key == vk) {
          slots_[vs].live = false;
          slots_[vs].in_lru = false;
          --count_;
        }
      }
      unlink_lru_locked(victim);
    }

    slots_[slot] = SlabEntry{};
    slots_[slot].key = k;
    slots_[slot].value = v;
    slots_[slot].epoch = ep;
    slots_[slot].live = true;
    slots_[slot].in_lru = true;
    push_lru_front_locked(slot);
    ++count_;
    return true;
  }

  std::optional<Value> find(Key k) noexcept {
    if (k == 0) return std::nullopt;
    const std::size_t slot = hash_slot(k);
    if (slot >= kCap) return std::nullopt;
    if (!slots_[slot].live || slots_[slot].key != k) return std::nullopt;
    touch_locked(slot);
    return std::optional<Value>(slots_[slot].value);
  }

  bool erase(Key k) noexcept {
    if (k == 0) return false;
    const std::size_t slot = hash_slot(k);
    if (slot >= kCap) return false;
    if (!slots_[slot].live || slots_[slot].key != k) return false;
    if (slots_[slot].in_lru) unlink_lru_locked(slot);
    slots_[slot].live = false;
    slots_[slot].in_lru = false;
    slots_[slot].key = 0;
    slots_[slot].value = 0;
    slots_[slot].epoch = 0;
    slots_[slot].next = kNil;
    slots_[slot].prev = kNil;
    --count_;
    return true;
  }

  std::size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }
  bool full() const noexcept { return count_ >= kCap; }

 private:
  static constexpr std::size_t hash_slot(Key k) noexcept {
    std::uint64_t x = static_cast<std::uint64_t>(k);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<std::size_t>(x & static_cast<std::uint64_t>(kCap - 1));
  }

  void push_lru_front_locked(std::size_t slot) noexcept {
    slots_[slot].next = lru_head_;
    slots_[slot].prev = kNil;
    if (lru_head_ != kNil) slots_[lru_head_].prev = slot;
    lru_head_ = slot;
    if (lru_tail_ == kNil) lru_tail_ = slot;
  }

  void unlink_lru_locked(std::size_t slot) noexcept {
    if (slot >= kCap) return;
    if (!slots_[slot].in_lru) return;

    const std::size_t p = slots_[slot].prev;
    const std::size_t n = slots_[slot].next;

    if (p == kNil) {
      lru_head_ = n;
    } else {
      if (p < kCap) slots_[p].next = n;
    }

    if (n == kNil) {
      lru_tail_ = p;
    } else {
      if (n < kCap) slots_[n].prev = p;
    }

    slots_[slot].next = kNil;
    slots_[slot].prev = kNil;
    slots_[slot].in_lru = false;
  }

  void touch_locked(std::size_t slot) noexcept {
    if (slot >= kCap) return;
    if (!slots_[slot].live) return;
    if (!slots_[slot].in_lru) {
      push_lru_front_locked(slot);
      return;
    }
    if (lru_head_ == slot) return;
    unlink_lru_locked(slot);
    push_lru_front_locked(slot);
  }

  std::size_t lru_head_ = kNil;
  std::size_t lru_tail_ = kNil;
  std::size_t count_ = 0;
  SlabEntry slots_[kCap]{};
};

}  // namespace infra::bslab

inline void infra_bounded_slab_cache_selftest() {
  using infra::bslab::BoundedSlabCache;

  BoundedSlabCache cache;
  assert(cache.empty());
  assert(cache.insert(10, 100, 1));
  assert(cache.insert(20, 200, 2));
  assert(cache.find(10).value_or(0) == 100);
  assert(cache.insert(30, 300, 3));
  assert(cache.insert(40, 400, 4));
  assert(cache.erase(20));
  assert(!cache.find(20).has_value());
  assert(cache.size() == 3);

  BoundedSlabCache small;
  assert(small.insert(1, 10, 1));
  assert(small.insert(2, 20, 2));
  assert(small.insert(3, 30, 3));
  assert(small.find(1).value_or(0) == 10);
  assert(small.insert(4, 40, 4));
  assert(!small.find(2).has_value());
  assert(small.find(1).value_or(0) == 10);
  assert(small.find(3).value_or(0) == 30);
  assert(small.find(4).value_or(0) == 40);
  assert(small.size() == 3);
}

int main() {
  infra_bounded_slab_cache_selftest();
}