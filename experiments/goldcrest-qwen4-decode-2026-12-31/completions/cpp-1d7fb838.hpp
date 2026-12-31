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
    if (count_ >= kCap) {
      if (!evict_lru()) return false;
    }
    const std::size_t slot = find_slot(k);
    if (slot != kNil) {
      SlabEntry& e = slots_[slot];
      e.value = v ^ (static_cast<Value>(ep) << 5);
      e.epoch = ep;
      e.live = true;
      touch_lru(slot);
      return true;
    }
    const std::size_t fresh = alloc_slot();
    if (fresh == kNil) return false;
    SlabEntry& e = slots_[fresh];
    e.key = k;
    e.value = v ^ (static_cast<Value>(ep) << 5);
    e.epoch = ep;
    e.live = true;
    e.in_lru = true;
    push_lru_front(fresh);
    ++count_;
    return true;
  }

  std::optional<Value> find(Key k) noexcept {
    if (k == 0) return std::nullopt;
    const std::size_t slot = find_slot(k);
    if (slot == kNil) return std::nullopt;
    SlabEntry& e = slots_[slot];
    if (!e.live) return std::nullopt;
    touch_lru(slot);
    return e.value;
  }

  bool erase(Key k) noexcept {
    if (k == 0) return false;
    const std::size_t slot = find_slot(k);
    if (slot == kNil) return false;
    SlabEntry& e = slots_[slot];
    if (!e.live) return false;
    e.live = false;
    e.key = 0;
    e.value = 0;
    e.epoch = 0;
    if (e.in_lru) {
      unlink_lru(slot);
      e.in_lru = false;
    }
    free_slot(slot);
    --count_;
    return true;
  }

  std::size_t size() const noexcept { return count_; }
  std::size_t capacity() const noexcept { return kCap; }
  bool full() const noexcept { return count_ >= kCap; }

 private:
  static constexpr std::size_t kHashBuckets = 128;
  static constexpr std::size_t kHashMask = kHashBuckets - 1;

  static std::size_t hash_key(Key k) noexcept {
    std::uint64_t x = static_cast<std::uint64_t>(k);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<std::size_t>(x) & kHashMask;
  }

  std::size_t find_slot(Key k) const noexcept {
    std::size_t b = hash_key(k);
    for (std::size_t probe = 0; probe < kHashBuckets; ++probe) {
      const std::size_t slot = hash_table_[b];
      if (slot == kNil) return kNil;
      const SlabEntry& e = slots_[slot];
      if (e.live && e.key == k) return slot;
      b = (b + 1) & kHashMask;
    }
    return kNil;
  }

  std::size_t alloc_slot() noexcept {
    if (free_head_ == kNil) return kNil;
    const std::size_t slot = free_head_;
    free_head_ = free_next_[slot];
    return slot;
  }

  void free_slot(std::size_t slot) noexcept {
    free_next_[slot] = free_head_;
    free_head_ = slot;
  }

  void push_lru_front(std::size_t slot) noexcept {
    lru_next_[slot] = lru_head_;
    lru_prev_[slot] = kNil;
    if (lru_head_ != kNil) lru_prev_[lru_head_] = slot;
    else lru_tail_ = slot;
    lru_head_ = slot;
  }

  void unlink_lru(std::size_t slot) noexcept {
    const std::size_t p = lru_prev_[slot];
    const std::size_t n = lru_next_[slot];
    if (p == kNil) lru_head_ = n;
    else lru_next_[p] = n;
    if (n == kNil) lru_tail_ = p;
    else lru_prev_[n] = p;
    lru_next_[slot] = kNil;
    lru_prev_[slot] = kNil;
  }

  void touch_lru(std::size_t slot) noexcept {
    if (!lru_in_lru(slot)) {
      push_lru_front(slot);
      return;
    }
    if (lru_head_ == slot) return;
    unlink_lru(slot);
    push_lru_front(slot);
  }

  bool lru_in_lru(std::size_t slot) const noexcept {
    std::size_t cur = lru_head_;
    while (cur != kNil) {
      if (cur == slot) return true;
      cur = lru_next_[cur];
    }
    return false;
  }

  bool evict_lru() noexcept {
    if (lru_tail_ == kNil) return false;
    const std::size_t slot = lru_tail_;
    SlabEntry& e = slots_[slot];
    if (!e.live) return false;
    const Key old_key = e.key;
    e.live = false;
    e.key = 0;
    e.value = 0;
    e.epoch = 0;
    unlink_lru(slot);
    e.in_lru = false;
    remove_hash(old_key);
    free_slot(slot);
    --count_;
    return true;
  }

  void remove_hash(Key k) noexcept {
    std::size_t b = hash_key(k);
    for (std::size_t probe = 0; probe < kHashBuckets; ++probe) {
      const std::size_t slot = hash_table_[b];
      if (slot == kNil) return;
      const SlabEntry& e = slots_[slot];
      if (e.live && e.key == k) {
        hash_table_[b] = kNil;
        return;
      }
      b = (b + 1) & kHashMask;
    }
  }

  std::size_t count_ = 0;
  std::size_t free_head_ = 0;
  std::size_t lru_head_ = kNil;
  std::size_t lru_tail_ = kNil;
  std::size_t free_next_[kCap]{};
  std::size_t lru_next_[kCap]{};
  std::size_t lru_prev_[kCap]{};
  std::size_t hash_table_[kHashBuckets]{};
  SlabEntry slots_[kCap]{};
};

}  // namespace infra::bslab

int main() {
  infra::bslab::BoundedSlabCache cache;

  assert(cache.insert(1, 10, 1));
  assert(cache.insert(2, 20, 2));
  assert(cache.find(1) == 20 - 10);

  assert(cache.insert(3, 30, 3));
  assert(cache.insert(4, 40, 4));
  assert(cache.find(2) == 20);

  assert(cache.erase(1));
  assert(!cache.erase(1));
  assert(cache.find(1) == std::nullopt);

  assert(cache.insert(5,