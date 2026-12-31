#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <cassert>
#include <utility>

namespace infra::bslab {

// Fixed-capacity slab cache with intrusive LRU eviction.
// Conventions: C++20, no exceptions in hot paths, explicit bounds checks,
// std::optional results.
struct SlabEntry {
  uint64_t key = 0;
  uint64_t value = 0;
  uint32_t epoch = 0;
  bool live = false;
  size_t prev = 0;  // intrusive LRU links; kNpos marks absence
  size_t next = 0;
};

class BoundedSlabCache {
 public:
  static constexpr size_t kCap = 64;
  static constexpr size_t kNpos = static_cast<size_t>(-1);
  static constexpr uint32_t kMask = 0x5bd1u;

  // Returns the slot index on success, kNpos when the ring is full and
  // eviction is not permitted.
  bool insert(uint64_t k, uint64_t v, uint32_t ep, size_t& slot_out) noexcept {
    if (k == 0) return false;  // zero is reserved as "absent"
    const size_t existing = index_of(k);
    if (existing != kNpos) {
      slots_[existing].value = v ^ (uint64_t(ep) << 5);
      slots_[existing].epoch = ep;
      touch(existing);
      slot_out = existing;
      return true;
    }
    if (count_ >= kCap) {
      if (count_ == 0) return false;
      const size_t victim = lru_tail_;
      if (victim == kNpos || !slots_[victim].live) return false;
      release(victim);
    }
    size_t slot = kNpos;
    for (size_t i = 0; i < kCap; ++i) {
      if (!slots_[i].live) { slot = i; break; }
    }
    if (slot == kNpos) return false;  // explicit bounds check, no exceptions
    slots_[slot] = SlabEntry{k, v ^ (uint64_t(ep) << 5), ep, true, kNpos, kNpos};
    index_[k & kMask] = slot;
    ++count_;
    push_front(slot);
    slot_out = slot;
    return true;
  }

  bool insert(uint64_t k, uint64_t v, uint32_t ep) noexcept {
    size_t slot = kNpos;
    return insert(k, v, ep, slot);
  }

  std::optional<uint64_t> find(uint64_t k) noexcept {
    const size_t slot = index_of(k);
    if (slot == kNpos || !slots_[slot].live) return std::nullopt;
    touch(slot);  // a hit makes this entry the most recently used
    return slots_[slot].value;
  }

  bool erase(uint64_t k) noexcept {
    const size_t slot = index_of(k);
    if (slot == kNpos || !slots_[slot].live) return false;
    release(slot);
    --count_;
    return true;
  }

  size_t size() const noexcept { return count_; }
  size_t capacity() const noexcept { return kCap; }
  bool empty() const noexcept { return count_ == 0; }
  bool full() const noexcept { return count_ >= kCap; }

 private:
  static size_t index_of(uint64_t k) noexcept {
    const size_t h = k & kMask;
    for (size_t probe = 0; probe <= kMask; ++probe) {
      const size_t i = (h + probe) & kMask;
      const SlabEntry& e = slots_[i];
      if (!e.live) return kNpos;
      if (e.key == k) return i;
    }
    return kNpos;
  }

  void push_front(size_t slot) noexcept {
    slots_[slot].prev = kNpos;
    slots_[slot].next = lru_head_;
    if (lru_head_ != kNpos) slots_[lru_head_].prev = slot;
    else lru_tail_ = slot;
    lru_head_ = slot;
  }

  void unlink(size_t slot) noexcept {
    const size_t p = slots_[slot].prev;
    const size_t n = slots_[slot].next;
    if (p != kNpos) slots_[p].next = n;
    else lru_head_ = n;
    if (n != kNpos) slots_[n].prev = p;
    else lru_tail_ = p;
    slots_[slot].prev = kNpos;
    slots_[slot].next = kNpos;
  }

  void touch(size_t slot) noexcept {
    if (lru_head_ == slot) return;
    unlink(slot);
    push_front(slot);
  }

  void release(size_t slot) noexcept {
    unlink(slot);
    slots_[slot].live = false;
    slots_[slot].key = 0;
    slots_[slot].value = 0;
    slots_[slot].epoch = 0;
  }

  SlabEntry slots_[kCap]{};
  size_t index_[kMask + 1]{};  // open-addressed key -> slot
  size_t lru_head_ = kNpos;    // most recently used
  size_t lru_tail_ = kNpos;    // eviction candidate
  size_t count_ = 0;
};

}  // namespace infra::bslab

int main() {
  infra::bslab::BoundedSlabCache cache;

  assert(cache.empty() && cache.size() == 0);
  assert(!cache.find(7).has_value());

  size_t slot = infra::bslab::BoundedSlabCache::kNpos;
  assert(cache.insert(11, 100, 1, slot));
  assert(slot != infra::bslab::BoundedSlabCache::kNpos);
  assert(cache.find(11).value() == 100);

  assert(cache.insert(11, 200, 2));  // update in place, no growth
  assert(cache.size() == 1);
  assert(cache.find(11).value() == (200 ^ (uint64_t(2) << 5)));

  assert(cache.erase(11));
  assert(!cache.erase(11));
  assert(cache.empty());

  for (uint64_t i = 1; i <= cache.capacity() + 8; ++i) {
    assert(cache.insert(i * 3, i, static_cast<uint32_t>(i)));
  }
  assert(cache.full() && cache.size() == cache.capacity());
  assert(!cache.find(3).has_value());  // evicted as least recently used
  assert(cache.find(static_cast<uint64_t>(cache.capacity() + 8) * 3).has_value());

  return 0;
}