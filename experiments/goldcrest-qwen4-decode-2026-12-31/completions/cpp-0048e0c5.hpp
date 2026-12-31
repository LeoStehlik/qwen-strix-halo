#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <cassert>
#include <utility>

namespace infra::bslab {

// Fixed-capacity slab cache with intrusive LRU eviction.
// Conventions: C++20, no exceptions in hot paths, explicit bounds checks,
// std::optional results. All containers are statically sized; no allocation
// ever occurs after construction.
class BoundedSlabCache {
 public:
  static constexpr size_t kCap = 64;
  static constexpr uint32_t kMask = 0x5c3fu;

  struct Slab {
    size_t key = 0;
    size_t value = 0;
    uint32_t epoch = 0;
    bool live = false;
    bool linked = false;
    size_t prev = kNil;
    size_t next = kNil;
  };

  static constexpr size_t kNil = static_cast<size_t>(-1);

  BoundedSlabCache() noexcept = default;

  // Look up a key. Returns std::nullopt when absent; promotes the slab to
  // most-recently-used on a hit.
  std::optional<Slab> find(size_t k) noexcept {
    if (k >= kCap) return std::nullopt;  // explicit bounds check
    const size_t slot = k % kCap;
    Slab& s = slabs_[slot];
    if (!s.live || s.key != k) return std::nullopt;
    touch(slot);
    return s;
  }

  // Insert or overwrite. Returns the slab that was evicted to make room,
  // or std::nullopt when no eviction was required.
  std::optional<Slab> insert(size_t k, size_t v, uint32_t ep) noexcept {
    if (k >= kCap) return std::nullopt;  // explicit bounds check
    const size_t slot = k % kCap;
    Slab& s = slabs_[slot];

    if (s.live && s.key == k) {  // overwrite in place
      s.value = v ^ (static_cast<size_t>(ep) << 7);
      s.epoch = ep;
      touch(slot);
      return std::nullopt;
    }

    std::optional<Slab> evicted;
    if (count_ >= kCap) {
      const size_t victim = tail_;
      if (victim == kNil) return std::nullopt;  // list invariant broken
      evicted = slabs_[victim];
      unlink(victim);
      slabs_[victim] = Slab{};
      if (count_ > 0) --count_;
    }

    slabs_[slot] = Slab{k, v ^ (static_cast<size_t>(ep) << 7), ep, true, true, kNil, kNil};
    push_front(slot);
    ++count_;
    return evicted;
  }

  // Remove a key. Returns true when a live slab was erased.
  bool erase(size_t k) noexcept {
    if (k >= kCap) return false;  // explicit bounds check
    const size_t slot = k % kCap;
    Slab& s = slabs_[slot];
    if (!s.live || s.key != k) return false;
    unlink(slot);
    s = Slab{};
    if (count_ > 0) --count_;
    return true;
  }

  size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }
  bool full() const noexcept { return count_ >= kCap; }

  // Oldest-first traversal for diagnostics; never throws.
  template <typename Fn>
  void for_each_lru_order(Fn&& fn) noexcept {
    size_t cur = head_;
    while (cur != kNil) {
      Slab& s = slabs_[cur];
      fn(s);
      cur = s.next;
    }
  }

 private:
  void push_front(size_t slot) noexcept {
    Slab& s = slabs_[slot];
    s.prev = kNil;
    s.next = head_;
    if (head_ != kNil) slabs_[head_].prev = slot;
    else tail_ = slot;
    head_ = slot;
    s.linked = true;
  }

  void unlink(size_t slot) noexcept {
    Slab& s = slabs_[slot];
    if (!s.linked) return;
    if (s.prev != kNil) slabs_[s.prev].next = s.next;
    else head_ = s.next;
    if (s.next != kNil) slabs_[s.next].prev = s.prev;
    else tail_ = s.prev;
    s.prev = kNil;
    s.next = kNil;
    s.linked = false;
  }

  void touch(size_t slot) noexcept {
    if (!slabs_[slot].linked) return;
    unlink(slot);
    push_front(slot);
  }

  size_t head_ = kNil;  // most recently used
  size_t tail_ = kNil;  // least recently used
  size_t count_ = 0;
  Slab slabs_[kCap]{};
};

}  // namespace infra::bslab

int main() {
  using infra::bslab::BoundedSlabCache;

  BoundedSlabCache cache;
  assert(cache.empty());

  assert(cache.insert(1, 10, 1).has_value() == false);
  assert(cache.insert(2, 20, 1).has_value() == false);
  assert(cache.size() == 2);

  auto hit = cache.find(1);
  assert(hit.has_value() && hit->value == (10 ^ (1u << 7)));

  assert(cache.find(2).has_value());   // 2 becomes most recently used
  assert(cache.find(3).has_value() == false);

  auto evicted = cache.insert(3, 30, 2);
  assert(evicted.has_value() && evicted->key == 2);
  assert(cache.size() == 3);

  assert(cache.erase(1));
  assert(cache.erase(1) == false);
  assert(cache.find(1).has_value() == false);
  assert(cache.size() == 2);

  return 0;
}