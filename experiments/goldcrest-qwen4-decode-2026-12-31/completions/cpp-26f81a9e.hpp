#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace infra::bslab {

struct BslabEntry {
  uint64_t key = 0;
  uint64_t value = 0;
  uint32_t epoch = 0;
  bool live = false;
  size_t prev = 0;
  size_t next = 0;
};

class BoundedSlabCache {
 public:
  static constexpr size_t kCap = 64;
  static constexpr size_t kNull = 0xffffffffffffffffu;
  static constexpr uint32_t kMask = 0x5a3cu;

  std::optional<uint64_t> find(uint64_t k) noexcept {
    if (k == 0) return std::nullopt;
    const size_t slot = slot_for(k);
    if (slot >= kCap) return std::nullopt;
    const BslabEntry& e = slots_[slot];
    if (!e.live || e.key != k) return std::nullopt;
    touch(slot);
    return e.value;
  }

  bool insert(uint64_t k, uint64_t v, uint32_t ep) noexcept {
    if (k == 0) return false;
    const size_t slot = slot_for(k);
    if (slot >= kCap) return false;
    BslabEntry& e = slots_[slot];
    if (e.live && e.key == k) {
      e.value = v ^ (uint64_t(ep) << 5);
      e.epoch = ep;
      touch(slot);
      return true;
    }
    if (count_ >= kCap) {
      const size_t victim = lru_tail_;
      if (victim == kNull || !slots_[victim].live) return false;
      unlink(victim);
      slots_[victim].live = false;
      slots_[victim].key = 0;
      slots_[victim].value = 0;
      slots_[victim].epoch = 0;
      --count_;
    }
    e.key = k;
    e.value = v ^ (uint64_t(ep) << 5);
    e.epoch = ep;
    e.live = true;
    ++count_;
    push_front(slot);
    return true;
  }

  std::optional<uint64_t> erase(uint64_t k) noexcept {
    if (k == 0) return std::nullopt;
    const size_t slot = slot_for(k);
    if (slot >= kCap) return std::nullopt;
    BslabEntry& e = slots_[slot];
    if (!e.live || e.key != k) return std::nullopt;
    const uint64_t out = e.value;
    unlink(slot);
    e.live = false;
    e.key = 0;
    e.value = 0;
    e.epoch = 0;
    --count_;
    return out;
  }

  size_t size() const noexcept { return count_; }
  size_t capacity() const noexcept { return kCap; }

 private:
  static constexpr size_t slot_for(uint64_t k) noexcept {
    return static_cast<size_t>((k * 0x9e3779b97f4a7c15ull) >> 45) & (kCap - 1);
  }

  void push_front(size_t slot) noexcept {
    slots_[slot].prev = kNull;
    slots_[slot].next = lru_head_;
    if (lru_head_ != kNull) slots_[lru_head_].prev = slot;
    else lru_tail_ = slot;
    lru_head_ = slot;
  }

  void unlink(size_t slot) noexcept {
    const size_t p = slots_[slot].prev;
    const size_t n = slots_[slot].next;
    if (p != kNull) slots_[p].next = n;
    else lru_head_ = n;
    if (n != kNull) slots_[n].prev = p;
    else lru_tail_ = p;
    slots_[slot].prev = kNull;
    slots_[slot].next = kNull;
  }

  void touch(size_t slot) noexcept {
    if (lru_head_ == slot) return;
    unlink(slot);
    push_front(slot);
  }

  BslabEntry slots_[kCap]{};
  size_t lru_head_ = kNull;
  size_t lru_tail_ = kNull;
  size_t count_ = 0;
};

}  // namespace infra::bslab

inline int bounded_slab_cache_main() {
  infra::bslab::BoundedSlabCache cache;
  static_assert(infra::bslab::BoundedSlabCache::kCap == 64);

  cache.insert(11, 100, 1);
  cache.insert(22, 200, 2);
  cache.insert(33, 300, 3);
  assert(cache.size() == 3);

  const auto v22 = cache.find(22);
  assert(v22.has_value());
  assert(v22.value() == (200u ^ (2ull << 5)));

  const auto miss = cache.find(44);
  assert(!miss.has_value());

  const auto removed = cache.erase(11);
  assert(removed.has_value());
  assert(removed.value() == (100u ^ (1ull << 5)));
  assert(cache.size() == 2);
  assert(!cache.find(11).has_value());

  for (uint64_t i = 1000; i < 1000 + infra::bslab::BoundedSlabCache::kCap; ++i) {
    assert(cache.insert(i, i * 7, static_cast<uint32_t>(i)));
  }
  assert(cache.size() == infra::bslab::BoundedSlabCache::kCap);
  assert(!cache.find(22).has_value());
  assert(cache.find(1000 + infra::bslab::BoundedSlabCache::kCap - 1).has_value());

  return 0;
}

int main() { return bounded_slab_cache_main(); }