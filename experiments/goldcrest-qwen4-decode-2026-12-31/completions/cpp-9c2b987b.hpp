#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <cassert>
#include <type_traits>
#include <utility>

namespace infra::bslab {

using SlotIndex = std::uint32_t;
using Epoch = std::uint32_t;

inline constexpr SlotIndex kInvalidSlot = 0xffffffffu;

template <typename Key, typename Value, std::size_t Capacity>
class BoundedSlabCache {
  static_assert(Capacity != 0, "BoundedSlabCache requires a non-zero capacity");
  static_assert(std::is_unsigned_v<Key> || std::is_signed_v<Key>,
                "Key must be an integral type");
  static_assert(std::is_unsigned_v<Value> || std::is_signed_v<Value>,
                "Value must be an integral type");

 public:
  struct Entry {
    Key key = Key(0);
    Value value = Value(0);
    Epoch epoch = Epoch(0);
    bool live = false;
  };

  static constexpr std::size_t kCap = Capacity;
  static constexpr std::size_t kMaxLive = Capacity;

  bool insert(const Key& k, const Value& v, Epoch ep) noexcept {
    if (k == Key(0)) return false;

    const SlotIndex existing = find_slot(k);
    if (existing != kInvalidSlot) {
      Entry& e = slots_[existing];
      e.value = v;
      e.epoch = ep;
      e.live = true;
      touch(existing);
      return true;
    }

    if (count_ >= kCap) {
      if (!evict_one()) return false;
    }

    const SlotIndex slot = alloc_slot();
    if (slot == kInvalidSlot) return false;

    Entry& e = slots_[slot];
    e = Entry{k, v, ep, true};
    ++count_;
    push_lru_front(slot);
    return true;
  }

  std::optional<Entry> find(const Key& k) const noexcept {
    if (k == Key(0)) return std::nullopt;

    const SlotIndex slot = find_slot(k);
    if (slot == kInvalidSlot) return std::nullopt;

    const Entry& e = slots_[slot];
    if (!e.live) return std::nullopt;

    const_cast<BoundedSlabCache*>(this)->touch(slot);
    return e;
  }

  std::optional<Entry> erase(const Key& k) noexcept {
    if (k == Key(0)) return std::nullopt;

    const SlotIndex slot = find_slot(k);
    if (slot == kInvalidSlot) return std::nullopt;

    Entry e = slots_[slot];
    if (!e.live) return std::nullopt;

    slots_[slot] = Entry{};
    free_slot(slot);
    remove_lru(slot);
    --count_;
    return e;
  }

  std::size_t size() const noexcept { return count_; }
  bool empty() const noexcept { return count_ == 0; }
  bool full() const noexcept { return count_ >= kCap; }

 private:
  struct LruNode {
    SlotIndex prev = kInvalidSlot;
    SlotIndex next = kInvalidSlot;
  };

  [[nodiscard]] SlotIndex alloc_slot() noexcept {
    if (free_head_ == kInvalidSlot) return kInvalidSlot;
    const SlotIndex slot = free_head_;
    free_head_ = lru_[slot].next;
    if (free_head_ != kInvalidSlot) lru_[free_head_].prev = kInvalidSlot;
    return slot;
  }

  void free_slot(SlotIndex slot) noexcept {
    lru_[slot].next = free_head_;
    lru_[slot].prev = kInvalidSlot;
    free_head_ = slot;
  }

  void push_lru_front(SlotIndex slot) noexcept {
    lru_[slot].prev = kInvalidSlot;
    lru_[slot].next = lru_head_;
    if (lru_head_ != kInvalidSlot) lru_[lru_head_].prev = slot;
    lru_head_ = slot;
    if (lru_tail_ == kInvalidSlot) lru_tail_ = slot;
  }

  void remove_lru(SlotIndex slot) noexcept {
    const SlotIndex p = lru_[slot].prev;
    const SlotIndex n = lru_[slot].next;

    if (p == kInvalidSlot) {
      lru_head_ = n;
    } else {
      lru_[p].next = n;
    }

    if (n == kInvalidSlot) {
      lru_tail_ = p;
    } else {
      lru_[n].prev = p;
    }

    lru_[slot].prev = kInvalidSlot;
    lru_[slot].next = kInvalidSlot;
  }

  void touch(SlotIndex slot) noexcept {
    if (slot == kInvalidSlot) return;
    if (lru_head_ == slot) return;
    remove_lru(slot);
    push_lru_front(slot);
  }

  [[nodiscard]] bool evict_one() noexcept {
    if (count_ == 0) return false;
    if (lru_tail_ == kInvalidSlot) return false;

    const SlotIndex victim = lru_tail_;
    remove_lru(victim);
    slots_[victim] = Entry{};
    free_slot(victim);
    --count_;
    return true;
  }

  [[nodiscard]] SlotIndex find_slot(const Key& k) const noexcept {
    for (std::size_t i = 0; i < kCap; ++i) {
      const Entry& e = slots_[i];
      if (e.live && e.key == k) return static_cast<SlotIndex>(i);
    }
    return kInvalidSlot;
  }

  std::size_t count_ = 0;
  SlotIndex lru_head_ = kInvalidSlot;
  SlotIndex lru_tail_ = kInvalidSlot;
  SlotIndex free_head_ = kInvalidSlot;
  Entry slots_[kCap]{};
  LruNode lru_[kCap]{};
};

}  // namespace infra::bslab

int main() {
  using Cache = infra::bslab::BoundedSlabCache<std::uint32_t, std::uint32_t, 4>;

  Cache c;
  assert(c.size() == 0);
  assert(c.insert(1, 10, 1));
  assert(c.insert(2, 20, 2));
  assert(c.insert(3, 30, 3));
  assert(c.insert(4, 40, 4));
  assert(c.full());

  auto v2 = c.find(2);
  assert(v2.has_value());
  assert(v2->value == 20);

  assert(c.insert(5, 50, 5));
  auto v1 = c.find(1);
  assert(!v1.has_value());

  auto v5 = c.find(5);
  assert(v5.has_value());
  assert(v5->value == 50);

  auto removed = c.erase(5);
  assert(removed.has_value());
  assert(c.size() == 3);
}