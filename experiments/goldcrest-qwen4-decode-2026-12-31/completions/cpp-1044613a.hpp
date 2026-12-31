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
  static_assert(std::is_unsigned_v<Key>, "Key must be an unsigned integral type");
  static_assert(std::is_unsigned_v<Value>, "Value must be an unsigned integral type");

 public:
  struct Entry {
    Key key = 0;
    Value value = 0;
    Epoch epoch = 0;
    bool live = false;
  };

  struct Stats {
    std::size_t size = 0;
    std::size_t capacity = Capacity;
    std::size_t insertCount = 0;
    std::size_t findCount = 0;
    std::size_t eraseCount = 0;
    std::size_t evictCount = 0;
    std::size_t fullRejectCount = 0;
  };

  BoundedSlabCache() noexcept = default;

  bool insert(Key key, Value value, Epoch epoch) noexcept {
    if (key == 0) return false;

    const SlotIndex slot = findSlotLocked(key);
    if (slot != kInvalidSlot) {
      Entry& entry = slots_[slot];
      entry.value = value;
      entry.epoch = epoch;
      entry.live = true;
      touchLocked(slot);
      ++insertCount_;
      return true;
    }

    if (size_ == Capacity) {
      const SlotIndex victim = lruHead_;
      if (victim == kInvalidSlot) return false;
      eraseSlotLocked(victim);
      ++evictCount_;
    }

    const SlotIndex fresh = findFreeSlotLocked();
    if (fresh == kInvalidSlot) {
      ++fullRejectCount_;
      return false;
    }

    slots_[fresh] = Entry{key, value, epoch, true};
    pushLruFrontLocked(fresh);
    ++size_;
    ++insertCount_;
    return true;
  }

  std::optional<Entry> find(Key key) noexcept {
    ++findCount_;
    if (key == 0) return std::nullopt;

    const SlotIndex slot = findSlotLocked(key);
    if (slot == kInvalidSlot) return std::nullopt;

    touchLocked(slot);
    return slots_[slot];
  }

  bool erase(Key key) noexcept {
    if (key == 0) return false;

    const SlotIndex slot = findSlotLocked(key);
    if (slot == kInvalidSlot) return false;

    eraseSlotLocked(slot);
    ++eraseCount_;
    return true;
  }

  std::optional<Entry> eraseLru() noexcept {
    if (size_ == 0 || lruHead_ == kInvalidSlot) return std::nullopt;

    const SlotIndex slot = lruHead_;
    const Entry entry = slots_[slot];
    eraseSlotLocked(slot);
    ++eraseCount_;
    return entry;
  }

  std::size_t size() const noexcept { return size_; }
  static constexpr std::size_t capacity() noexcept { return Capacity; }
  bool empty() const noexcept { return size_ == 0; }
  bool full() const noexcept { return size_ == Capacity; }

  Stats stats() const noexcept {
    return Stats{
        size_,
        Capacity,
        insertCount_,
        findCount_,
        eraseCount_,
        evictCount_,
        fullRejectCount_};
  }

 private:
  static constexpr SlotIndex nextSlot(SlotIndex slot) noexcept {
    return static_cast<SlotIndex>((slot + 1u) % static_cast<SlotIndex>(Capacity));
  }

  static constexpr SlotIndex prevSlot(SlotIndex slot) noexcept {
    return static_cast<SlotIndex>((slot + static_cast<SlotIndex>(Capacity) - 1u) %
                                  static_cast<SlotIndex>(Capacity));
  }

  SlotIndex findSlotLocked(Key key) const noexcept {
    for (SlotIndex probe = 0; probe < Capacity; ++probe) {
      const Entry& entry = slots_[probe];
      if (entry.live && entry.key == key) return probe;
    }
    return kInvalidSlot;
  }

  SlotIndex findFreeSlotLocked() const noexcept {
    for (SlotIndex probe = 0; probe < Capacity; ++probe) {
      if (!slots_[probe].live) return probe;
    }
    return kInvalidSlot;
  }

  void unlinkLruLocked(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    if (lruNext_[slot] == kInvalidSlot && lruPrev_[slot] == kInvalidSlot) return;

    const SlotIndex next = lruNext_[slot];
    const SlotIndex prev = lruPrev_[slot];

    if (next != kInvalidSlot) lruPrev_[next] = prev;
    if (prev != kInvalidSlot) lruNext_[prev] = next;

    if (lruHead_ == slot) lruHead_ = next;
    if (lruTail_ == slot) lruTail_ = prev;

    lruNext_[slot] = kInvalidSlot;
    lruPrev_[slot] = kInvalidSlot;
  }

  void pushLruFrontLocked(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;

    lruNext_[slot] = lruHead_;
    lruPrev_[slot] = kInvalidSlot;

    if (lruHead_ != kInvalidSlot) {
      lruPrev_[lruHead_] = slot;
    } else {
      lruTail_ = slot;
    }

    lruHead_ = slot;
  }

  void touchLocked(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    if (!slots_[slot].live) return;
    if (lruHead_ == slot) return;

    unlinkLruLocked(slot);
    pushLruFrontLocked(slot);
  }

  void eraseSlotLocked(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    if (!slots_[slot].live) return;

    slots_[slot] = Entry{};
    unlinkLruLocked(slot);
    --size_;
  }

 private:
  Entry slots_[Capacity]{};
  SlotIndex lruNext_[Capacity]{};
  SlotIndex lruPrev_[Capacity]{};
  SlotIndex lruHead_ = kInvalidSlot;
  SlotIndex lruTail_ = kInvalidSlot;
  std::size_t size_ = 0;
  std::size_t insertCount_ = 0;
  std::size_t findCount_ = 0;
  std::size_t eraseCount_ = 0;
  std::size_t evictCount_ = 0;
  std::size_t fullRejectCount_ = 0;
};

}  // namespace infra::bslab

int main() {
  infra::bslab::BoundedSlabCache<std::uint32_t, std::uint32_t, 4> cache;

  assert(cache.empty());
  assert(cache.size() == 0);
  assert(cache.capacity() == 4);

  assert(cache.insert(1, 10, 1));
  assert(cache.insert(2, 20, 2));
  assert(cache.insert(3, 30, 3));
  assert(cache.insert(4, 40, 4));
  assert(cache.full());

  auto found = cache.find(1);
  assert(found.has_value());
  assert(found->key == 1);
  assert(found->value == 10);
  assert(found->epoch == 1);

  assert(cache.insert(1, 11, 5));
  auto updated = cache.find(1);
  assert(updated.has_value());
  assert(updated->value == 11);
  assert(updated->epoch == 5);

  assert(cache.insert(5, 50, 6));
  assert(cache.size() == 4);
  assert(!cache.find(2).has_value());
  assert(cache.find(1).has_value());
  assert(cache.find(3).has_value());
  assert(cache.find(4).has_value());
  assert(cache.find(5).has_value());

  assert(cache.erase(3));
  assert(!cache.erase(3));
  assert(cache.size() == 3);
  assert(!cache.find(3).has_value());

  auto evicted = cache.eraseLru();
  assert(evicted.has