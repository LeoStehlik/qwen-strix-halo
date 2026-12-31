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
    ++insertCount_;
    if (containsKey_(key)) {
      const SlotIndex slot = indexByKey_(key);
      Entry& entry = slots_[slot];
      entry.value = value;
      entry.epoch = epoch;
      entry.live = true;
      touch_(slot);
      return true;
    }

    if (size_ == Capacity) {
      ++fullRejectCount_;
      if (!evictOldestLocked_()) return false;
    }

    const SlotIndex slot = firstFreeSlot_ == kInvalidSlot ? takeFreeSlot_() : firstFreeSlot_;
    if (slot == kInvalidSlot) return false;

    firstFreeSlot_ = nextFreeSlot_[slot];
    nextFreeSlot_[slot] = kInvalidSlot;

    Entry& entry = slots_[slot];
    entry = Entry{key, value, epoch, true};

    keyToSlot_[key] = slot;
    slotToKey_[slot] = key;
    ++size_;
    ++insertCount_;
    pushFront_(slot);
    return true;
  }

  std::optional<Entry> find(Key key) noexcept {
    ++findCount_;
    if (key == 0) return std::nullopt;
    const SlotIndex slot = indexByKey_(key);
    if (slot == kInvalidSlot) return std::nullopt;

    Entry& entry = slots_[slot];
    if (!entry.live || entry.key != key) {
      clearKeyLink_(slot);
      return std::nullopt;
    }

    touch_(slot);
    return entry;
  }

  bool erase(Key key) noexcept {
    ++eraseCount_;
    if (key == 0) return false;
    const SlotIndex slot = indexByKey_(key);
    if (slot == kInvalidSlot) return false;

    Entry& entry = slots_[slot];
    if (!entry.live || entry.key != key) {
      clearKeyLink_(slot);
      return false;
    }

    entry = Entry{};
    clearKeyLink_(slot);
    pushFreeSlot_(slot);
    --size_;
    return true;
  }

  std::optional<Entry> eraseOldest() noexcept {
    if (size_ == 0) return std::nullopt;
    const SlotIndex slot = oldestSlot_();
    if (slot == kInvalidSlot) return std::nullopt;

    Entry entry = slots_[slot];
    if (!entry.live) {
      clearKeyLink_(slot);
      return std::nullopt;
    }

    slots_[slot] = Entry{};
    clearKeyLink_(slot);
    pushFreeSlot_(slot);
    --size_;
    ++evictCount_;
    return entry;
  }

  std::size_t size() const noexcept { return size_; }
  static constexpr std::size_t capacity() noexcept { return Capacity; }
  bool empty() const noexcept { return size_ == 0; }
  bool full() const noexcept { return size_ == Capacity; }

  Stats stats() const noexcept {
    return Stats{size_, Capacity, insertCount_, findCount_, eraseCount_, evictCount_, fullRejectCount_};
  }

 private:
  static constexpr SlotIndex kSentinel = static_cast<SlotIndex>(Capacity);

  [[nodiscard]] SlotIndex takeFreeSlot_() noexcept {
    for (SlotIndex slot = 0; slot < Capacity; ++slot) {
      if (nextFreeSlot_[slot] != kInvalidSlot) {
        const SlotIndex taken = slot;
        slot = nextFreeSlot_[slot];
        nextFreeSlot_[taken] = kInvalidSlot;
        return taken;
      }
    }
    return kInvalidSlot;
  }

  void pushFreeSlot_(SlotIndex slot) noexcept {
    nextFreeSlot_[slot] = firstFreeSlot_;
    firstFreeSlot_ = slot;
  }

  [[nodiscard]] SlotIndex indexByKey_(Key key) const noexcept {
    if (key == 0) return kInvalidSlot;
    std::uint64_t h = static_cast<std::uint64_t>(key);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return static_cast<SlotIndex>(h % static_cast<std::uint64_t>(Capacity));
  }

  [[nodiscard]] bool containsKey_(Key key) const noexcept {
    if (key == 0) return false;
    SlotIndex slot = indexByKey_(key);
    for (std::size_t probe = 0; probe < Capacity; ++probe) {
      const Entry& entry = slots_[slot];
      if (!entry.live) return false;
      if (entry.key == key) return true;
      slot = nextSlot_(slot);
    }
    return false;
  }

  void clearKeyLink_(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    const Key key = slotToKey_[slot];
    if (key != 0) {
      SlotIndex cursor = indexByKey_(key);
      for (std::size_t probe = 0; probe < Capacity; ++probe) {
        const Entry& entry = slots_[cursor];
        if (!entry.live) break;
        if (entry.key == key) {
          keyToSlot_[key] = kInvalidSlot;
          break;
        }
        cursor = nextSlot_(cursor);
      }
    }
    slotToKey_[slot] = 0;
    unlink_(slot);
  }

  [[nodiscard]] SlotIndex oldestSlot_() const noexcept {
    if (tail_ == kSentinel) return kInvalidSlot;
    return prev_[tail_];
  }

  void pushFront_(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    next_[slot] = head_;
    prev_[slot] = kSentinel;

    if (head_ != kSentinel) prev_[head_] = slot;
    else tail_ = slot;

    head_ = slot;
    if (tail_ == kSentinel) tail_ = slot;
  }

  void unlink_(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    if (!linked_(slot)) return;

    const SlotIndex p = prev_[slot];
    const SlotIndex n = next_[slot];

    if (p == kSentinel) head_ = n;
    else next_[p] = n;

    if (n == kSentinel) tail_ = p;
    else prev_[n] = p;

    prev_[slot] = kSentinel;
    next_[slot] = kSentinel;
  }

  void touch_(SlotIndex slot) noexcept {
    if (slot >= Capacity) return;
    if (!linked_(slot)) {
      pushFront_(slot);
      return;
    }
    if (head_ == slot) return;
    unlink_(slot);
    pushFront_(slot);
  }

  [[nodiscard]] bool linked_(SlotIndex slot) const noexcept {
    if (slot >= Capacity) return false;
    if (prev_[slot] == kSentinel && next_[slot] == kSentinel) return false;
    return head_ != kSentinel && slotToKey_[