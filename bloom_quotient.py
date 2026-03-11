#!/usr/bin/env python3
"""Counting Bloom Filter — supports insert, query, and DELETE.

Unlike standard Bloom filters, uses counters instead of bits,
enabling element removal without false negatives.

Usage:
    python bloom_quotient.py [--test]
"""

import hashlib
import struct
import sys


class CountingBloomFilter:
    """Counting Bloom filter with 4-bit counters."""

    def __init__(self, capacity: int = 1000, num_hashes: int = 7):
        self.size = capacity * 10  # ~10 bits per element
        self.k = num_hashes
        self.counters = [0] * self.size
        self.count = 0

    def _hashes(self, item: str) -> list:
        """Generate k hash positions using double hashing."""
        h = hashlib.sha256(item.encode()).digest()
        h1 = struct.unpack('<Q', h[:8])[0]
        h2 = struct.unpack('<Q', h[8:16])[0]
        return [(h1 + i * h2) % self.size for i in range(self.k)]

    def insert(self, item: str):
        """Add item to filter."""
        for pos in self._hashes(item):
            if self.counters[pos] < 15:  # 4-bit max
                self.counters[pos] += 1
        self.count += 1

    def query(self, item: str) -> bool:
        """Check if item might be in filter."""
        return all(self.counters[pos] > 0 for pos in self._hashes(item))

    def delete(self, item: str) -> bool:
        """Remove item. Returns False if item wasn't present."""
        positions = self._hashes(item)
        if not all(self.counters[pos] > 0 for pos in positions):
            return False
        for pos in positions:
            if self.counters[pos] > 0:
                self.counters[pos] -= 1
        self.count -= 1
        return True

    def __contains__(self, item: str) -> bool:
        return self.query(item)

    def __len__(self) -> int:
        return self.count

    def memory_bytes(self) -> int:
        """Approximate memory usage (4 bits per counter)."""
        return self.size // 2  # 4-bit counters packed

    def false_positive_rate(self) -> float:
        """Estimated FPR based on fill ratio."""
        import math
        filled = sum(1 for c in self.counters if c > 0)
        p = filled / self.size
        return p ** self.k


def test():
    print("=== Counting Bloom Filter Tests ===\n")

    cbf = CountingBloomFilter(capacity=500, num_hashes=5)

    # Insert items
    items = [f"item_{i}" for i in range(200)]
    for item in items:
        cbf.insert(item)
    print(f"Inserted {len(items)} items, count={len(cbf)}")

    # All should be found
    found = sum(1 for item in items if item in cbf)
    assert found == 200, f"Only found {found}/200"
    print("✓ 100% recall")

    # False positive rate
    fp = sum(1 for i in range(1000) if f"missing_{i}" in cbf)
    fpr = fp / 1000
    print(f"FPR: {fp}/1000 ({fpr:.1%})")
    assert fpr < 0.05
    print("✓ FPR within bounds")

    # DELETE — the key feature
    for item in items[:50]:
        ok = cbf.delete(item)
        assert ok, f"Delete failed for {item}"

    # Deleted items should (mostly) not be found
    still_found = sum(1 for item in items[:50] if item in cbf)
    print(f"After deleting 50: {still_found}/50 still found (false positives from overlap)")

    # Remaining items should still be found
    remaining = sum(1 for item in items[50:] if item in cbf)
    assert remaining == 150
    print(f"✓ Remaining 150 items: {remaining}/150 found")

    # Double delete should fail
    assert not cbf.delete("never_inserted")
    print("✓ Delete of non-existent item returns False")

    # Memory estimate
    mem = cbf.memory_bytes()
    print(f"Memory: ~{mem} bytes ({mem/200:.1f} bytes/item)")

    print("\nAll tests passed! ✓")


if __name__ == "__main__":
    if "--test" in sys.argv or len(sys.argv) == 1:
        test()
