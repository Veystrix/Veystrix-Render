#include "s3fifo_pool.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using veystrix_render::S3FifoPool;

int main() {
  constexpr int64_t kRecBytes = 4096;
  int read_calls = 0;

  S3FifoPool pool(
      10,
      kRecBytes,
      [&](int layer, int expert) {
        return S3FifoPool::Record{"/dev/null", static_cast<int64_t>(layer * 100 + expert), kRecBytes};
      },
      /*nocache=*/false,
      [&](int /*fd*/, void* dst, size_t len, int64_t offset) -> ssize_t {
        ++read_calls;
        uint8_t tag = static_cast<uint8_t>(offset & 0xFF);
        std::memset(dst, tag, len);
        return static_cast<ssize_t>(len);
      });

  // 1. Cold miss -> Small queue.
  int s0 = pool.acquire(0, 1);
  assert(pool.slot_data(s0)[0] == 1);
  assert(pool.stats().misses == 1);
  assert(pool.stats().hits == 0);

  // 2. Hit increments frequency.
  int s0_again = pool.acquire(0, 1);
  assert(s0_again == s0);
  assert(pool.stats().hits == 1);

  // 3. Fill beyond capacity to exercise Small -> Main promotion and Ghost eviction.
  for (int e = 2; e <= 15; ++e) {
    int s = pool.acquire(0, e);
    assert(pool.slot_data(s)[0] == static_cast<uint8_t>(e));
  }
  assert(pool.stats().evictions > 0);
  assert(pool.stats().resident_slots <= 10);

  // 4. Trim releases all resident slots.
  pool.trim();
  assert(pool.stats().resident_slots == 0);
  assert(pool.slot_for(0, 1) == -1);

  std::cout << "test_s3fifo_pool: PASSED (reads=" << read_calls << ")\n";
  return 0;
}
