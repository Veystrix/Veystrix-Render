#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <sys/types.h>

namespace veystrix_render {

struct S3FifoStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t coalesced_reads = 0;
  uint64_t physical_reads = 0;
  uint64_t physical_bytes_read = 0;
  uint64_t evictions = 0;
  int resident_slots = 0;
  int total_slots = 0;
  uint64_t resident_bytes = 0;
  bool nocache_enabled = false;
};

// S3-FIFO bounded expert pool (Small ~10%, Main ~90%, Ghost FIFO for Small evictions).
// Uses lazy mmap backing so pages are committed on demand and trim() returns memory
// cleanly to the OS before loading the pixel decoder.
class S3FifoPool {
 public:
  struct Record {
    std::string shard;
    int64_t offset = 0;
    int64_t length = 0;
  };

  using Resolver = std::function<Record(int layer, int expert)>;
  using ReadFn = std::function<ssize_t(int fd, void* dst, size_t len, int64_t offset)>;

  S3FifoPool(int num_slots, int64_t record_bytes, Resolver resolver,
             bool nocache = false, ReadFn read_fn = {});
  ~S3FifoPool();

  S3FifoPool(const S3FifoPool&) = delete;
  S3FifoPool& operator=(const S3FifoPool&) = delete;
  S3FifoPool(S3FifoPool&&) noexcept;
  S3FifoPool& operator=(S3FifoPool&&) noexcept;

  // Acquire slot holding (layer, expert). Coalesces concurrent misses.
  int acquire(int layer, int expert);

  // Returns -1 if not currently resident.
  int slot_for(int layer, int expert) const;

  uint8_t* slot_data(int slot);
  const uint8_t* slot_data(int slot) const;

  // Release resident slots and advise OS to reclaim backing pages (madvise MADV_FREE).
  void trim();

  S3FifoStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace veystrix_render
