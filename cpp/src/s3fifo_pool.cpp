#include "s3fifo_pool.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <future>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace veystrix_render {

namespace {

ssize_t default_pread(int fd, void* dst, size_t len, int64_t offset) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < len) {
    ssize_t got = ::pread(
        fd,
        p + done,
        len - done,
        static_cast<off_t>(offset + static_cast<int64_t>(done)));
    if (got > 0) {
      done += static_cast<size_t>(got);
    } else if (got < 0 && errno == EINTR) {
      continue;
    } else {
      return -1;
    }
  }
  return static_cast<ssize_t>(len);
}

int64_t encode_key(int layer, int expert) {
  return (static_cast<int64_t>(layer) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(expert));
}

}  // namespace

struct S3FifoPool::Impl {
  enum class QueueKind : uint8_t { None = 0, Small = 1, Main = 2 };

  struct SlotMeta {
    int64_t key = -1;
    uint8_t freq = 0;
    QueueKind queue = QueueKind::None;
    bool inflight = false;
  };

  struct InFlight {
    std::shared_future<int> future;
  };

  int num_slots;
  int small_cap;
  int main_cap;
  int ghost_cap;
  int64_t record_bytes;
  Resolver resolver;
  ReadFn read_fn;
  bool nocache;

  std::mutex fd_mu;
  std::unordered_map<std::string, int> cached_fds;
  std::unordered_map<std::string, int> uncached_fds;

  uint8_t* buf = nullptr;
  size_t buf_bytes = 0;

  std::mutex mu;
  std::vector<SlotMeta> slots;
  std::unordered_map<int64_t, int> slot_of;
  std::vector<int> free_slots;

  // S3-FIFO queues store slot indices; ghost_q stores evicted Small keys.
  std::deque<int> small_q;
  std::deque<int> main_q;
  std::deque<int64_t> ghost_q;
  std::unordered_set<int64_t> ghost_set;

  std::unordered_map<int64_t, std::shared_ptr<InFlight>> inflight;

  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t coalesced = 0;
  uint64_t physical_reads = 0;
  uint64_t physical_bytes = 0;
  uint64_t evictions = 0;

  Impl(int n_slots, int64_t r_bytes, Resolver res, bool nc, ReadFn rf)
      : num_slots(n_slots),
        small_cap(std::max(1, n_slots / 10)),
        main_cap(std::max(1, n_slots - std::max(1, n_slots / 10))),
        ghost_cap(std::max(1, n_slots)),
        record_bytes(r_bytes),
        resolver(std::move(res)),
        read_fn(std::move(rf)),
        nocache(nc) {
    if (num_slots < 1) {
      throw std::runtime_error("S3FifoPool requires >= 1 slot");
    }
    if (record_bytes < 4 || record_bytes % 4 != 0) {
      throw std::runtime_error("S3FifoPool record_bytes must be positive multiple of 4");
    }
    if (!resolver) {
      throw std::runtime_error("S3FifoPool requires a resolver");
    }
    if (!read_fn) {
      read_fn = default_pread;
    }

    buf_bytes = static_cast<size_t>(num_slots) * static_cast<size_t>(record_bytes);
    void* raw = ::mmap(nullptr, buf_bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (raw == MAP_FAILED) {
      throw std::runtime_error("mmap failed for S3FifoPool");
    }
    buf = static_cast<uint8_t*>(raw);

    slots.resize(static_cast<size_t>(num_slots));
    free_slots.reserve(static_cast<size_t>(num_slots));
    for (int i = num_slots - 1; i >= 0; --i) {
      free_slots.push_back(i);
    }
  }

  ~Impl() {
    if (buf != nullptr) {
      ::munmap(buf, buf_bytes);
      buf = nullptr;
    }
    for (auto& kv : cached_fds) {
      if (kv.second >= 0) ::close(kv.second);
    }
    for (auto& kv : uncached_fds) {
      if (kv.second >= 0) ::close(kv.second);
    }
  }

  int open_fd(const std::string& shard, bool uncached) {
    int fd = ::open(shard.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("cannot open shard: " + shard);
    }
    if (uncached) {
#ifdef F_NOCACHE
      ::fcntl(fd, F_NOCACHE, 1);
#endif
#ifdef F_RDAHEAD
      ::fcntl(fd, F_RDAHEAD, 0);
#endif
    }
    return fd;
  }

  int get_fd(const std::string& shard, bool uncached) {
    std::lock_guard<std::mutex> lk(fd_mu);
    auto& table = uncached ? uncached_fds : cached_fds;
    auto it = table.find(shard);
    if (it != table.end()) {
      return it->second;
    }
    int fd = open_fd(shard, uncached);
    table.emplace(shard, fd);
    return fd;
  }

  void push_ghost_locked(int64_t key) {
    if (ghost_set.find(key) != ghost_set.end()) {
      return;
    }
    while (static_cast<int>(ghost_q.size()) >= ghost_cap) {
      int64_t old = ghost_q.front();
      ghost_q.pop_front();
      ghost_set.erase(old);
    }
    ghost_q.push_back(key);
    ghost_set.insert(key);
  }

  int evict_main_locked() {
    const size_t limit = main_q.size() * 4 + 1;
    for (size_t step = 0; step < limit && !main_q.empty(); ++step) {
      int s = main_q.front();
      main_q.pop_front();
      auto& meta = slots[static_cast<size_t>(s)];
      if (meta.inflight) {
        main_q.push_back(s);
        continue;
      }
      if (meta.freq > 0) {
        meta.freq -= 1;
        main_q.push_back(s);
      } else {
        slot_of.erase(meta.key);
        meta.key = -1;
        meta.freq = 0;
        meta.queue = QueueKind::None;
        ++evictions;
        return s;
      }
    }
    return -1;
  }

  int evict_small_locked() {
    const size_t limit = small_q.size() * 2 + 1;
    for (size_t step = 0; step < limit && !small_q.empty(); ++step) {
      int s = small_q.front();
      small_q.pop_front();
      auto& meta = slots[static_cast<size_t>(s)];
      if (meta.inflight) {
        small_q.push_back(s);
        continue;
      }
      if (meta.freq > 0) {
        meta.freq = 0;
        meta.queue = QueueKind::Main;
        main_q.push_back(s);
        while (static_cast<int>(main_q.size()) > main_cap) {
          int victim = evict_main_locked();
          if (victim < 0) break;
          free_slots.push_back(victim);
        }
      } else {
        push_ghost_locked(meta.key);
        slot_of.erase(meta.key);
        meta.key = -1;
        meta.freq = 0;
        meta.queue = QueueKind::None;
        ++evictions;
        return s;
      }
    }
    return -1;
  }

  int allocate_slot_locked() {
    if (!free_slots.empty()) {
      int s = free_slots.back();
      free_slots.pop_back();
      return s;
    }
    if (static_cast<int>(small_q.size()) >= small_cap || main_q.empty()) {
      int victim = evict_small_locked();
      if (victim >= 0) return victim;
    }
    int victim = evict_main_locked();
    if (victim >= 0) return victim;
    if (!free_slots.empty()) {
      int s = free_slots.back();
      free_slots.pop_back();
      return s;
    }
    throw std::runtime_error("S3FifoPool exhausted (all slots inflight)");
  }

  void read_record_into(int fd, const Record& rec, uint8_t* dst) {
    size_t done = 0;
    while (done < static_cast<size_t>(rec.length)) {
      errno = 0;
      ssize_t got = read_fn(
          fd,
          dst + done,
          static_cast<size_t>(rec.length) - done,
          rec.offset + static_cast<int64_t>(done));
      if (got > 0) {
        done += static_cast<size_t>(got);
      } else if (got < 0 && errno == EINTR) {
        continue;
      } else {
        throw std::runtime_error("S3FifoPool read failed: " + rec.shard);
      }
    }
  }
};

S3FifoPool::S3FifoPool(int num_slots, int64_t record_bytes, Resolver resolver,
                       bool nocache, ReadFn read_fn)
    : impl_(std::make_unique<Impl>(num_slots, record_bytes, std::move(resolver),
                                   nocache, std::move(read_fn))) {}

S3FifoPool::~S3FifoPool() = default;
S3FifoPool::S3FifoPool(S3FifoPool&&) noexcept = default;
S3FifoPool& S3FifoPool::operator=(S3FifoPool&&) noexcept = default;

int S3FifoPool::acquire(int layer, int expert) {
  Impl& s = *impl_;
  const int64_t key = encode_key(layer, expert);

  std::promise<int> prom;
  std::shared_future<int> fut;
  int my_slot = -1;
  Record rec;

  {
    std::lock_guard<std::mutex> lk(s.mu);

    auto ii = s.inflight.find(key);
    if (ii != s.inflight.end()) {
      fut = ii->second->future;
      ++s.coalesced;
    } else {
      auto it = s.slot_of.find(key);
      if (it != s.slot_of.end()) {
        int slot = it->second;
        auto& meta = s.slots[static_cast<size_t>(slot)];
        meta.freq = static_cast<uint8_t>(std::min<int>(meta.freq + 1, 3));
        ++s.hits;
        return slot;
      }

      rec = s.resolver(layer, expert);
      if (rec.length != s.record_bytes) {
        throw std::runtime_error("S3FifoPool record length mismatch");
      }

      my_slot = s.allocate_slot_locked();
      auto& meta = s.slots[static_cast<size_t>(my_slot)];
      meta.key = key;
      meta.freq = 0;
      meta.inflight = true;

      const bool in_ghost = (s.ghost_set.erase(key) > 0);
      if (in_ghost) {
        meta.queue = Impl::QueueKind::Main;
        s.main_q.push_back(my_slot);
      } else {
        meta.queue = Impl::QueueKind::Small;
        s.small_q.push_back(my_slot);
      }

      s.slot_of[key] = my_slot;
      ++s.misses;

      fut = prom.get_future().share();
      auto inf = std::make_shared<Impl::InFlight>();
      inf->future = fut;
      s.inflight[key] = std::move(inf);
    }
  }

  if (my_slot < 0) {
    int rc = fut.get();
    if (rc != 0) {
      throw std::runtime_error("S3FifoPool coalesced fill failed");
    }
    std::lock_guard<std::mutex> lk(s.mu);
    auto it = s.slot_of.find(key);
    if (it == s.slot_of.end()) {
      throw std::runtime_error("S3FifoPool coalesced slot missing");
    }
    auto& meta = s.slots[static_cast<size_t>(it->second)];
    meta.freq = static_cast<uint8_t>(std::min<int>(meta.freq + 1, 3));
    return it->second;
  }

  int rc = 0;
  try {
    int fd = s.get_fd(rec.shard, s.nocache);
    s.read_record_into(fd, rec, s.buf + static_cast<size_t>(my_slot) * s.record_bytes);
  } catch (...) {
    rc = -1;
  }

  {
    std::lock_guard<std::mutex> lk(s.mu);
    auto& meta = s.slots[static_cast<size_t>(my_slot)];
    meta.inflight = false;
    if (rc == 0) {
      ++s.physical_reads;
      s.physical_bytes += static_cast<uint64_t>(rec.length);
    } else {
      auto it = s.slot_of.find(key);
      if (it != s.slot_of.end() && it->second == my_slot) {
        s.slot_of.erase(it);
      }
      meta.key = -1;
      meta.freq = 0;
      meta.queue = Impl::QueueKind::None;
      s.free_slots.push_back(my_slot);
    }
    s.inflight.erase(key);
  }

  prom.set_value(rc);
  if (rc != 0) {
    throw std::runtime_error("S3FifoPool fill failed for shard: " + rec.shard);
  }
  return my_slot;
}

int S3FifoPool::slot_for(int layer, int expert) const {
  Impl& s = *impl_;
  std::lock_guard<std::mutex> lk(s.mu);
  auto it = s.slot_of.find(encode_key(layer, expert));
  return it == s.slot_of.end() ? -1 : it->second;
}

uint8_t* S3FifoPool::slot_data(int slot) {
  return impl_->buf + static_cast<size_t>(slot) * static_cast<size_t>(impl_->record_bytes);
}

const uint8_t* S3FifoPool::slot_data(int slot) const {
  return impl_->buf + static_cast<size_t>(slot) * static_cast<size_t>(impl_->record_bytes);
}

void S3FifoPool::trim() {
  Impl& s = *impl_;
  std::lock_guard<std::mutex> lk(s.mu);
  s.slot_of.clear();
  s.small_q.clear();
  s.main_q.clear();
  s.ghost_q.clear();
  s.ghost_set.clear();
  s.free_slots.clear();
  for (int i = s.num_slots - 1; i >= 0; --i) {
    s.slots[static_cast<size_t>(i)] = Impl::SlotMeta{};
    s.free_slots.push_back(i);
  }
  if (s.buf != nullptr && s.buf_bytes > 0) {
#ifdef MADV_FREE
    ::madvise(s.buf, s.buf_bytes, MADV_FREE);
#elif defined(MADV_DONTNEED)
    ::madvise(s.buf, s.buf_bytes, MADV_DONTNEED);
#endif
  }
}

S3FifoStats S3FifoPool::stats() const {
  Impl& s = *impl_;
  std::lock_guard<std::mutex> lk(s.mu);
  S3FifoStats out;
  out.hits = s.hits;
  out.misses = s.misses;
  out.coalesced_reads = s.coalesced;
  out.physical_reads = s.physical_reads;
  out.physical_bytes_read = s.physical_bytes;
  out.evictions = s.evictions;
  out.resident_slots = static_cast<int>(s.slot_of.size());
  out.total_slots = s.num_slots;
  out.resident_bytes = static_cast<uint64_t>(out.resident_slots) *
                       static_cast<uint64_t>(s.record_bytes);
  out.nocache_enabled = s.nocache;
  return out;
}

}  // namespace veystrix_render
