// Bounded-width batched positioned reads for SSD expert streaming.
// Hard rule: never exceed 4 I/O threads on 16 GB Apple Silicon.
#include <dispatch/dispatch.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <unistd.h>

typedef struct {
  int32_t fd;
  int32_t pad;
  int64_t offset;
  int64_t length;
  uint64_t dst;
} vr_io_read_t;

int vr_batch_pread(const vr_io_read_t* reads, int32_t count, int32_t width) {
  if (count <= 0) {
    return 0;
  }
  if (width < 1) {
    width = 1;
  }
  if (width > 4) {
    width = 4;  // Hard cap: <= 4 I/O threads.
  }
  if (width > count) {
    width = count;
  }

  __block atomic_int next = 0;
  __block atomic_int errors = 0;
  dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  dispatch_apply((size_t)width, queue, ^(size_t lane) {
    (void)lane;
    for (;;) {
      int index = atomic_fetch_add(&next, 1);
      if (index >= count) {
        break;
      }
      const vr_io_read_t* read = &reads[index];
      char* dst = (char*)(uintptr_t)read->dst;
      int64_t done = 0;
      while (done < read->length) {
        ssize_t got = pread(
            read->fd,
            dst + done,
            (size_t)(read->length - done),
            (off_t)(read->offset + done));
        if (got > 0) {
          done += got;
        } else if (got < 0 && errno == EINTR) {
          continue;
        } else {
          atomic_fetch_add(&errors, 1);
          break;
        }
      }
    }
  });

  return atomic_load(&errors);
}
