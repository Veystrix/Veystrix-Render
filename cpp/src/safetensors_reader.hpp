#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mx = mlx::core;

namespace veystrix_render {

struct SafetensorMeta {
  std::string dtype;
  std::vector<int> shape;
  uint64_t data_start = 0;
  uint64_t data_end = 0;
};

class SafetensorsShard {
 public:
  explicit SafetensorsShard(const std::string& path);

  bool contains(const std::string& name) const;
  const SafetensorMeta& meta(const std::string& name) const;
  std::vector<std::string> keys() const;

  // Load tensor from shard via pread into an MLX array.
  mx::array load_tensor(const std::string& name) const;

 private:
  std::string path_;
  uint64_t header_end_ = 0;
  std::unordered_map<std::string, SafetensorMeta> index_;
};

}  // namespace veystrix_render
