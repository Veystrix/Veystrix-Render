#include "safetensors_reader.hpp"

#include <cctype>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace veystrix_render {

namespace {

mx::Dtype parse_dtype(const std::string& dt) {
  if (dt == "BF16") return mx::bfloat16;
  if (dt == "F16") return mx::float16;
  if (dt == "F32") return mx::float32;
  if (dt == "U32") return mx::uint32;
  if (dt == "U16") return mx::uint16;
  if (dt == "I32") return mx::int32;
  if (dt == "U8") return mx::uint8;
  throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}

void skip_ws(const std::string& s, size_t& i) {
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) {
    ++i;
  }
}

std::string parse_json_string(const std::string& s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size() || s[i] != '"') {
    throw std::runtime_error("Expected JSON string");
  }
  ++i;
  std::string out;
  while (i < s.size() && s[i] != '"') {
    if (s[i] == '\\' && i + 1 < s.size()) {
      ++i;
    }
    out.push_back(s[i++]);
  }
  if (i >= s.size() || s[i] != '"') {
    throw std::runtime_error("Unterminated JSON string");
  }
  ++i;
  return out;
}

uint64_t parse_json_uint(const std::string& s, size_t& i) {
  skip_ws(s, i);
  uint64_t val = 0;
  bool any = false;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
    any = true;
    val = val * 10 + static_cast<uint64_t>(s[i] - '0');
    ++i;
  }
  if (!any) {
    throw std::runtime_error("Expected JSON unsigned integer");
  }
  return val;
}

void skip_json_value(const std::string& s, size_t& i);

void skip_json_object_or_array(const std::string& s, size_t& i, char open_ch, char close_ch) {
  ++i;
  int depth = 1;
  while (i < s.size() && depth > 0) {
    if (s[i] == '"') {
      parse_json_string(s, i);
      continue;
    }
    if (s[i] == open_ch) ++depth;
    else if (s[i] == close_ch) --depth;
    ++i;
  }
}

void skip_json_value(const std::string& s, size_t& i) {
  skip_ws(s, i);
  if (i >= s.size()) return;
  if (s[i] == '"') {
    parse_json_string(s, i);
  } else if (s[i] == '{') {
    skip_json_object_or_array(s, i, '{', '}');
  } else if (s[i] == '[') {
    skip_json_object_or_array(s, i, '[', ']');
  } else {
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') {
      ++i;
    }
  }
}

SafetensorMeta parse_tensor_entry(const std::string& s, size_t& i) {
  SafetensorMeta meta;
  skip_ws(s, i);
  if (s[i] != '{') throw std::runtime_error("Expected tensor metadata object");
  ++i;
  while (i < s.size()) {
    skip_ws(s, i);
    if (s[i] == '}') {
      ++i;
      break;
    }
    std::string field = parse_json_string(s, i);
    skip_ws(s, i);
    if (s[i] != ':') throw std::runtime_error("Expected ':' in tensor metadata");
    ++i;
    if (field == "dtype") {
      meta.dtype = parse_json_string(s, i);
    } else if (field == "shape") {
      skip_ws(s, i);
      if (s[i] != '[') throw std::runtime_error("Expected '[' for shape");
      ++i;
      while (i < s.size()) {
        skip_ws(s, i);
        if (s[i] == ']') {
          ++i;
          break;
        }
        meta.shape.push_back(static_cast<int>(parse_json_uint(s, i)));
        skip_ws(s, i);
        if (s[i] == ',') ++i;
      }
    } else if (field == "data_offsets") {
      skip_ws(s, i);
      if (s[i] != '[') throw std::runtime_error("Expected '[' for data_offsets");
      ++i;
      meta.data_start = parse_json_uint(s, i);
      skip_ws(s, i);
      if (s[i] == ',') ++i;
      meta.data_end = parse_json_uint(s, i);
      skip_ws(s, i);
      if (s[i] == ']') ++i;
    } else {
      skip_json_value(s, i);
    }
    skip_ws(s, i);
    if (s[i] == ',') ++i;
  }
  return meta;
}

}  // namespace

SafetensorsShard::SafetensorsShard(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open safetensors shard: " + path);
  }
  uint64_t header_len = 0;
  if (::pread(fd, &header_len, sizeof(header_len), 0) != sizeof(header_len)) {
    ::close(fd);
    throw std::runtime_error("Failed to read safetensors header length: " + path);
  }
  if (header_len == 0 || header_len > (64ULL << 20)) {
    ::close(fd);
    throw std::runtime_error("Invalid safetensors header length in: " + path);
  }

  std::string header(header_len, '\0');
  size_t done = 0;
  while (done < header_len) {
    ssize_t got = ::pread(
        fd, header.data() + done, header_len - done,
        static_cast<off_t>(sizeof(header_len) + done));
    if (got <= 0) {
      ::close(fd);
      throw std::runtime_error("Failed to read safetensors header JSON: " + path);
    }
    done += static_cast<size_t>(got);
  }
  ::close(fd);

  header_end_ = sizeof(header_len) + header_len;

  size_t i = 0;
  skip_ws(header, i);
  if (i >= header.size() || header[i] != '{') {
    throw std::runtime_error("Invalid safetensors JSON root");
  }
  ++i;
  while (i < header.size()) {
    skip_ws(header, i);
    if (header[i] == '}') break;
    std::string key = parse_json_string(header, i);
    skip_ws(header, i);
    if (header[i] != ':') throw std::runtime_error("Expected ':' in safetensors root");
    ++i;
    if (key == "__metadata__") {
      skip_json_value(header, i);
    } else {
      index_.emplace(std::move(key), parse_tensor_entry(header, i));
    }
    skip_ws(header, i);
    if (header[i] == ',') ++i;
  }
}

bool SafetensorsShard::contains(const std::string& name) const {
  return index_.find(name) != index_.end();
}

const SafetensorMeta& SafetensorsShard::meta(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) {
    throw std::runtime_error("Tensor not found in safetensors shard: " + name);
  }
  return it->second;
}

std::vector<std::string> SafetensorsShard::keys() const {
  std::vector<std::string> out;
  out.reserve(index_.size());
  for (const auto& kv : index_) {
    out.push_back(kv.first);
  }
  return out;
}

mx::array SafetensorsShard::load_tensor(const std::string& name) const {
  const auto& m = meta(name);
  const size_t nbytes = static_cast<size_t>(m.data_end - m.data_start);
  std::vector<uint8_t> buf(nbytes);

  int fd = ::open(path_.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open shard for tensor read: " + path_);
  }
  size_t done = 0;
  while (done < nbytes) {
    ssize_t got = ::pread(
        fd, buf.data() + done, nbytes - done,
        static_cast<off_t>(header_end_ + m.data_start + done));
    if (got <= 0) {
      ::close(fd);
      throw std::runtime_error("Short read loading tensor " + name);
    }
    done += static_cast<size_t>(got);
  }
  ::close(fd);

  mx::Dtype dtype = parse_dtype(m.dtype);
  mx::Shape shape(m.shape.begin(), m.shape.end());
  mx::array out = mx::zeros(shape, dtype);
  mx::eval(out);
  std::memcpy(out.data<void>(), buf.data(), nbytes);
  return out;
}

}  // namespace veystrix_render
