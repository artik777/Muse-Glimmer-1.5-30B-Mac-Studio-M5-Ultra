// Zero-copy mmap multi-shard safetensors reader for Muse-Glimmer-1.5-30B
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace mg {

struct TensorInfo {
    std::string name;
    std::string dtype;       // "BF16", "F32", "U8", etc.
    std::vector<int64_t> shape;
    uint64_t data_offset;    // byte offset from start of shard file (already includes 8 + header_len)
    uint64_t byte_length;
    int shard_idx;
    const uint8_t* ptr;      // direct mmap pointer (page-aligned shard + data_offset)
};

struct MappedShard {
    std::string path;
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;

    ~MappedShard() {
        if (base && base != MAP_FAILED) munmap(base, file_size);
        if (fd >= 0) close(fd);
    }
    MappedShard() = default;
    MappedShard(const MappedShard&) = delete;
    MappedShard& operator=(const MappedShard&) = delete;
    MappedShard(MappedShard&& o) noexcept : path(std::move(o.path)), fd(o.fd), base(o.base), file_size(o.file_size) {
        o.fd = -1; o.base = nullptr; o.file_size = 0;
    }
};

// Minimal, fast JSON tokenizer specifically for safetensors headers & index.json
class MiniJson {
public:
    const char* p;
    const char* end;
    MiniJson(const char* s, size_t n) : p(s), end(s + n) {}

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
    }
    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }
    std::string parse_string() {
        skip_ws();
        if (p >= end || *p != '"') throw std::runtime_error("JSON: expected '\"'");
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
            } else {
                out.push_back(*p);
            }
            ++p;
        }
        if (p >= end) throw std::runtime_error("JSON: unterminated string");
        ++p;
        return out;
    }
    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') { v = v * 10 + (*p - '0'); ++p; }
        return neg ? -v : v;
    }
    void skip_value() {
        skip_ws();
        if (p >= end) return;
        if (*p == '"') { (void)parse_string(); return; }
        if (*p == '{') {
            ++p;
            if (consume('}')) return;
            while (p < end) {
                (void)parse_string();
                consume(':');
                skip_value();
                if (consume('}')) return;
                consume(',');
            }
            return;
        }
        if (*p == '[') {
            ++p;
            if (consume(']')) return;
            while (p < end) {
                skip_value();
                if (consume(']')) return;
                consume(',');
            }
            return;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    }
};

class SafetensorsStore {
public:
    std::vector<MappedShard> shards;
    std::unordered_map<std::string, TensorInfo> tensors;

    void load_dir(const std::string& dir) {
        std::string idx_path = dir + "/model.safetensors.index.json";
        std::ifstream ifs(idx_path);
        std::vector<std::string> shard_files;
        if (ifs.good()) {
            std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            // Collect unique shard filenames from weight_map
            MiniJson j(content.data(), content.size());
            std::unordered_map<std::string, bool> seen;
            j.consume('{');
            while (!j.consume('}')) {
                std::string k = j.parse_string();
                j.consume(':');
                if (k == "weight_map") {
                    j.consume('{');
                    while (!j.consume('}')) {
                        std::string tname = j.parse_string();
                        j.consume(':');
                        std::string fname = j.parse_string();
                        if (!seen[fname]) {
                            seen[fname] = true;
                            shard_files.push_back(dir + "/" + fname);
                        }
                        j.consume(',');
                    }
                } else {
                    j.skip_value();
                }
                j.consume(',');
            }
        } else {
            // Single-file model.safetensors (e.g. DFlash-2 assistant)
            shard_files.push_back(dir + "/model.safetensors");
        }

        for (const auto& spath : shard_files) {
            load_shard(spath);
        }
    }

    void load_shard(const std::string& path) {
        MappedShard ms;
        ms.path = path;
        ms.fd = open(path.c_str(), O_RDONLY);
        if (ms.fd < 0) throw std::runtime_error("Cannot open shard: " + path);
        struct stat st{};
        if (fstat(ms.fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        ms.file_size = (size_t)st.st_size;
        ms.base = (uint8_t*)mmap(nullptr, ms.file_size, PROT_READ, MAP_PRIVATE, ms.fd, 0);
        if (ms.base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        // Advise sequential/willneed? Let OS page fault or Metal wrap zero-copy!

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, ms.base, 8);
        if (8 + hdr_len > ms.file_size) throw std::runtime_error("Invalid safetensors header len");

        int shard_idx = (int)shards.size();
        const uint64_t data_base = 8 + hdr_len;
        const uint8_t* base_ptr = ms.base;

        MiniJson j((const char*)(base_ptr + 8), (size_t)hdr_len);
        j.consume('{');
        while (!j.consume('}')) {
            std::string name = j.parse_string();
            j.consume(':');
            if (name == "__metadata__") {
                j.skip_value();
            } else {
                TensorInfo ti{};
                ti.name = name;
                ti.shard_idx = shard_idx;
                uint64_t off0 = 0, off1 = 0;
                j.consume('{');
                while (!j.consume('}')) {
                    std::string f = j.parse_string();
                    j.consume(':');
                    if (f == "dtype") {
                        ti.dtype = j.parse_string();
                    } else if (f == "shape") {
                        j.consume('[');
                        while (!j.consume(']')) {
                            ti.shape.push_back(j.parse_int());
                            j.consume(',');
                        }
                    } else if (f == "data_offsets") {
                        j.consume('[');
                        off0 = (uint64_t)j.parse_int();
                        j.consume(',');
                        off1 = (uint64_t)j.parse_int();
                        j.consume(']');
                    } else {
                        j.skip_value();
                    }
                    j.consume(',');
                }
                ti.data_offset = data_base + off0;
                ti.byte_length = off1 - off0;
                ti.ptr = base_ptr + ti.data_offset;
                tensors.emplace(ti.name, std::move(ti));
            }
            j.consume(',');
        }
        shards.push_back(std::move(ms));
    }

    const TensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
};

} // namespace mg
