#include "fatbin.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace pxvk::fatbin {
namespace {

constexpr std::uint32_t kMagic = 0xBA55ED50u;
// Entry header versions: 0x101 (CUDA 5+), 0x100 (CUDA 4.x; longer headers
// that append the source file name, and no compression).
constexpr std::uint16_t kFileVersion = 0x101;
constexpr std::uint16_t kFileVersionCuda4 = 0x100;
constexpr std::uint16_t kKindPtx = 1;
constexpr std::uint64_t kFlagLz4 = 0x2000;
// CUDA 5.5 compresses PTX with zlib.
constexpr std::uint64_t kFlagZlib = 0x1000;
constexpr std::uint64_t kFlagZstd = 0x8000;
constexpr std::size_t kMaxBytes = 64u * 1024u * 1024u;

#pragma pack(push, 1)
struct Header {
    std::uint32_t magic;
    std::uint16_t version;
    std::uint16_t header_size;
    std::uint64_t files_size;
};
struct FileHeader {
    std::uint16_t kind;
    std::uint16_t version;
    std::uint32_t header_size;
    std::uint32_t payload_size;
    std::uint32_t unknown0;
    std::uint32_t compressed_size;
    std::uint32_t unknown1;
    std::uint32_t unknown2;
    std::uint32_t sm_version;
    std::uint32_t bit_width;
    std::uint32_t unknown3;
    std::uint64_t flags;
    std::uint64_t unknown5;
    std::uint64_t uncompressed_size;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 16, "fatbin header layout");
static_assert(sizeof(FileHeader) == 64, "fatbin file header layout");

// A zlib stream (RFC 1950, 1951); the checksum is not verified.
std::string zlib_stream(const unsigned char *src, std::size_t size, std::size_t expected)
{
    const auto fail = [] { throw std::runtime_error("invalid zlib PTX"); };
    std::size_t pos = 2;
    std::uint32_t hold = 0;
    int held = 0;
    if (size < 2 || (src[0] & 0x0f) != 8 || (src[1] & 0x20) || (src[0] * 256 + src[1]) % 31) fail();
    const auto bits = [&](int n) {
        while (held < n) {
            if (pos >= size) fail();
            hold |= std::uint32_t(src[pos++]) << held;
            held += 8;
        }
        const std::uint32_t value = hold & ((1u << n) - 1u);
        hold >>= n;
        held -= n;
        return value;
    };
    // Canonical Huffman: codes per length, and the symbols in code order.
    struct Huffman {
        int count[16] = {};
        int symbol[320] = {};
    };
    const auto build = [](const int *lengths, int n) {
        Huffman h;
        for (int i = 0; i < n; ++i) ++h.count[lengths[i]];
        int offset[16] = {};
        for (int len = 1; len < 15; ++len) offset[len + 1] = offset[len] + h.count[len];
        for (int i = 0; i < n; ++i)
            if (lengths[i]) h.symbol[offset[lengths[i]]++] = i;
        return h;
    };
    const auto decode = [&](const Huffman &h) {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len <= 15; ++len) {
            code |= static_cast<int>(bits(1));
            if (code >= first && code - first < h.count[len]) return h.symbol[index + code - first];
            index += h.count[len];
            first = (first + h.count[len]) << 1;
            code <<= 1;
        }
        fail();
        return 0;
    };
    static const int length_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
                                        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const int length_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const int distance_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
                                          769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const int distance_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    static const int order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

    std::string out;
    out.reserve(expected);
    bool last = false;
    while (!last) {
        last = bits(1) != 0;
        const std::uint32_t type = bits(2);
        if (type == 0) { // stored
            hold = 0;
            held = 0;
            const std::uint32_t n = bits(16);
            if ((bits(16) ^ n) != 0xffffu || n > size - pos || out.size() + n > expected) fail();
            out.append(reinterpret_cast<const char *>(src + pos), n);
            pos += n;
            continue;
        }
        if (type == 3) fail();
        int lengths[320] = {};
        int literals = 288, distances = 30;
        if (type == 1) { // fixed codes
            for (int i = 0; i < 288; ++i) lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            for (int i = 0; i < 30; ++i) lengths[288 + i] = 5;
        } else {
            literals = 257 + static_cast<int>(bits(5));
            distances = 1 + static_cast<int>(bits(5));
            const int codes = 4 + static_cast<int>(bits(4));
            int code_lengths[19] = {};
            for (int i = 0; i < codes; ++i) code_lengths[order[i]] = static_cast<int>(bits(3));
            const Huffman lengths_code = build(code_lengths, 19);
            for (int i = 0; i < literals + distances;) {
                const int symbol = decode(lengths_code);
                int value = 0, repeat = 1;
                if (symbol < 16) value = symbol;
                else if (symbol == 16) {
                    if (i == 0) fail();
                    value = lengths[i - 1];
                    repeat = 3 + static_cast<int>(bits(2));
                } else repeat = symbol == 17 ? 3 + static_cast<int>(bits(3)) : 11 + static_cast<int>(bits(7));
                if (i + repeat > literals + distances) fail();
                while (repeat--) lengths[i++] = value;
            }
        }
        const Huffman literal = build(lengths, literals), distance = build(lengths + literals, distances);
        for (;;) {
            int symbol = decode(literal);
            if (symbol == 256) break;
            if (symbol < 256) {
                if (out.size() >= expected) fail();
                out.push_back(static_cast<char>(symbol));
                continue;
            }
            symbol -= 257;
            if (symbol >= 29) fail();
            const std::size_t length = length_base[symbol] + bits(length_extra[symbol]);
            const int code = decode(distance);
            if (code >= 30) fail();
            const std::size_t back = distance_base[code] + bits(distance_extra[code]);
            if (back > out.size() || out.size() + length > expected) fail();
            for (std::size_t i = 0; i < length; ++i) out.push_back(out[out.size() - back]);
        }
    }
    if (out.size() != expected) fail();
    return out;
}

std::string lz4_block(const unsigned char *src, std::size_t size, std::size_t expected)
{
    std::string out;
    out.reserve(expected);
    std::size_t pos = 0;
    auto length = [&](std::size_t base) {
        if (base != 15) return base;
        unsigned char extension = 255;
        while (extension == 255) {
            if (pos >= size) throw std::runtime_error("truncated LZ4 length");
            extension = src[pos++];
            base += extension;
            if (base > expected) throw std::runtime_error("invalid LZ4 length");
        }
        return base;
    };
    while (pos < size) {
        const unsigned char token = src[pos++];
        const std::size_t literals = length(token >> 4);
        if (pos + literals > size || out.size() + literals > expected)
            throw std::runtime_error("invalid LZ4 literal run");
        out.append(reinterpret_cast<const char *>(src + pos), literals);
        pos += literals;
        if (pos == size) break;
        if (pos + 2 > size) throw std::runtime_error("truncated LZ4 match offset");
        const std::size_t offset = src[pos] | (src[pos + 1] << 8);
        pos += 2;
        if (offset == 0 || offset > out.size()) throw std::runtime_error("invalid LZ4 match offset");
        const std::size_t match = length(token & 15u) + 4;
        if (out.size() + match > expected) throw std::runtime_error("invalid LZ4 match length");
        for (std::size_t i = 0; i < match; ++i) out.push_back(out[out.size() - offset]);
    }
    if (out.size() != expected) throw std::runtime_error("LZ4 size mismatch");
    return out;
}

} // namespace

std::size_t container_size(const void *data)
{
    Header header;
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != kMagic || header.version != 1 || header.header_size < sizeof(Header) ||
        header.files_size > kMaxBytes)
        return 0;
    return header.header_size + static_cast<std::size_t>(header.files_size);
}

std::vector<PtxPayload> extract_ptx(const void *data, std::size_t size)
{
    const auto *bytes = static_cast<const unsigned char *>(data);
    if (size < sizeof(Header)) throw std::runtime_error("truncated fatbin header");
    const std::size_t total = container_size(data);
    if (total == 0 || total > size) throw std::runtime_error("invalid fatbin header");
    Header header;
    std::memcpy(&header, bytes, sizeof(header));
    std::vector<PtxPayload> out;
    // Header fields are untrusted 32-bit values and size_t is 32 bits in the
    // x86 runtime: do the bounds arithmetic in 64 bits so it cannot wrap.
    std::uint64_t offset = header.header_size;
    while (offset + sizeof(FileHeader) <= total) {
        FileHeader file;
        std::memcpy(&file, bytes + offset, sizeof(file));
        const bool cuda4 = file.version == kFileVersionCuda4;
        if (cuda4) file.compressed_size = 0, file.flags = 0;
        const std::uint64_t stored = std::max<std::uint64_t>(file.payload_size, file.compressed_size);
        const std::uint64_t payload = offset + file.header_size;
        if ((file.version != kFileVersion && !cuda4) || file.header_size < sizeof(FileHeader) ||
            payload + stored > total)
            throw std::runtime_error("invalid fatbin file header");
        if (file.kind == kKindPtx) {
            PtxPayload ptx;
            ptx.sm_version = file.sm_version;
            if (file.flags & kFlagZstd) throw std::runtime_error("Zstd-compressed PTX is unsupported");
            if (file.flags & kFlagLz4) {
                if (file.uncompressed_size > kMaxBytes || file.compressed_size > stored)
                    throw std::runtime_error("invalid compressed PTX size");
                ptx.text = lz4_block(bytes + payload, static_cast<std::size_t>(file.compressed_size),
                                     static_cast<std::size_t>(file.uncompressed_size));
            } else if (file.flags & kFlagZlib) {
                if (file.uncompressed_size > kMaxBytes) throw std::runtime_error("invalid compressed PTX size");
                ptx.text = zlib_stream(bytes + payload, static_cast<std::size_t>(file.payload_size),
                                       static_cast<std::size_t>(file.uncompressed_size));
            } else {
                ptx.text.assign(reinterpret_cast<const char *>(bytes + payload),
                                static_cast<std::size_t>(file.payload_size));
            }
            while (!ptx.text.empty() && ptx.text.back() == '\0') ptx.text.pop_back();
            if (ptx.text.empty()) throw std::runtime_error("empty PTX payload");
            out.push_back(std::move(ptx));
        }
        offset = payload + stored;
    }
    return out;
}

} // namespace pxvk::fatbin
