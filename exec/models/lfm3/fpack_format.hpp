#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace forge::fpack {

inline constexpr std::array<char, 8> kMagic = {'F', 'O', 'R', 'G', 'E', 'P', 'K', '1'};
inline constexpr uint32_t kVersion = 1u;

inline constexpr uint64_t kSlabBytes = 64ull << 20;
inline constexpr uint64_t kSubAlign = 256ull;
inline constexpr uint64_t kSectorAlign = 4096ull;
inline constexpr uint64_t kIoChunkBytes = 4ull << 20;

inline constexpr uint32_t kFlagSlab64M = 1u << 0;
inline constexpr uint32_t kFlagSector4K = 1u << 1;
inline constexpr uint32_t kFlagMixedQuant = 1u << 2;
inline constexpr uint32_t kFlagZeroCopyMmap = 1u << 3;
inline constexpr uint32_t kFlagMetadataOnly = 1u << 4;
inline constexpr uint32_t kFlagTier2Ram = 1u << 5;
inline constexpr uint32_t kFlagTier3Nvme = 1u << 6;

inline constexpr int32_t kBusTier2Ram = -2;
inline constexpr int32_t kBusTier3Nvme = -3;
inline constexpr int32_t kBusMmapTables = -4;

struct Header {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    int32_t target_bus;
    uint32_t slab_count;
    uint64_t json_meta_offset;
    uint64_t json_meta_bytes;
    uint64_t data_offset;
    uint64_t payload_bytes;
    uint32_t header_crc32;
    uint32_t json_crc32;
};

static_assert(sizeof(Header) == 64, "Header must be 64 bytes");

enum class VerifyStatus : uint8_t {
    Ok = 0,
    BadMagic,
    BadVersion,
    BadJsonOffset,
    BadSectorAlign,
    BadHeaderCrc,
    BadJsonCrc,
    TruncatedFile,
};

inline constexpr uint64_t align_up(uint64_t value, uint64_t alignment) noexcept {
    return alignment == 0 ? value : ((value + alignment - 1ull) / alignment) * alignment;
}

inline uint32_t crc32_ieee(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(bytes[i]);
        for (int bit = 0; bit < 8; ++bit) {
            const uint32_t mask = static_cast<uint32_t>(-(static_cast<int32_t>(crc & 1u)));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline VerifyStatus validate_header(const Header& h, const void* json_meta, uint64_t file_bytes) noexcept {
    if (std::memcmp(h.magic, kMagic.data(), kMagic.size()) != 0) return VerifyStatus::BadMagic;
    if (h.version != kVersion) return VerifyStatus::BadVersion;
    if (h.json_meta_offset != sizeof(Header)) return VerifyStatus::BadJsonOffset;
    if ((h.data_offset % kSectorAlign) != 0ull) return VerifyStatus::BadSectorAlign;
    if (h.data_offset < align_up(h.json_meta_offset + h.json_meta_bytes, kSectorAlign)) return VerifyStatus::BadSectorAlign;
    if ((h.payload_bytes % kSectorAlign) != 0ull) return VerifyStatus::BadSectorAlign;
    const uint32_t got_hdr_crc = crc32_ieee(&h, 56);
    if (got_hdr_crc != h.header_crc32) return VerifyStatus::BadHeaderCrc;
    if (json_meta != nullptr) {
        const uint32_t got_json_crc = crc32_ieee(json_meta, static_cast<size_t>(h.json_meta_bytes));
        if (got_json_crc != h.json_crc32) return VerifyStatus::BadJsonCrc;
    }
    const bool meta_only = (h.flags & kFlagMetadataOnly) != 0u;
    const uint64_t min_bytes = meta_only ? h.data_offset : (h.data_offset + h.payload_bytes);
    if (file_bytes < min_bytes) return VerifyStatus::TruncatedFile;
    return VerifyStatus::Ok;
}

inline constexpr std::string_view status_name(VerifyStatus s) noexcept {
    switch (s) {
        case VerifyStatus::Ok: return "ok";
        case VerifyStatus::BadMagic: return "bad_magic";
        case VerifyStatus::BadVersion: return "bad_version";
        case VerifyStatus::BadJsonOffset: return "bad_json_offset";
        case VerifyStatus::BadSectorAlign: return "bad_sector_align";
        case VerifyStatus::BadHeaderCrc: return "bad_header_crc";
        case VerifyStatus::BadJsonCrc: return "bad_json_crc";
        case VerifyStatus::TruncatedFile: return "truncated_file";
    }
    return "unknown";
}

}
