#include "core/io_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

bool WriteNpyFloat32(const std::string& path, const float* data, uint32_t w, uint32_t h, uint32_t c) {
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    char hdr[128];
    int n = std::snprintf(hdr, sizeof(hdr),
                          "{'descr': '<f4', 'fortran_order': False, 'shape': (%u, %u, %u), }",
                          h, w, c);
    // NPY v1.0 header must align total preamble (10 + header_len) to 64 bytes
    std::string hstr(hdr, n);
    while ((10 + hstr.size() + 1) % 64 != 0) hstr.push_back(' ');
    hstr.push_back('\n');

    uint8_t magic[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
    uint16_t hlen = (uint16_t)hstr.size();
    magic[8] = (uint8_t)(hlen & 0xFF);
    magic[9] = (uint8_t)((hlen >> 8) & 0xFF);
    f.write(reinterpret_cast<const char*>(magic), 10);
    f.write(hstr.data(), hstr.size());
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)w * h * c * sizeof(float));
    return f.good();
}

static uint32_t Crc32(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            table[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static void PutBE32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back((uint8_t)((v >> 24) & 0xFF));
    out.push_back((uint8_t)((v >> 16) & 0xFF));
    out.push_back((uint8_t)((v >> 8) & 0xFF));
    out.push_back((uint8_t)(v & 0xFF));
}

static void WriteChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* payload, size_t len) {
    PutBE32(out, (uint32_t)len);
    size_t start = out.size();
    out.insert(out.end(), type, type + 4);
    if (len > 0) out.insert(out.end(), payload, payload + len);
    uint32_t crc = Crc32(out.data() + start, 4 + len);
    PutBE32(out, crc);
}

bool WritePngRgb8(const std::string& path, const uint8_t* rgb, uint32_t w, uint32_t h) {
    // Raw filtered scanlines: filter byte 0 + 3*w bytes per row
    size_t rowBytes = 1 + (size_t)w * 3;
    std::vector<uint8_t> raw(rowBytes * h);
    for (uint32_t y = 0; y < h; ++y) {
        raw[y * rowBytes] = 0;
        std::memcpy(&raw[y * rowBytes + 1], &rgb[(size_t)y * w * 3], (size_t)w * 3);
    }
    // Uncompressed zlib stream (stored blocks <= 65535 B)
    std::vector<uint8_t> zlib;
    zlib.push_back(0x78);
    zlib.push_back(0x01);
    uint32_t a1 = 1, a2 = 0;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t chunk = std::min<size_t>(65535, raw.size() - pos);
        uint8_t bfinal = (pos + chunk >= raw.size()) ? 1 : 0;
        zlib.push_back(bfinal);
        uint16_t len16 = (uint16_t)chunk;
        uint16_t nlen16 = (uint16_t)(~len16);
        zlib.push_back((uint8_t)(len16 & 0xFF));
        zlib.push_back((uint8_t)(len16 >> 8));
        zlib.push_back((uint8_t)(nlen16 & 0xFF));
        zlib.push_back((uint8_t)(nlen16 >> 8));
        zlib.insert(zlib.end(), raw.begin() + pos, raw.begin() + pos + chunk);
        for (size_t i = 0; i < chunk; ++i) {
            a1 = (a1 + raw[pos + i]) % 65521u;
            a2 = (a2 + a1) % 65521u;
        }
        pos += chunk;
    }
    PutBE32(zlib, (a2 << 16) | a1);

    std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
    std::vector<uint8_t> ihdr;
    PutBE32(ihdr, w);
    PutBE32(ihdr, h);
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // RGB
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    WriteChunk(png, "IHDR", ihdr.data(), ihdr.size());
    WriteChunk(png, "IDAT", zlib.data(), zlib.size());
    WriteChunk(png, "IEND", nullptr, 0);

    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.write(reinterpret_cast<const char*>(png.data()), png.size());
    return f.good();
}

static inline float AcesTonemap(float x) {
    x = std::max(0.0f, x);
    return std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
}

static inline uint8_t LinearToSrgb8(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return (uint8_t)std::clamp((int)std::lround(s * 255.0f), 0, 255);
}

bool SaveHdrAsPng(const std::string& path, const float* rgba, uint32_t w, uint32_t h, float exposure) {
    std::vector<uint8_t> rgb((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        float r = rgba[i * 4 + 0];
        float g = rgba[i * 4 + 1];
        float b = rgba[i * 4 + 2];
        if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
            rgb[i * 3 + 0] = 255; rgb[i * 3 + 1] = 0; rgb[i * 3 + 2] = 255;
        } else {
            rgb[i * 3 + 0] = LinearToSrgb8(AcesTonemap(r * exposure));
            rgb[i * 3 + 1] = LinearToSrgb8(AcesTonemap(g * exposure));
            rgb[i * 3 + 2] = LinearToSrgb8(AcesTonemap(b * exposure));
        }
    }
    return WritePngRgb8(path, rgb.data(), w, h);
}

HdrStats AnalyzeHdr(const float* rgba, uint32_t w, uint32_t h) {
    HdrStats st{};
    double sum = 0.0;
    size_t n = (size_t)w * h;
    for (size_t i = 0; i < n; ++i) {
        float r = rgba[i * 4 + 0], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2];
        if (std::isnan(r) || std::isnan(g) || std::isnan(b)) { st.nanCount++; continue; }
        if (std::isinf(r) || std::isinf(g) || std::isinf(b)) { st.infCount++; continue; }
        double l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum += l;
        if (l > st.maxLum) st.maxLum = l;
    }
    st.meanLum = (n > 0) ? (sum / double(n)) : 0.0;
    return st;
}
