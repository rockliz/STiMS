#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Writes a C-contiguous float32 NumPy .npy array of shape (H, W, C).
bool WriteNpyFloat32(const std::string& path, const float* data, uint32_t w, uint32_t h, uint32_t c);

// Writes a tonemapped sRGB PPM (fast, zero-dependency) or simple uncompressed PNG.
// We write valid uncompressed PNG (zlib store blocks + CRC32 + Adler32) so every viewer/Python reads it directly!
bool WritePngRgb8(const std::string& path, const uint8_t* rgb, uint32_t w, uint32_t h);

// ACES filmic tonemap + sRGB encode linear HDR RGBA32F -> RGB8 PNG.
bool SaveHdrAsPng(const std::string& path, const float* rgba, uint32_t w, uint32_t h, float exposure = 1.0f);

// Count NaN/Inf in RGBA32F buffer and return stats (mean luminance, max).
struct HdrStats {
    uint64_t nanCount = 0;
    uint64_t infCount = 0;
    double meanLum = 0.0;
    double maxLum = 0.0;
};
HdrStats AnalyzeHdr(const float* rgba, uint32_t w, uint32_t h);
