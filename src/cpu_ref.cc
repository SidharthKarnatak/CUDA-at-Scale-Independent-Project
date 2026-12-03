#include "cpu_ref.h"

#include <algorithm>
#include <cstdlib>

namespace {

int Clamp(int v, int lo, int hi) { return std::max(lo, std::min(v, hi)); }

}  // namespace

std::vector<uint8_t> CpuPipeline(const uint8_t* rgb, int width, int height) {
  std::vector<uint8_t> gray(width * height), blur(width * height),
      edge(width * height);
  for (int i = 0; i < width * height; ++i) {
    gray[i] = static_cast<uint8_t>(0.299f * rgb[3 * i] +
                                   0.587f * rgb[3 * i + 1] +
                                   0.114f * rgb[3 * i + 2] + 0.5f);
  }
  const int k[5] = {1, 4, 6, 4, 1};
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int sum = 0;
      for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
          int xx = Clamp(x + dx, 0, width - 1);
          int yy = Clamp(y + dy, 0, height - 1);
          sum += k[dy + 2] * k[dx + 2] * gray[yy * width + xx];
        }
      }
      blur[y * width + x] = static_cast<uint8_t>(sum / 256);
    }
  }
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int xm = Clamp(x - 1, 0, width - 1), xp = Clamp(x + 1, 0, width - 1);
      int ym = Clamp(y - 1, 0, height - 1), yp = Clamp(y + 1, 0, height - 1);
      int gx = (blur[ym * width + xp] + 2 * blur[y * width + xp] +
                blur[yp * width + xp]) -
               (blur[ym * width + xm] + 2 * blur[y * width + xm] +
                blur[yp * width + xm]);
      int gy = (blur[yp * width + xm] + 2 * blur[yp * width + x] +
                blur[yp * width + xp]) -
               (blur[ym * width + xm] + 2 * blur[ym * width + x] +
                blur[ym * width + xp]);
      edge[y * width + x] =
          static_cast<uint8_t>(std::min(std::abs(gx) + std::abs(gy), 255));
    }
  }
  return edge;
}
