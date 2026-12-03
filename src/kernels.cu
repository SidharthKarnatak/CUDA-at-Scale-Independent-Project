#include "kernels.h"

#include <cuda_runtime.h>

namespace {

__global__ void GrayscaleKernel(const unsigned char* rgb, unsigned char* gray,
                                int gray_step, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const unsigned char* p = rgb + (y * width + x) * 3;
  gray[y * gray_step + x] =
      static_cast<unsigned char>(0.299f * p[0] + 0.587f * p[1] +
                                 0.114f * p[2] + 0.5f);
}

__device__ int Clamp(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__global__ void SobelKernel(const unsigned char* src, int src_step,
                            unsigned char* dst, int dst_step, int width,
                            int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  int xm = Clamp(x - 1, 0, width - 1), xp = Clamp(x + 1, 0, width - 1);
  int ym = Clamp(y - 1, 0, height - 1), yp = Clamp(y + 1, 0, height - 1);
  int a = src[ym * src_step + xm], b = src[ym * src_step + x],
      c = src[ym * src_step + xp];
  int d = src[y * src_step + xm], f = src[y * src_step + xp];
  int g = src[yp * src_step + xm], h = src[yp * src_step + x],
      i = src[yp * src_step + xp];
  int gx = (c + 2 * f + i) - (a + 2 * d + g);
  int gy = (g + 2 * h + i) - (a + 2 * b + c);
  int mag = abs(gx) + abs(gy);
  dst[y * dst_step + x] = static_cast<unsigned char>(mag > 255 ? 255 : mag);
}

}  // namespace

void LaunchGrayscale(const unsigned char* rgb, unsigned char* gray,
                     int gray_step, int width, int height) {
  dim3 block(16, 16);
  dim3 grid((width + 15) / 16, (height + 15) / 16);
  GrayscaleKernel<<<grid, block>>>(rgb, gray, gray_step, width, height);
}

void LaunchSobel(const unsigned char* src, int src_step, unsigned char* dst,
                 int dst_step, int width, int height) {
  dim3 block(16, 16);
  dim3 grid((width + 15) / 16, (height + 15) / 16);
  SobelKernel<<<grid, block>>>(src, src_step, dst, dst_step, width, height);
}

namespace {

__global__ void GaussianKernel(const unsigned char* src, int src_step,
                               unsigned char* dst, int dst_step, int width,
                               int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;
  const int k[5] = {1, 4, 6, 4, 1};
  int sum = 0;
  for (int dy = -2; dy <= 2; ++dy) {
    for (int dx = -2; dx <= 2; ++dx) {
      int xx = Clamp(x + dx, 0, width - 1);
      int yy = Clamp(y + dy, 0, height - 1);
      sum += k[dy + 2] * k[dx + 2] * src[yy * src_step + xx];
    }
  }
  dst[y * dst_step + x] = static_cast<unsigned char>(sum / 256);
}

}  // namespace

void LaunchGaussian(const unsigned char* src, int src_step,
                    unsigned char* dst, int dst_step, int width,
                    int height) {
  dim3 block(16, 16);
  dim3 grid((width + 15) / 16, (height + 15) / 16);
  GaussianKernel<<<grid, block>>>(src, src_step, dst, dst_step, width, height);
}
