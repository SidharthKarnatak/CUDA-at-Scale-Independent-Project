#include <npp.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "cpu_ref.h"
#include "kernels.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                          \
  do {                                                            \
    cudaError_t err_ = (call);                                    \
    if (err_ != cudaSuccess) {                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",            \
                   cudaGetErrorString(err_), __FILE__, __LINE__); \
      std::exit(1);                                               \
    }                                                             \
  } while (0)

#define NPP_CHECK(call)                                                \
  do {                                                                 \
    NppStatus st_ = (call);                                            \
    if (st_ != NPP_SUCCESS) {                                          \
      std::fprintf(stderr, "NPP error %d at %s:%d\n", st_, __FILE__,   \
                   __LINE__);                                          \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

bool IsImage(const fs::path& p) {
  std::string e = p.extension().string();
  return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp";
}

void Usage(const char* prog) {
  std::fprintf(stderr,
               "Usage: %s --input_dir DIR --output_dir DIR "
               "[--max_images N] [--benchmark]\n",
               prog);
}

// Grayscale -> Gaussian -> Sobel on the GPU; returns the edge map.
std::vector<uint8_t> GpuPipeline(const uint8_t* rgb, int w, int h) {
  uint8_t* d_rgb;
  CUDA_CHECK(cudaMalloc(&d_rgb, w * h * 3));
  CUDA_CHECK(cudaMemcpy(d_rgb, rgb, w * h * 3, cudaMemcpyHostToDevice));

  int step;
  Npp8u* d_gray = nppiMalloc_8u_C1(w, h, &step);
  Npp8u* d_blur = nppiMalloc_8u_C1(w, h, &step);
  Npp8u* d_edge = nppiMalloc_8u_C1(w, h, &step);

  LaunchGrayscale(d_rgb, d_gray, step, w, h);
  LaunchGaussian(d_gray, step, d_blur, step, w, h);
  LaunchSobel(d_blur, step, d_edge, step, w, h);

  std::vector<uint8_t> out(w * h);
  CUDA_CHECK(cudaMemcpy2D(out.data(), w, d_edge, step, w, h,
                          cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaGetLastError());

  nppiFree(d_gray);
  nppiFree(d_blur);
  nppiFree(d_edge);
  CUDA_CHECK(cudaFree(d_rgb));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string in_dir, out_dir;
  int max_images = 0;
  bool benchmark = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--input_dir") && i + 1 < argc) {
      in_dir = argv[++i];
    } else if (!std::strcmp(argv[i], "--output_dir") && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (!std::strcmp(argv[i], "--max_images") && i + 1 < argc) {
      max_images = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--benchmark")) {
      benchmark = true;
    } else {
      Usage(argv[0]);
      return 1;
    }
  }
  if (in_dir.empty() || out_dir.empty()) {
    Usage(argv[0]);
    return 1;
  }

  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(in_dir)) {
    if (e.is_regular_file() && IsImage(e.path())) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  if (max_images > 0 && static_cast<int>(files.size()) > max_images) {
    files.resize(max_images);
  }
  fs::create_directories(out_dir);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s\n", prop.name);
  CUDA_CHECK(cudaFree(0));

  double gpu_total = 0, cpu_total = 0;
  int count = 0;
  for (const auto& f : files) {
    int w, h, c;
    uint8_t* rgb = stbi_load(f.string().c_str(), &w, &h, &c, 3);
    if (!rgb) continue;

    auto t0 = Clock::now();
    std::vector<uint8_t> edge = GpuPipeline(rgb, w, h);
    double gpu_ms = Ms(t0, Clock::now());
    gpu_total += gpu_ms;

    double cpu_ms = 0;
    if (benchmark) {
      auto c0 = Clock::now();
      CpuPipeline(rgb, w, h);
      cpu_ms = Ms(c0, Clock::now());
      cpu_total += cpu_ms;
    }

    fs::path out = fs::path(out_dir) / (f.stem().string() + "_edges.png");
    stbi_write_png(out.string().c_str(), w, h, 1, edge.data(), w);
    stbi_image_free(rgb);
    ++count;
    std::printf("[%d/%zu] %s %dx%d gpu=%.2f ms cpu=%.2f ms\n", count,
                files.size(), f.filename().string().c_str(), w, h, gpu_ms,
                cpu_ms);
  }

  std::printf("Processed %d images in one execution\n", count);
  std::printf("GPU total: %.2f ms\n", gpu_total);
  if (benchmark && gpu_total > 0) {
    std::printf("CPU total: %.2f ms\nSpeedup: %.2fx\n", cpu_total,
                cpu_total / gpu_total);
  }
  return count > 0 ? 0 : 1;
}
