#ifndef INCLUDE_CPU_REF_H_
#define INCLUDE_CPU_REF_H_

#include <cstdint>
#include <vector>

std::vector<uint8_t> CpuPipeline(const uint8_t* rgb, int width, int height);

#endif  // INCLUDE_CPU_REF_H_
