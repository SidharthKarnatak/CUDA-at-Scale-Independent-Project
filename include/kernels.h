#ifndef INCLUDE_KERNELS_H_
#define INCLUDE_KERNELS_H_

void LaunchGrayscale(const unsigned char* rgb, unsigned char* gray,
                     int gray_step, int width, int height);

void LaunchSobel(const unsigned char* src, int src_step, unsigned char* dst,
                 int dst_step, int width, int height);
void LaunchGaussian(const unsigned char* src, int src_step,
                    unsigned char* dst, int dst_step, int width,
                    int height);

#endif  // INCLUDE_KERNELS_H_
