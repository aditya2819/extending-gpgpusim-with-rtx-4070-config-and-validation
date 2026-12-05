// Compact throughput kernels for calibrating the simulator against the GPU.
// Sized so NVBit tracing takes seconds (Accel-Sim's own *_bw benchmarks take far longer to trace).
// Each kernel fills the GPU (36 SMs); compare total kernel cycles (ncu gpc__cycles_elapsed vs gpu_sim_cycle).
//
// Kernels, in launch order:
//   write_buf   A: 64 MB stores            DRAM write bandwidth (first touch)
//   write_buf   B: 64 MB stores            evicts A from L2
//   read_buf    A: 64 MB L1-bypass loads   DRAM read bandwidth
//   read_buf    C:  8 MB (warm-up)         brings C into L2
//   read_buf    C:  8 MB                   L2 read bandwidth
//   smem_read   shared-memory load bandwidth
//   fma         FP32 FMA throughput (8 independent chains per thread)
//
//   nvcc -O3 -arch=sm_89 -o bw bw.cu
#include <cstdio>

#define BLOCKS (36 * 4)
#define THREADS 256

__global__ void write_buf(float4 *b, unsigned n) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    b[i] = make_float4(i, i, i, i);
}

__global__ void read_buf(const float4 *b, unsigned n, float *out) {
  float s = 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float4 v = __ldcg(b + i);
    s += v.x + v.y + v.z + v.w;
  }
  if (s == 123.f) *out = s;  // keeps the loads alive, practically never stores
}

__global__ void smem_read(float *out) {
  __shared__ float4 s[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = make_float4(i, i, i, i);
  __syncthreads();
  float4 a = make_float4(0, 0, 0, 0);
  for (int k = 0; k < 64; k++) {
    float4 v = s[(threadIdx.x + k * 33) & 1023];
    a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
  }
  if (a.x + a.y + a.z + a.w == 123.f) *out = a.x;
}

__global__ void fma(float *out, float m) {
  float r[8];
  for (int j = 0; j < 8; j++) r[j] = threadIdx.x + j;
  for (int k = 0; k < 64; k++)
#pragma unroll
    for (int j = 0; j < 8; j++) r[j] = fmaf(r[j], m, 1.0f);
  float s = 0;
  for (int j = 0; j < 8; j++) s += r[j];
  if (s == 123.f) *out = s;
}

int main() {
  const unsigned big = (64u << 20) / 16, l2 = (8u << 20) / 16;
  float4 *A, *B, *C; float *out;
  cudaMalloc(&A, big * 16); cudaMalloc(&B, big * 16); cudaMalloc(&C, l2 * 16); cudaMalloc(&out, 64);
  write_buf<<<BLOCKS, THREADS>>>(A, big);
  write_buf<<<BLOCKS, THREADS>>>(B, big);
  read_buf<<<BLOCKS, THREADS>>>(A, big, out);
  read_buf<<<BLOCKS, THREADS>>>(C, l2, out);
  read_buf<<<BLOCKS, THREADS>>>(C, l2, out);
  smem_read<<<BLOCKS, THREADS>>>(out);
  fma<<<BLOCKS, THREADS>>>(out, 0.999f);
  cudaError_t e = cudaDeviceSynchronize();
  printf("bw done: %s\n", cudaGetErrorString(e));
  return e != cudaSuccess;
}
