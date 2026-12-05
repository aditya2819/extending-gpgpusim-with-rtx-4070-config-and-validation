// Clean pointer-chase latency kernels for calibrating the simulator against the GPU.
// Each timed kernel is one thread doing ITERS dependent loads, with nothing else in the kernel,
// so (kernel cycles) / ITERS is the load-to-use latency both on hardware (ncu gpc__cycles_elapsed)
// and in Accel-Sim (gpu_sim_cycle). Setup and cache flushing are separate kernels.
//
// Kernels, in launch order (compare_ubench.py pairs them by position):
//   init_chain  setup                       init_chain    setup of the 4 KB L1 chain
//   chase_l2    L2 hit latency              chase_l1      L1 hit latency (warmed in-kernel)
//   flush       writes 64 MB, evicts L2     chase_shared  shared-memory latency
//   chase_dram  DRAM latency (1 MB chain)   chase_l2      repeat of the first L2 run
//
//   nvcc -O3 -arch=sm_89 -o chase chase.cu
#include <cstdio>
#include <cstdint>

#define LINE 32                 // chain stride in 4-byte words = 128 B, one cache line per hop
#define CHAIN_WORDS (1 << 18)   // 1 MB chain: fits in L2 (32 MB), far larger than L1
#define L1_WORDS 1024           // 4 KB chain for the L1 test
#define FLUSH_BYTES (64u << 20) // twice the L2 size
#define ITERS 8192

__global__ void init_chain(uint32_t *a, uint32_t words) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words / LINE; i += gridDim.x * blockDim.x)
    a[i * LINE] = ((i + 1) * LINE) % words;
}

__global__ void flush(float4 *b, uint32_t n) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    b[i] = make_float4(i, i, i, i);
}

__global__ void chase_l2(const uint32_t *a, uint32_t *out) {      // L1-bypassing loads
  uint32_t p = 0;
  for (int i = 0; i < ITERS; i++) p = __ldcg(a + p);
  *out = p;
}

__global__ void chase_dram(const uint32_t *a, uint32_t *out) {    // same code, L2 cold
  uint32_t p = 0;
  for (int i = 0; i < ITERS; i++) p = __ldcg(a + p);
  *out = p;
}

__global__ void chase_l1(const uint32_t *a, uint32_t *out) {      // L1-cached loads, 32-line chain
  uint32_t p = 0;
  for (int i = 0; i < ITERS; i++) p = __ldca(a + p);
  *out = p;
}

__global__ void chase_shared(uint32_t *out) {
  __shared__ uint32_t s[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) s[i] = (i + LINE) % 1024;
  __syncthreads();
  if (threadIdx.x) return;
  uint32_t p = 0;
  for (int i = 0; i < ITERS; i++) p = s[p];
  *out = p;
}

int main() {
  uint32_t *a, *l1, *out; float4 *b;
  cudaMalloc(&a, CHAIN_WORDS * 4); cudaMalloc(&l1, L1_WORDS * 4); cudaMalloc(&out, 64);
  cudaMalloc(&b, FLUSH_BYTES);
  init_chain<<<36, 256>>>(a, CHAIN_WORDS);
  chase_l2<<<1, 1>>>(a, out);
  flush<<<72, 512>>>(b, FLUSH_BYTES / 16);
  chase_dram<<<1, 1>>>(a, out);
  cudaMemset(l1, 0, L1_WORDS * 4);
  init_chain<<<1, 32>>>(l1, L1_WORDS);
  chase_l1<<<1, 1>>>(l1, out);
  chase_shared<<<1, 256>>>(out);
  chase_l2<<<1, 1>>>(a, out);
  cudaError_t e = cudaDeviceSynchronize();
  printf("chase done: %s\n", cudaGetErrorString(e));
  return e != cudaSuccess;
}
