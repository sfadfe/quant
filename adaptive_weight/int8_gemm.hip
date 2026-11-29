// Prototype int8-activation x uint8-weight GEMM for gfx1201 (R9700), used by int8_gemm_bench.py.
//
// y[t, o] = s[t] * sum_g scale[o, g] * (I[t, o, g] - zero[o, g] * Xs[t, g])
//   I[t, o, g] = sum_{j in g} Q[o, j] * xq[t, j]   (int32, exact; Q uint8 code, xq int8 in [-127, 127])
//   Xs[t, g]   = sum_{j in g} xq[t, j]               (int32)
// Columns j in MatGPTQ act_order (permuted) order, groups g = j / 128 (per output row o).
// Each group's int32 accumulator starts at nz * Xs (nz = -zero, integer at 8 bits), so
// I - zero*Xs is exact in int32 and float(.) is exact (|.| < 2^24); one fp32 fma per group adds scale * it.
//
// Layouts: Q [M][K] uint8, X (xq) [N][K] int8, scT [G][M] f32 (scale), nzT [G][M] i32 (-zero),
//          xsT [G][N] i32, s [N] f32, y [N][M] f16.  Requires M, N % 128 == 0, K % 128 == 0.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

// signed(A?) x signed(B?) 4-way int8 dot: v_dot4_i32_iu8.  a = Q (unsigned), b = xq (signed).
DEVI int dot4_ux(int a, int b, int c) { return __builtin_amdgcn_sudot4(false, a, true, b, c, false); }

// ---------------------------------------------------------------- quant_x
// One block (256 threads) per token row. xq[t, j] = rint(x[t, perm[j]] / s[t]), s = max|x[t]| / 127.
__global__ __launch_bounds__(256) void quant_x_k(const __half* __restrict__ x, const int* __restrict__ perm,
                                                 int8_t* __restrict__ xq, float* __restrict__ s,
                                                 int* __restrict__ xsT, int N, int K) {
  extern __shared__ __half row[];
  const int t = blockIdx.x;
  const __half* xr = x + (size_t)t * K;
  float m = 0.f;
  for (int i = threadIdx.x * 8; i < K; i += 256 * 8) {
    v4i v = *reinterpret_cast<const v4i*>(xr + i);
    *reinterpret_cast<v4i*>(row + i) = v;
    const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
    for (int c = 0; c < 8; ++c) m = fmaxf(m, fabsf(__half2float(h[c])));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off));
  __shared__ float red[8];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
  __syncthreads();
  m = red[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) m = fmaxf(m, red[w]);
  const float sc = m > 0.f ? m / 127.f : 1.f;
  if (threadIdx.x == 0) s[t] = sc;
  for (int j0 = threadIdx.x * 8; j0 < K; j0 += 256 * 8) {
    v4i p0 = *reinterpret_cast<const v4i*>(perm + j0);
    v4i p1 = *reinterpret_cast<const v4i*>(perm + j0 + 4);
    int p[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
    uint32_t lo = 0, hi = 0;
    int sum = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      int q = (int)rintf(__half2float(row[p[c]]) / sc);
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      sum += q;
      if (c < 4) lo |= (uint32_t)(q & 0xff) << (8 * c);
      else hi |= (uint32_t)(q & 0xff) << (8 * (c - 4));
    }
    v2i pk = {(int)lo, (int)hi};
    *reinterpret_cast<v2i*>(xq + (size_t)t * K + j0) = pk;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off);  // 16 lanes x 8 = one 128-group
    if ((threadIdx.x & 15) == 0) xsT[(size_t)(j0 >> 7) * N + t] = sum;
  }
}

// ---------------------------------------------------------------- r0: straightforward dot4 tiling
// Block 256 = 16x16 threads, tile 64 outs x 64 tokens, BK = 64 bytes via LDS, 4x4 outputs per thread.
__global__ __launch_bounds__(256) void gemm_r0(const uint8_t* __restrict__ Q, const int8_t* __restrict__ X,
                                               const float* __restrict__ scT, const int* __restrict__ nzT,
                                               const int* __restrict__ xsT, const float* __restrict__ s,
                                               __half* __restrict__ y, int M, int N, int K) {
  __shared__ int As[64][17];
  __shared__ int Bs[64][17];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  const int o0 = blockIdx.x * 64, t0 = blockIdx.y * 64;
  const int G = K >> 7;
  const int lr = threadIdx.x >> 2, lc = (threadIdx.x & 3) * 4;
  float acc[4][4];
  int ia[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        ia[i][j] = __mul24(nzT[(size_t)g * M + o0 + tx + 16 * i], xsT[(size_t)g * N + t0 + ty + 16 * j]);
    for (int kk = 0; kk < 128; kk += 64) {
      const int k = g * 128 + kk;
      v4i qa = *reinterpret_cast<const v4i*>(Q + (size_t)(o0 + lr) * K + k + lc * 4);
      v4i xb = *reinterpret_cast<const v4i*>(X + (size_t)(t0 + lr) * K + k + lc * 4);
      __syncthreads();
      As[lr][lc] = qa.x; As[lr][lc + 1] = qa.y; As[lr][lc + 2] = qa.z; As[lr][lc + 3] = qa.w;
      Bs[lr][lc] = xb.x; Bs[lr][lc + 1] = xb.y; Bs[lr][lc + 2] = xb.z; Bs[lr][lc + 3] = xb.w;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < 16; ++w) {
        int a[4], b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = As[tx + 16 * i][w];
#pragma unroll
        for (int j = 0; j < 4; ++j) b[j] = Bs[ty + 16 * j][w];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 4; ++j) ia[i][j] = dot4_ux(a[i], b[j], ia[i][j]);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float sc = scT[(size_t)g * M + o0 + tx + 16 * i];
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(sc, (float)ia[i][j], acc[i][j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t = t0 + ty + 16 * j;
    const float st = s[t];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[(size_t)t * M + o0 + tx + 16 * i] = __float2half(acc[i][j] * st);
  }
}

// ---------------------------------------------------------------- r1: dot4, 128x128 tile, 8x8 per thread
// LDS rows padded to 20 words (80 B) so a thread reads 4 k-words of one row with one ds_read_b128.
// Global loads for the next stage are issued before the current stage's math (register prefetch).
__global__ __launch_bounds__(256) void gemm_r1(const uint8_t* __restrict__ Q, const int8_t* __restrict__ X,
                                               const float* __restrict__ scT, const int* __restrict__ nzT,
                                               const int* __restrict__ xsT, const float* __restrict__ s,
                                               __half* __restrict__ y, int M, int N, int K) {
  __shared__ v4i As[128][5];
  __shared__ v4i Bs[128][5];
  const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
  const int o0 = blockIdx.x * 128, t0 = blockIdx.y * 128;
  const int G = K >> 7;
  const int lr = threadIdx.x >> 2, lc = threadIdx.x & 3;  // rows lr, lr+64; 16-byte chunk lc
  float acc[8][8];
  int ia[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
  const uint8_t* Qp = Q + (size_t)(o0 + lr) * K + lc * 16;
  const int8_t* Xp = X + (size_t)(t0 + lr) * K + lc * 16;
  v4i qa0 = *reinterpret_cast<const v4i*>(Qp), qa1 = *reinterpret_cast<const v4i*>(Qp + (size_t)64 * K);
  v4i xb0 = *reinterpret_cast<const v4i*>(Xp), xb1 = *reinterpret_cast<const v4i*>(Xp + (size_t)64 * K);
  const int S = K >> 6;
  for (int st = 0; st < S; ++st) {
    const int g = st >> 1;
    if ((st & 1) == 0) {
      int nz[8], xs[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) nz[i] = nzT[(size_t)g * M + o0 + tx + 16 * i];
#pragma unroll
      for (int j = 0; j < 8; ++j) xs[j] = xsT[(size_t)g * N + t0 + ty + 16 * j];
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) ia[i][j] = __mul24(nz[i], xs[j]);
    }
    __syncthreads();
    As[lr][lc] = qa0; As[lr + 64][lc] = qa1;
    Bs[lr][lc] = xb0; Bs[lr + 64][lc] = xb1;
    __syncthreads();
    if (st + 1 < S) {
      const size_t off = (size_t)(st + 1) * 64;
      qa0 = *reinterpret_cast<const v4i*>(Qp + off); qa1 = *reinterpret_cast<const v4i*>(Qp + off + (size_t)64 * K);
      xb0 = *reinterpret_cast<const v4i*>(Xp + off); xb1 = *reinterpret_cast<const v4i*>(Xp + off + (size_t)64 * K);
    }
#pragma unroll
    for (int w4 = 0; w4 < 4; ++w4) {
      v4i a[8], b[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = As[tx + 16 * i][w4];
#pragma unroll
      for (int j = 0; j < 8; ++j) b[j] = Bs[ty + 16 * j][w4];
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int j = 0; j < 8; ++j) ia[i][j] = dot4_ux(a[i][c], b[j][c], ia[i][j]);
    }
    if (st & 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sc = scT[(size_t)g * M + o0 + tx + 16 * i];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(sc, (float)ia[i][j], acc[i][j]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int t = t0 + ty + 16 * j;
    const float stv = s[t];
#pragma unroll
    for (int i = 0; i < 8; ++i) y[(size_t)t * M + o0 + tx + 16 * i] = __float2half(acc[i][j] * stv);
  }
}

// ---------------------------------------------------------------- r2: WMMA iu8 (v_wmma_i32_16x16x16_iu8)
// gfx12 wave32 layout (verified by probe): A lane l = row l%16, K bytes (l/16)*8..+7 (2 VGPRs);
// B lane l = column l%16, same K bytes; D lane l = column l%16, rows (l/16)*8 + v, v = 0..7.
// A = Q tile (rows = outs, unsigned), B = xq tile (columns = tokens, signed): D[o][t], so a lane's
// 8 results are 8 consecutive outs of one token -> one 16-byte fp16 store.
// Block 256 = 8 waves as 4 (outs) x 2 (tokens); block tile BO x BT = 128 x 128; wave tile 32 x 64
// = 2 x 4 WMMA tiles. BK = 64 bytes per LDS stage, rows padded to 80 B.
template <int WO, int WT>  // WMMA tiles per wave along outs / tokens
__global__ __launch_bounds__(256) void gemm_r2(const uint8_t* __restrict__ Q, const int8_t* __restrict__ X,
                                               const float* __restrict__ scT, const int* __restrict__ nzT,
                                               const int* __restrict__ xsT, const float* __restrict__ s,
                                               __half* __restrict__ y, int M, int N, int K) {
  constexpr int BO = 4 * WO * 16, BT = 2 * WT * 16;
  constexpr int RS = 80;  // LDS row stride, bytes
  __shared__ __attribute__((aligned(16))) uint8_t As[BO * RS];
  __shared__ __attribute__((aligned(16))) uint8_t Bs[BT * RS];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int wo = wave & 3, wt = wave >> 2;
  const int o0 = blockIdx.x * BO, t0 = blockIdx.y * BT;
  const int G = K >> 7;
  const int r16 = lane & 15, hk = (lane >> 4) * 8;
  v8i ia[WO][WT];
  float acc[WO][WT][8];
#pragma unroll
  for (int i = 0; i < WO; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j)
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][j][v] = 0.f;
  const int S = K >> 6;
  for (int st = 0; st < S; ++st) {
    const int g = st >> 1;
    if ((st & 1) == 0) {
#pragma unroll
      for (int i = 0; i < WO; ++i) {
        const int* nzp = nzT + (size_t)g * M + o0 + wo * WO * 16 + i * 16 + hk;
        v4i n0 = *reinterpret_cast<const v4i*>(nzp), n1 = *reinterpret_cast<const v4i*>(nzp + 4);
        int nz[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
        for (int j = 0; j < WT; ++j) {
          const int xs = xsT[(size_t)g * N + t0 + wt * WT * 16 + j * 16 + r16];
#pragma unroll
          for (int v = 0; v < 8; ++v) ia[i][j][v] = __mul24(nz[v], xs);
        }
      }
    }
    // stage load: BO rows x 64 B and BT rows x 64 B, 16 B per thread per pass
    v4i qa[BO / 64], xb[BT / 64];
#pragma unroll
    for (int p = 0; p < BO / 64; ++p) {
      const int r = p * 64 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 16;
      qa[p] = *reinterpret_cast<const v4i*>(Q + (size_t)(o0 + r) * K + st * 64 + c);
    }
#pragma unroll
    for (int p = 0; p < BT / 64; ++p) {
      const int r = p * 64 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 16;
      xb[p] = *reinterpret_cast<const v4i*>(X + (size_t)(t0 + r) * K + st * 64 + c);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < BO / 64; ++p) {
      const int r = p * 64 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 16;
      *reinterpret_cast<v4i*>(As + r * RS + c) = qa[p];
    }
#pragma unroll
    for (int p = 0; p < BT / 64; ++p) {
      const int r = p * 64 + (threadIdx.x >> 2), c = (threadIdx.x & 3) * 16;
      *reinterpret_cast<v4i*>(Bs + r * RS + c) = xb[p];
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      v2i a[WO], b[WT];
#pragma unroll
      for (int i = 0; i < WO; ++i)
        a[i] = *reinterpret_cast<const v2i*>(As + (wo * WO * 16 + i * 16 + r16) * RS + ks * 16 + hk);
#pragma unroll
      for (int j = 0; j < WT; ++j)
        b[j] = *reinterpret_cast<const v2i*>(Bs + (wt * WT * 16 + j * 16 + r16) * RS + ks * 16 + hk);
#pragma unroll
      for (int i = 0; i < WO; ++i)
#pragma unroll
        for (int j = 0; j < WT; ++j)
          ia[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a[i], true, b[j], ia[i][j], false);
    }
    if (st & 1) {
#pragma unroll
      for (int i = 0; i < WO; ++i) {
        const float* scp = scT + (size_t)g * M + o0 + wo * WO * 16 + i * 16 + hk;
        float sc[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) sc[v] = scp[v];
#pragma unroll
        for (int j = 0; j < WT; ++j)
#pragma unroll
          for (int v = 0; v < 8; ++v) acc[i][j][v] = fmaf(sc[v], (float)ia[i][j][v], acc[i][j][v]);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < WT; ++j) {
    const int t = t0 + wt * WT * 16 + j * 16 + r16;
    const float stv = s[t];
#pragma unroll
    for (int i = 0; i < WO; ++i) {
      __half h[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) h[v] = __float2half(acc[i][j][v] * stv);
      *reinterpret_cast<v4i*>(y + (size_t)t * M + o0 + wo * WO * 16 + i * 16 + hk) = *reinterpret_cast<v4i*>(h);
    }
  }
}

// ---------------------------------------------------------------- r3: WMMA iu8, pipelined
// Same wave tile as r2 (2 x 4 WMMA tiles = 32 outs x 64 tokens per wave); wave grid NWO x NWT.
// Double-buffered LDS (BK = 64) + register prefetch of the next stage's global loads issued before
// the current stage's WMMAs: one barrier per stage, global latency overlapped with math.
// Group constants (nz, Xs for the next group's init; scale for this group's epilogue) loaded as b128.
// ABL (timing diagnostics only, wrong results): bit 1 = no per-group epilogue (no nz/Xs/scale loads,
// mul24, cvt, fma); bit 2 = no global loads / LDS stash inside the K loop (reuses the first stage).
template <int NWO, int NWT, int ABL = 0>
__global__ __launch_bounds__(NWO * NWT * 32) void gemm_r3(const uint8_t* __restrict__ Q, const int8_t* __restrict__ X,
                                                          const float* __restrict__ scT, const int* __restrict__ nzT,
                                                          const int* __restrict__ xsT, const float* __restrict__ s,
                                                          __half* __restrict__ y, int M, int N, int K) {
  constexpr int WO = 2, WT = 4;
  constexpr int NT = NWO * NWT * 32;
  constexpr int BO = NWO * WO * 16, BT = NWT * WT * 16;
  constexpr int RS = 80;
  constexpr int LQ = BO * 4 / NT, LX = BT * 4 / NT;  // 16-byte chunks per thread per stage
  static_assert(LQ >= 1 && LX >= 1, "tile too small for thread count");
  __shared__ __attribute__((aligned(16))) uint8_t As[2][BO * RS];
  __shared__ __attribute__((aligned(16))) uint8_t Bs[2][BT * RS];
  const int tid = threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  const int wo = wave % NWO, wt = wave / NWO;
  const int o0 = blockIdx.x * BO, t0 = blockIdx.y * BT;
  const int r16 = lane & 15, hk = (lane >> 4) * 8;
  const int ob = o0 + wo * WO * 16, tb = t0 + wt * WT * 16;
  const int lr = tid >> 2, lc = (tid & 3) * 16;
  const uint8_t* Qp = Q + (size_t)(o0 + lr) * K + lc;
  const int8_t* Xp = X + (size_t)(t0 + lr) * K + lc;
  constexpr int RSTEP = NT / 4;  // rows covered per pass
  v8i ia[WO][WT];
  float acc[WO][WT][8];
#pragma unroll
  for (int i = 0; i < WO; ++i)
#pragma unroll
    for (int j = 0; j < WT; ++j)
#pragma unroll
      for (int v = 0; v < 8; ++v) acc[i][j][v] = 0.f;
  v4i qa[LQ], xb[LX];
#pragma unroll
  for (int p = 0; p < LQ; ++p) qa[p] = *reinterpret_cast<const v4i*>(Qp + (size_t)p * RSTEP * K);
#pragma unroll
  for (int p = 0; p < LX; ++p) xb[p] = *reinterpret_cast<const v4i*>(Xp + (size_t)p * RSTEP * K);
#pragma unroll
  for (int p = 0; p < LQ; ++p) *reinterpret_cast<v4i*>(&As[0][(p * RSTEP + lr) * RS + lc]) = qa[p];
#pragma unroll
  for (int p = 0; p < LX; ++p) *reinterpret_cast<v4i*>(&Bs[0][(p * RSTEP + lr) * RS + lc]) = xb[p];
  __syncthreads();
  const int S = K >> 6;
  // One iteration = one 128-group = two BK=64 stages (buf 0, buf 1); no data-dependent branches inside,
  // so the waitcnt pass can count the in-order loads exactly (group constants are issued before the
  // prefetch and their waits do not cover it). The last prefetch re-reads stage S-1 (unused, in bounds).
  auto prefetch = [&](int stn) {
    const size_t off = (size_t)stn * 64;
#pragma unroll
    for (int p = 0; p < LQ; ++p) qa[p] = *reinterpret_cast<const v4i*>(Qp + off + (size_t)p * RSTEP * K);
#pragma unroll
    for (int p = 0; p < LX; ++p) xb[p] = *reinterpret_cast<const v4i*>(Xp + off + (size_t)p * RSTEP * K);
  };
  auto stash = [&](int b) {
#pragma unroll
    for (int p = 0; p < LQ; ++p) *reinterpret_cast<v4i*>(&As[b][(p * RSTEP + lr) * RS + lc]) = qa[p];
#pragma unroll
    for (int p = 0; p < LX; ++p) *reinterpret_cast<v4i*>(&Bs[b][(p * RSTEP + lr) * RS + lc]) = xb[p];
  };
  auto mma = [&](int b) {
    const uint8_t* Ab = As[b];
    const uint8_t* Bb = Bs[b];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      v2i a[WO], bb[WT];
#pragma unroll
      for (int i = 0; i < WO; ++i)
        a[i] = *reinterpret_cast<const v2i*>(Ab + (wo * WO * 16 + i * 16 + r16) * RS + ks * 16 + hk);
#pragma unroll
      for (int j = 0; j < WT; ++j)
        bb[j] = *reinterpret_cast<const v2i*>(Bb + (wt * WT * 16 + j * 16 + r16) * RS + ks * 16 + hk);
#pragma unroll
      for (int i = 0; i < WO; ++i)
#pragma unroll
        for (int j = 0; j < WT; ++j)
          ia[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a[i], true, bb[j], ia[i][j], false);
    }
  };
  const int G = K >> 7;
  for (int g = 0; g < G; ++g) {
    // ---- stage 2g (buf 0): init accumulators with -zero * Xs
    v4i nzv[WO][2];
    int xs[WT];
    if constexpr (ABL & 1) {
      if (g == 0) {
#pragma unroll
        for (int i = 0; i < WO; ++i)
#pragma unroll
          for (int j = 0; j < WT; ++j)
#pragma unroll
            for (int v = 0; v < 8; ++v) ia[i][j][v] = 0;
      }
    } else {
#pragma unroll
    for (int i = 0; i < WO; ++i) {
      const int* nzp = nzT + (size_t)g * M + ob + i * 16 + hk;
      nzv[i][0] = *reinterpret_cast<const v4i*>(nzp); nzv[i][1] = *reinterpret_cast<const v4i*>(nzp + 4);
    }
#pragma unroll
    for (int j = 0; j < WT; ++j) xs[j] = xsT[(size_t)g * N + tb + j * 16 + r16];
    }
    if constexpr (!(ABL & 2)) prefetch(2 * g + 1);
    if constexpr (!(ABL & 1))
#pragma unroll
    for (int i = 0; i < WO; ++i) {
      int nz[8] = {nzv[i][0].x, nzv[i][0].y, nzv[i][0].z, nzv[i][0].w, nzv[i][1].x, nzv[i][1].y, nzv[i][1].z, nzv[i][1].w};
#pragma unroll
      for (int j = 0; j < WT; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) ia[i][j][v] = __mul24(nz[v], xs[j]);
    }
    mma(0);
    __builtin_amdgcn_sched_barrier(0);  // keep the LDS stash (which waits for the prefetch) after all WMMAs
    if constexpr (!(ABL & 2)) stash(1);
    __syncthreads();
    // ---- stage 2g+1 (buf 1): finish the group, fold scale into the fp32 accumulators
    v4i scv[WO][2];
    if constexpr (!(ABL & 1))
#pragma unroll
    for (int i = 0; i < WO; ++i) {
      const float* scp = scT + (size_t)g * M + ob + i * 16 + hk;
      scv[i][0] = *reinterpret_cast<const v4i*>(scp); scv[i][1] = *reinterpret_cast<const v4i*>(scp + 4);
    }
    if constexpr (!(ABL & 2)) prefetch(min(2 * g + 2, S - 1));
    mma(1);
    if constexpr (!(ABL & 1))
#pragma unroll
    for (int i = 0; i < WO; ++i) {
      float sc[8] = {__int_as_float(scv[i][0].x), __int_as_float(scv[i][0].y), __int_as_float(scv[i][0].z),
                     __int_as_float(scv[i][0].w), __int_as_float(scv[i][1].x), __int_as_float(scv[i][1].y),
                     __int_as_float(scv[i][1].z), __int_as_float(scv[i][1].w)};
#pragma unroll
      for (int j = 0; j < WT; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) acc[i][j][v] = fmaf(sc[v], (float)ia[i][j][v], acc[i][j][v]);
    }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (!(ABL & 2)) stash(0);
    __syncthreads();
  }
  if constexpr (ABL & 1) {
#pragma unroll
    for (int i = 0; i < WO; ++i)
#pragma unroll
      for (int j = 0; j < WT; ++j)
#pragma unroll
        for (int v = 0; v < 8; ++v) acc[i][j][v] = (float)ia[i][j][v];
  }
#pragma unroll
  for (int j = 0; j < WT; ++j) {
    const int t = tb + j * 16 + r16;
    const float stv = s[t];
#pragma unroll
    for (int i = 0; i < WO; ++i) {
      union { __half h[8]; v4i v; } u;
#pragma unroll
      for (int v = 0; v < 8; ++v) u.h[v] = __float2half(acc[i][j][v] * stv);
      *reinterpret_cast<v4i*>(y + (size_t)t * M + ob + i * 16 + hk) = u.v;
    }
  }
}

// ---------------------------------------------------------------- host
extern "C" int a8_quant_x(const void* x, const void* perm, void* xq, void* s, void* xsT, int N, int K, void* stream) {
  hipLaunchKernelGGL(quant_x_k, dim3(N), dim3(256), (size_t)K * 2, (hipStream_t)stream, (const __half*)x,
                     (const int*)perm, (int8_t*)xq, (float*)s, (int*)xsT, N, K);
  return (int)hipGetLastError();
}

extern "C" int a8_gemm(int variant, const void* Q, const void* X, const void* scT, const void* nzT, const void* xsT,
                       const void* s, void* y, int M, int N, int K, void* stream) {
  hipStream_t st = (hipStream_t)stream;
  const uint8_t* q = (const uint8_t*)Q;
  const int8_t* x = (const int8_t*)X;
  const float* sc = (const float*)scT;
  const int* nz = (const int*)nzT;
  const int* xs = (const int*)xsT;
  const float* sv = (const float*)s;
  __half* yy = (__half*)y;
  if (M % 128 || N % 128 || K % 128) return -1;
  switch (variant) {
    case 0: hipLaunchKernelGGL(gemm_r0, dim3(M / 64, N / 64), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 1: hipLaunchKernelGGL(gemm_r1, dim3(M / 128, N / 128), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 2: hipLaunchKernelGGL((gemm_r2<2, 4>), dim3(M / 128, N / 128), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 3: hipLaunchKernelGGL((gemm_r3<4, 2>), dim3(M / 128, N / 128), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 4:
      if (M % 256) return -1;
      hipLaunchKernelGGL((gemm_r3<8, 2>), dim3(M / 256, N / 128), dim3(512), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 5:
      if (N % 256) return -1;
      hipLaunchKernelGGL((gemm_r3<4, 4>), dim3(M / 128, N / 256), dim3(512), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 6: hipLaunchKernelGGL((gemm_r3<4, 2, 1>), dim3(M / 128, N / 128), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 7: hipLaunchKernelGGL((gemm_r3<4, 2, 2>), dim3(M / 128, N / 128), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    case 8: hipLaunchKernelGGL((gemm_r3<4, 2, 3>), dim3(M / 128, N / 128), dim3(256), 0, st, q, x, sc, nz, xs, sv, yy, M, N, K); break;
    default: return -2;
  }
  return (int)hipGetLastError();
}
