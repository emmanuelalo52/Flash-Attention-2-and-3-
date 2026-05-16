// Building flash attention 2 from my own understandig
// Genuinely hope I get this right HAHAHA
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

#define NUMTHREADS 128
#define WARPSIZE 32

// Q, O, and S accumulators live in registers (per-thread).
// Only K and V tiles are in shared memory (~16 KB total for HEAD_DIM=32).
// Pair lanes (laneId % 2) share an output row; they swap S values via __shfl_xor_sync.
template<int HEAD_DIM>
__global__ void __launch_bounds__(NUMTHREADS)
    Flash_attn2(const float *Q, const float *K, const float *V, float *O, float *L,
                int seqlen, int num_heads, int batch_size){
        constexpr int Br = 64;
        constexpr int Bc = 64;
        constexpr int HALF = HEAD_DIM / 2;

        const uint By = blockIdx.y;
        const uint Bx = blockIdx.x;

        const uint tid = threadIdx.x;
        const uint warpId = tid / WARPSIZE;   // [0, 3]
        const uint laneId = tid % WARPSIZE;   // [0, 31]

        const uint Tc = seqlen / Bc;
        const float scale = 1.0f / sqrtf((float)HEAD_DIM);
        const uint stride = num_heads * HEAD_DIM;

        const float *Q_tile = Q + By*(seqlen*num_heads*HEAD_DIM) + blockIdx.z*(Br*num_heads*HEAD_DIM) + Bx*HEAD_DIM;
        const float *K_tile = K + By*(seqlen*num_heads*HEAD_DIM) + Bx*HEAD_DIM;
        const float *V_tile = V + By*(seqlen*num_heads*HEAD_DIM) + Bx*HEAD_DIM;
        float       *O_tile = O + By*(seqlen*num_heads*HEAD_DIM) + blockIdx.z*(Br*num_heads*HEAD_DIM) + Bx*HEAD_DIM;

        extern __shared__ float sRam[];
        float *sK = sRam;                       // [Bc][HEAD_DIM] — broadcast access in QK, no padding needed
        float *sV = sK + Bc * HEAD_DIM;         // [Bc][HEAD_DIM] — broadcast within lane group, no padding needed

        // Each warp owns 16 rows of the Br=64 output tile. Two lanes share one row
        // (laneId/2 picks the row; laneId%2 splits Bc=64 into two halves of 32 cols).
        const uint row            = warpId * 16 + laneId / 2;
        const uint col_start      = (laneId % 2) * 32;          // 0 or 32
        const uint col_start_pair = col_start ^ 32;             // pair lane's col_start
        const uint col_start_O    = (laneId % 2) * HALF;        // 0 or HALF

        // Load Q row into registers (8 float4 transactions for HEAD_DIM=32).
        float qReg[HEAD_DIM];
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; d += 4) {
            float4 v = *reinterpret_cast<const float4*>(Q_tile + row * stride + d);
            qReg[d]     = v.x;
            qReg[d + 1] = v.y;
            qReg[d + 2] = v.z;
            qReg[d + 3] = v.w;
        }

        float oReg[HALF];
        #pragma unroll
        for (int d = 0; d < HALF; d++) oReg[d] = 0.0f;

        float sReg[32];   // this lane's 32 cols of the S row (cols col_start..col_start+32)

        float m_i = -INFINITY;
        float l_i = 0.0f;

        for (uint j = 0; j < Tc; j++) {
            // Cooperative coalesced load of K and V tiles.
            for (uint i = tid * 4; i < Bc * HEAD_DIM; i += blockDim.x * 4) {
                const uint r = i / HEAD_DIM;
                const uint c = i % HEAD_DIM;
                const uint s = r * HEAD_DIM + c;
                float4 vK = *reinterpret_cast<const float4*>(K_tile + j*Bc*stride + r*stride + c);
                float4 vV = *reinterpret_cast<const float4*>(V_tile + j*Bc*stride + r*stride + c);
                sK[s]   = vK.x; sK[s+1] = vK.y; sK[s+2] = vK.z; sK[s+3] = vK.w;
                sV[s]   = vV.x; sV[s+1] = vV.y; sV[s+2] = vV.z; sV[s+3] = vV.w;
            }
            __syncthreads();

            // QK^T into sReg. sK access is broadcast across the warp (i and k both shared) — no conflicts.
            #pragma unroll
            for (int i_local = 0; i_local < 32; i_local++) {
                const uint i = col_start + i_local;
                float acc = 0.0f;
                #pragma unroll
                for (int k = 0; k < HEAD_DIM; k++) {
                    acc += qReg[k] * sK[i * HEAD_DIM + k];
                }
                sReg[i_local] = acc * scale;
            }

            // Row max: own 32 cols then xor-combine with pair lane → both lanes have the full row max.
            float m_local = -INFINITY;
            #pragma unroll
            for (int i = 0; i < 32; i++) m_local = max(m_local, sReg[i]);
            m_local = max(m_local, __shfl_xor_sync(0xffffffff, m_local, 1));

            const float m_old = m_i;
            m_i = max(m_i, m_local);
            const float alpha = expf(m_old - m_i);

            // Softmax (exp in place) + own partial row sum, then xor-combine.
            float partial_l = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                const float v = expf(sReg[i] - m_i);
                sReg[i] = v;
                partial_l += v;
            }
            partial_l += __shfl_xor_sync(0xffffffff, partial_l, 1);
            l_i = alpha * l_i + partial_l;

            #pragma unroll
            for (int d = 0; d < HALF; d++) oReg[d] *= alpha;

            // PV: each thread iterates its 32 local n's and contributes own + pair lane's terms.
            // sV access has 2 unique addresses per warp (one per lane group), each broadcast to 16 lanes — no bank conflicts.
            #pragma unroll
            for (int n_local = 0; n_local < 32; n_local++) {
                const float s_own  = sReg[n_local];
                const float s_pair = __shfl_xor_sync(0xffffffff, s_own, 1);
                const uint v_row_own  = col_start      + n_local;
                const uint v_row_pair = col_start_pair + n_local;

                #pragma unroll
                for (int k = 0; k < HALF; k++) {
                    oReg[k] += s_own  * sV[v_row_own  * HEAD_DIM + col_start_O + k];
                    oReg[k] += s_pair * sV[v_row_pair * HEAD_DIM + col_start_O + k];
                }
            }
            __syncthreads();   // before next K/V load overwrites sK/sV
        }

        if (laneId % 2 == 0) {
            L[By * (num_heads * seqlen) + Bx * seqlen + blockIdx.z * Br + row] = m_i + logf(l_i);
        }

        const float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int k = 0; k < HALF; k++) oReg[k] *= inv_l;

        // Write O. Lanes 0,1 cover row 0 (cols 0..HALF-1 and HALF..HEAD_DIM-1) → one 128B line.
        #pragma unroll
        for (int k = 0; k < HALF; k += 4) {
            float4 v = { oReg[k], oReg[k+1], oReg[k+2], oReg[k+3] };
            *reinterpret_cast<float4*>(O_tile + row * stride + col_start_O + k) = v;
        }
    }

#define CUDA_CHECK(call) do {                                                  \
    cudaError_t _err = (call);                                                 \
    if (_err != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                              \
                __FILE__, __LINE__, cudaGetErrorString(_err));                 \
        exit(1);                                                               \
    }                                                                          \
} while (0)

// Reference attention on CPU: O[b,t,h,:] = softmax(Q K^T / sqrt(d))[t,:] @ V
// Layout: [batch, seqlen, num_heads, head_dim]
static void cpu_reference_attention(const float *Q, const float *K, const float *V,
                                    float *O, int batch_size, int seqlen,
                                    int num_heads, int head_dim) {
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int stride = num_heads * head_dim;
    float *scores = (float *)malloc(sizeof(float) * seqlen);

    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < num_heads; h++) {
            for (int t = 0; t < seqlen; t++) {
                const float *q = Q + b * seqlen * stride + t * stride + h * head_dim;

                float m = -INFINITY;
                for (int s = 0; s < seqlen; s++) {
                    const float *k = K + b * seqlen * stride + s * stride + h * head_dim;
                    float acc = 0.0f;
                    for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
                    scores[s] = acc * scale;
                    if (scores[s] > m) m = scores[s];
                }

                float l = 0.0f;
                for (int s = 0; s < seqlen; s++) {
                    scores[s] = expf(scores[s] - m);
                    l += scores[s];
                }

                float *o = O + b * seqlen * stride + t * stride + h * head_dim;
                for (int d = 0; d < head_dim; d++) o[d] = 0.0f;
                for (int s = 0; s < seqlen; s++) {
                    const float *v = V + b * seqlen * stride + s * stride + h * head_dim;
                    float w = scores[s] / l;
                    for (int d = 0; d < head_dim; d++) o[d] += w * v[d];
                }
            }
        }
    }
    free(scores);
}

int main(int argc, char **argv) {
    int batch_size = 2;
    int num_heads  = 4;
    int seqlen     = 256;
    int head_dim   = 64;
    int iters      = 50;
    if (argc >= 5) {
        batch_size = atoi(argv[1]);
        num_heads  = atoi(argv[2]);
        seqlen     = atoi(argv[3]);
        head_dim   = atoi(argv[4]);
    }
    if (argc >= 6) iters = atoi(argv[5]);

    const int Br = 64, Bc = 64;
    if (seqlen % Br != 0 || seqlen % Bc != 0) {
        fprintf(stderr, "seqlen (%d) must be a multiple of %d\n", seqlen, Br);
        return 1;
    }
    if (head_dim % 4 != 0) {
        fprintf(stderr, "head_dim (%d) must be a multiple of 4 for the vectorized loads\n", head_dim);
        return 1;
    }

    const size_t qkv_elems = (size_t)batch_size * seqlen * num_heads * head_dim;
    const size_t l_elems   = (size_t)batch_size * num_heads * seqlen;
    const size_t qkv_bytes = qkv_elems * sizeof(float);
    const size_t l_bytes   = l_elems   * sizeof(float);

    printf("Config: B=%d H=%d N=%d D=%d  (Br=%d Bc=%d) iters=%d\n",
           batch_size, num_heads, seqlen, head_dim, Br, Bc, iters);
    printf("Q/K/V/O size: %.2f MB each\n", qkv_bytes / (1024.0 * 1024.0));

    float *hQ = (float *)malloc(qkv_bytes);
    float *hK = (float *)malloc(qkv_bytes);
    float *hV = (float *)malloc(qkv_bytes);
    float *hO = (float *)malloc(qkv_bytes);
    float *hO_ref = (float *)malloc(qkv_bytes);

    srand(0xC0FFEE);
    for (size_t i = 0; i < qkv_elems; i++) {
        hQ[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        hK[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
        hV[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    }

    float *dQ, *dK, *dV, *dO, *dL;
    CUDA_CHECK(cudaMalloc(&dQ, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dK, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dV, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dO, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&dL, l_bytes));

    CUDA_CHECK(cudaMemcpy(dQ, hQ, qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, qkv_bytes, cudaMemcpyHostToDevice));

    const int Tr = seqlen / Br;
    dim3 grid(num_heads, batch_size, Tr);
    dim3 block(NUMTHREADS);

    // New layout: only sK + sV in shared, both unpadded. sQ/sO/sS now in registers.
    const size_t smem_bytes = (size_t)2 * Bc * head_dim * sizeof(float);
    printf("Shared memory per block: %.1f KB\n", smem_bytes / 1024.0);

    auto launch = [&]() {
        if (head_dim == 32) {
            Flash_attn2<32><<<grid, block, smem_bytes>>>(dQ, dK, dV, dO, dL, seqlen, num_heads, batch_size);
        } else if (head_dim == 64) {
            Flash_attn2<64><<<grid, block, smem_bytes>>>(dQ, dK, dV, dO, dL, seqlen, num_heads, batch_size);
        } else {
            fprintf(stderr, "head_dim=%d not instantiated (supported: 32, 64)\n", head_dim);
            exit(1);
        }
    };

    if (head_dim == 32) {
        CUDA_CHECK(cudaFuncSetAttribute(Flash_attn2<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    } else if (head_dim == 64) {
        CUDA_CHECK(cudaFuncSetAttribute(Flash_attn2<64>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes));
    }

    // Warmup + correctness
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hO, dO, qkv_bytes, cudaMemcpyDeviceToHost));

    cpu_reference_attention(hQ, hK, hV, hO_ref, batch_size, seqlen, num_heads, head_dim);

    double max_abs = 0.0, sum_sq = 0.0;
    for (size_t i = 0; i < qkv_elems; i++) {
        double d = (double)hO[i] - (double)hO_ref[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
        sum_sq += d * d;
    }
    double rmse = sqrt(sum_sq / qkv_elems);
    printf("Correctness: max |err| = %.3e, rmse = %.3e\n", max_abs, rmse);
    printf("Result: %s\n", (max_abs < 1e-3) ? "PASS" : "FAIL");

    // Timing
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; it++) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, start, stop));
    const float ms_avg = ms_total / iters;

    // FLOPs: 2 * 2 * B * H * N^2 * D  (QK^T + S@V)
    const double flops = 4.0 * batch_size * num_heads * (double)seqlen * seqlen * head_dim;
    const double tflops = (flops / (ms_avg * 1e-3)) / 1e12;
    printf("Avg kernel: %.3f ms  |  %.2f TFLOP/s\n", ms_avg, tflops);

    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO); cudaFree(dL);
    free(hQ); free(hK); free(hV); free(hO); free(hO_ref);
    return 0;
}
