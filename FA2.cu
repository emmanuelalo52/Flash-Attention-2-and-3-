// Building flash attention 2 from my own understandig
// Genuinely hope I get this right HAHAHA
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h>

#define NUMTHREADS 128
#define WARPSIZE 32
__global__ void __launch_bounds__(NUMTHREADS)
    Flash_attn2(const float *Q, const float *K, const float *V,float *O,float* L, int seqlen, int head_dim, int num_heads, int batch_size){
        const uint Br = 64;
        const uint Bc = 64;

        
        const uint By = blockIdx.y;
        const uint Bx = blockIdx.x;

        const uint tid = threadIdx.x;

        const uint warpId = tid/WARPSIZE; // [0, 7]
        const uint laneId = tid % WARPSIZE; // [0, 31]

        const uint Tc = seqlen/Bc;
        const uint Tr = seqlen/Br;

        const float scale = 1.0f/sqrt((float)head_dim);

        const uint stride = num_heads * head_dim;

        const float *Q_tile = Q + By*(seqlen*num_heads*head_dim) + blockIdx.z*(Br*num_heads*head_dim) + Bx*head_dim;
        const float *K_tile = K + By*(seqlen*num_heads*head_dim) + Bx*head_dim;
        const float *V_tile = V + By*(seqlen*num_heads*head_dim) + Bx*head_dim;
        float *O_tile = O + By*(seqlen*num_heads*head_dim) + blockIdx.z*(Br*num_heads*head_dim) + Bx*head_dim;


        extern __shared__ float sRam[];

        float *sQ = sRam;
        float *sK = sQ + Br * head_dim;
        float *sV = sK + Bc * head_dim;
        float *sO = sV + Bc * head_dim;
        float *sS = sO + Br * head_dim;


        for(uint i = tid * 4; i < Br * head_dim; i += blockDim.x * 4){
            const uint row = i / head_dim;
            const uint col = i % head_dim;

            float4 val = reinterpret_cast<const float4*>(Q_tile + row * stride + col)[0];
            sQ[i] = val.x;
            sQ[i + 1] = val.y;
            sQ[i + 2] = val.z;
            sQ[i + 3] = val.w;
        }
        __syncthreads();
        for(uint i = tid * 4; i < Br * head_dim; i += blockDim.x * 4){
            sO[i] = 0.0f;
            sO[i + 1] = 0.0f;
            sO[i + 2] = 0.0f;
            sO[i + 3] = 0.0f;
        }
        __syncthreads();
        float m_i = -INFINITY;
        float l_i = 0.0f;

        const uint row = warpId * 16 + laneId / 2;
        const uint col_start = (laneId % 2) * 32;
        const uint col_start_O = (laneId % 2) * (head_dim / 2);

        for(uint j = 0; j < Tc; j++){
            for(uint i = tid * 4; i < Bc * head_dim; i += blockDim.x * 4){
                const uint row = i / head_dim;
                const uint col = i % head_dim;

                float4 val = reinterpret_cast<const float4*>(K_tile + j * Bc * stride + row * stride + col)[0];
                sK[i] = val.x;
                sK[i + 1] = val.y;
                sK[i + 2] = val.z;
                sK[i + 3] = val.w;
            }
            for(uint i = tid * 4; i < Bc * head_dim; i += blockDim.x * 4){
                const uint row = i / head_dim;
                const uint col = i % head_dim;

                float4 val = reinterpret_cast<const float4*>(V_tile + j * Bc * stride + row * stride + col)[0];
                sV[i] = val.x;
                sV[i + 1] = val.y;
                sV[i + 2] = val.z;
                sV[i + 3] = val.w;
            }
             __syncthreads();
            
            for(uint i = col_start; i < col_start + 32; i++){
                float acc = 0.0f;
                for (uint k = 0; k < head_dim; k++){
                    acc += sQ[row * head_dim + k] * sK[i * head_dim + k];
                }
                sS[row * Bc + i] = acc * scale;
            }
            __syncthreads();
            float m_old = m_i;
            for(uint i = col_start; i < col_start + 32; i++){
                m_i = max(m_i,sS[row * Bc + i]);
            }
            m_i = max(m_i, __shfl_down_sync(0xffffffff, m_i, 1));
            m_i = __shfl_sync(0xffffffff, m_i, (laneId / 2) * 2);
            l_i = exp(m_old - m_i) * l_i; // rescale old l_i once, before the loop
            for(uint i = col_start; i < col_start + 32; i++){
                sS[row * Bc + i] = exp(sS[row * Bc + i] - m_i);
                l_i += sS[row * Bc + i];
            }
            l_i += __shfl_down_sync(0xffffffff, l_i, 1);
            l_i = __shfl_sync(0xffffffff, l_i, (laneId / 2) * 2);
            
            for(uint k = col_start_O; k < col_start_O + (head_dim/2); k++){
                float pv = 0.0f;
                for(uint n = 0; n < Bc; n++){
                    pv += sS[row * Bc + n] * sV[n * head_dim + k];
                }
                sO[row * head_dim + k] = exp(m_old - m_i) * sO[row * head_dim + k] + pv;
            }
            __syncthreads();   
        }   
        if(laneId%2==0){
            L[By *(num_heads * seqlen) + Bx * seqlen + blockIdx.z * Br + row] = m_i + log(l_i);
        }
        __syncthreads();
        for(uint k = col_start_O; k < col_start_O + (head_dim/2); k++){
            sO[row * head_dim + k]/=l_i;
        }
        __syncthreads();
        for(uint i = tid * 4; i < Br * head_dim; i += blockDim.x * 4){
            const uint row = i / head_dim;
            const uint col = i % head_dim;

            float4 val = {sO[i], sO[i+1], sO[i+2], sO[i+3]};
            reinterpret_cast<float4*>(O_tile + row * stride + col)[0] = val;
        }

        
    }
