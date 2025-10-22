#include "common.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(stmt)                                                     \
    do {                                                                     \
        cudaError_t err = (stmt);                                            \
        if (err != cudaSuccess) {                                            \
            throw std::runtime_error(std::string("CUDA error: ") +           \
                                     cudaGetErrorString(err));               \
        }                                                                    \
    } while (0)

#define MAX_SHARED_SIG_LEN 4096

// ----------------------------------
// HYPER-OPTIMIZED kernel
// ----------------------------------
__global__
void hyper_optimized_kernel(const char* __restrict__ sample,
                             int sample_len,
                             const char* __restrict__ sample_qual,
                             const char* __restrict__ sig,
                             int sig_len,
                             int* __restrict__ match_positions,
                             int* __restrict__ match_scores,
                             int* __restrict__ match_count,
                             int max_matches)
{
    __shared__ char shared_sig[MAX_SHARED_SIG_LEN];
    
    int total_windows = sample_len - sig_len + 1;
    if (total_windows <= 0) return;

    // Load signature into shared memory cooperatively
    if (sig_len <= MAX_SHARED_SIG_LEN) {
        for (int i = threadIdx.x; i < sig_len; i += blockDim.x) {
            shared_sig[i] = sig[i];
        }
        __syncthreads();
    }

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // OPTIMIZATION: Process multiple windows per thread if we have excess threads
    int stride = gridDim.x * blockDim.x;
    
    for (int window_pos = tid; window_pos < total_windows; window_pos += stride) {
        const char* s_ptr = sample + window_pos;
        const char* q_ptr = sample_qual + window_pos;
        const char* sig_ptr = (sig_len <= MAX_SHARED_SIG_LEN) ? shared_sig : sig;

        // OPTIMIZATION 1: First character early exit
        {
            char first_s = s_ptr[0];
            char first_g = sig_ptr[0];
            if (first_g != 'N' && first_s != 'N' && first_s != first_g) {
                continue;
            }
        }

        // OPTIMIZATION 2: Check every 4th character first (sampling)
        bool potential_match = true;
        if (sig_len > 8) {
            for (int j = 0; j < sig_len; j += 4) {
                char s = s_ptr[j];
                char g = sig_ptr[j];
                if (g != 'N' && s != 'N' && s != g) {
                    potential_match = false;
                    break;
                }
            }
            if (!potential_match) continue;
        }

        // OPTIMIZATION 3: Full check with warp-level early exit
        bool mismatch = false;
        
        if (sig_len <= 16) {
            // Tiny signatures - fully unrolled
            #pragma unroll
            for (int j = 0; j < 16 && j < sig_len; ++j) {
                char s = s_ptr[j];
                char g = sig_ptr[j];
                if (g != 'N' && s != 'N' && s != g) {
                    mismatch = true;
                    break;
                }
            }
        } else {
            // Regular check with unroll hint
            #pragma unroll 8
            for (int j = 0; j < sig_len; ++j) {
                char s = s_ptr[j];
                char g = sig_ptr[j];
                if (g != 'N' && s != 'N' && s != g) {
                    mismatch = true;
                    break;
                }
            }
        }

        if (mismatch) continue;

        // OPTIMIZATION 4: Fast quality sum with vectorization hints
        int sum = 0;
        
        if (sig_len <= 32) {
            #pragma unroll
            for (int j = 0; j < 32 && j < sig_len; ++j) {
                int phred = static_cast<int>(q_ptr[j]) - 33;
                phred = max(phred, 0);  // Use max instead of if
                sum += phred;
            }
        } else {
            #pragma unroll 8
            for (int j = 0; j < sig_len; ++j) {
                int phred = static_cast<int>(q_ptr[j]) - 33;
                phred = max(phred, 0);
                sum += phred;
            }
        }

        // Store result
        int index = atomicAdd(match_count, 1);
        if (index < max_matches) {
            match_positions[index] = window_pos;
            match_scores[index] = sum;
        }
    }
}

// Helper: pack strings
static void pack_strings(const std::vector<std::string>& input,
                         std::vector<char>& flat,
                         std::vector<int>& offsets,
                         std::vector<int>& lengths)
{
    size_t n = input.size();
    offsets.resize(n);
    lengths.resize(n);

    size_t total = 0;
    for (const auto& s : input) total += s.size();
    flat.resize(total);

    size_t cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        const std::string& s = input[i];
        offsets[i] = static_cast<int>(cursor);
        lengths[i] = static_cast<int>(s.size());
        std::memcpy(flat.data() + cursor, s.data(), s.size());
        cursor += s.size();
    }
}

// Main entry point - AGGRESSIVE KERNEL OPTIMIZATIONS
void runMatcher(const std::vector<klibpp::KSeq>& samples,
                const std::vector<klibpp::KSeq>& signatures,
                std::vector<MatchResult>& matches)
{
    matches.clear();

    if (samples.empty() || signatures.empty()) {
        return;
    }

    std::vector<std::string> sample_names, sample_seqs, sample_quals;
    sample_names.reserve(samples.size());
    sample_seqs.reserve(samples.size());
    sample_quals.reserve(samples.size());

    for (const auto& s : samples) {
        sample_names.push_back(s.name);
        sample_seqs.push_back(s.seq);
        if (!s.qual.empty() && s.qual.size() == s.seq.size()) {
            sample_quals.push_back(s.qual);
        } else {
            std::string q(s.seq.size(), '!');
            sample_quals.push_back(std::move(q));
        }
    }

    std::vector<std::string> sig_names, sig_seqs;
    sig_names.reserve(signatures.size());
    sig_seqs.reserve(signatures.size());
    for (const auto& g : signatures) {
        sig_names.push_back(g.name);
        sig_seqs.push_back(g.seq);
    }

    std::vector<char> h_samples_flat, h_quals_flat, h_sigs_flat;
    std::vector<int>  h_s_offsets, h_s_lengths, h_q_offsets, h_q_lengths, h_g_offsets, h_g_lengths;

    pack_strings(sample_seqs, h_samples_flat, h_s_offsets, h_s_lengths);
    pack_strings(sample_quals, h_quals_flat,  h_q_offsets, h_q_lengths);
    pack_strings(sig_seqs,    h_sigs_flat,    h_g_offsets, h_g_lengths);

    if (h_samples_flat.empty() || h_sigs_flat.empty()) {
        return;
    }

    char *d_samples = nullptr, *d_quals = nullptr, *d_sigs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_samples, h_samples_flat.size()));
    CUDA_CHECK(cudaMalloc(&d_quals,   h_quals_flat.size()));
    CUDA_CHECK(cudaMalloc(&d_sigs,    h_sigs_flat.size()));

    CUDA_CHECK(cudaMemcpy(d_samples, h_samples_flat.data(), h_samples_flat.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_quals,   h_quals_flat.data(),   h_quals_flat.size(),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sigs,    h_sigs_flat.data(),    h_sigs_flat.size(),    cudaMemcpyHostToDevice));

    int max_possible_matches = 0;
    for (size_t si = 0; si < samples.size(); ++si) {
        for (size_t gi = 0; gi < signatures.size(); ++gi) {
            int s_len = h_s_lengths[si];
            int g_len = h_g_lengths[gi];
            if (g_len <= s_len && g_len > 0) {
                int total_windows = s_len - g_len + 1;
                if (total_windows > max_possible_matches) {
                    max_possible_matches = total_windows;
                }
            }
        }
    }

    int *d_match_positions = nullptr;
    int *d_match_scores = nullptr;
    int *d_match_count = nullptr;
    
    CUDA_CHECK(cudaMalloc(&d_match_positions, max_possible_matches * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_match_scores, max_possible_matches * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_match_count, sizeof(int)));

    int *h_positions = nullptr;
    int *h_scores = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_positions, max_possible_matches * sizeof(int)));
    CUDA_CHECK(cudaMallocHost(&h_scores, max_possible_matches * sizeof(int)));

    // OPTIMIZATION: Get device properties to choose optimal block size
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int max_threads_per_block = prop.maxThreadsPerBlock;

    for (size_t si = 0; si < samples.size(); ++si) {
        const int s_off = h_s_offsets[si];
        const int s_len = h_s_lengths[si];
        const int q_off = h_q_offsets[si];
        const int q_len = h_q_lengths[si];

        if (s_len == 0) continue;

        long long hash_sum = 0;
        for (int i = 0; i < q_len; ++i) {
            int phred = static_cast<int>(h_quals_flat[q_off + i]) - 33;
            if (phred < 0) phred = 0;
            hash_sum += phred;
        }
        int integrity = static_cast<int>( (hash_sum % 97 + 97) % 97 );

        for (size_t gi = 0; gi < signatures.size(); ++gi) {
            const int g_off = h_g_offsets[gi];
            const int g_len = h_g_lengths[gi];

            if (g_len > s_len || g_len == 0) continue;

            int total_windows = s_len - g_len + 1;
            CUDA_CHECK(cudaMemset(d_match_count, 0, sizeof(int)));

            // OPTIMIZATION: Adaptive block size based on workload
            int block;
            int grid;
            
            if (total_windows < 256) {
                // Small workload - use smaller blocks to reduce wasted threads
                block = 128;
                grid = 1;
            } else if (total_windows < 10000) {
                // Medium workload
                block = 512;
                grid = (total_windows + block - 1) / block;
            } else {
                // Large workload - maximize occupancy
                block = min(1024, max_threads_per_block);
                // Use fewer blocks and let threads process multiple windows
                grid = min((total_windows + block - 1) / block, 65535);
            }
            
            if (grid <= 0) continue;

            hyper_optimized_kernel<<<grid, block>>>(
                d_samples + s_off, s_len,
                d_quals   + q_off,
                d_sigs    + g_off, g_len,
                d_match_positions,
                d_match_scores,
                d_match_count,
                max_possible_matches
            );
            CUDA_CHECK(cudaGetLastError());

            int h_match_count = 0;
            CUDA_CHECK(cudaMemcpy(&h_match_count, d_match_count, sizeof(int), cudaMemcpyDeviceToHost));

            if (h_match_count > 0) {
                if (h_match_count > max_possible_matches) {
                    h_match_count = max_possible_matches;
                }

                CUDA_CHECK(cudaMemcpy(h_positions, d_match_positions, 
                                     h_match_count * sizeof(int), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_scores, d_match_scores, 
                                     h_match_count * sizeof(int), cudaMemcpyDeviceToHost));

                for (int i = 0; i < h_match_count; ++i) {
                    MatchResult r;
                    r.sample_name = sample_names[si];
                    r.signature_name = sig_names[gi];
                    
                    double score = static_cast<double>(h_scores[i]) / static_cast<double>(g_len);
                    r.match_score = score;
                    r.integrity_hash = integrity;
                    
                    matches.push_back(r);
                }
            }
        }
    }

    CUDA_CHECK(cudaFree(d_match_positions));
    CUDA_CHECK(cudaFree(d_match_scores));
    CUDA_CHECK(cudaFree(d_match_count));
    CUDA_CHECK(cudaFreeHost(h_positions));
    CUDA_CHECK(cudaFreeHost(h_scores));
    
    CUDA_CHECK(cudaFree(d_samples));
    CUDA_CHECK(cudaFree(d_quals));
    CUDA_CHECK(cudaFree(d_sigs));
}

