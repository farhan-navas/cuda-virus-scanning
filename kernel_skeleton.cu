#include "common.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <cctype>

#define CUDA_CHECK(stmt)                                                     \
    do {                                                                     \
        cudaError_t err = (stmt);                                            \
        if (err != cudaSuccess) {                                            \
            throw std::runtime_error(std::string("CUDA error: ") +           \
                                     cudaGetErrorString(err));               \
        }                                                                    \
    } while (0)

// Device helper: case-insensitive character comparison
__device__ __forceinline__
char to_upper(char c) {
    if (c >= 'a' && c <= 'z') {
        return c - ('a' - 'A');
    }
    return c;
}

// ----------------------------------
// Device kernel: best window per pair
// ----------------------------------
// We use a 64-bit "key" to encode (sum, start_pos) so atomicMax picks the best:
// key = ((uint64_t)(sum + 1) << 32) | (uint64_t)(0xFFFFFFFF - start_pos)
// The inverted start_pos ensures that in case of tie (same sum), EARLIER position wins
__global__
void best_window_kernel(const char* __restrict__ sample,
                        int sample_len,
                        const char* __restrict__ sample_qual,
                        const char* __restrict__ sig,
                        int sig_len,
                        unsigned long long* __restrict__ best_key_out)
{
    int total_windows = sample_len - sig_len + 1;
    if (total_windows <= 0) {
        return;
    }

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_windows) return;

    // Check if the window starting at tid is an exact match,
    // considering 'N' as a wildcard (i.e., mismatch only when both are not 'N' and letters differ)
    // Now with case-insensitive comparison
    const char* s_ptr = sample + tid;
    const char* q_ptr = sample_qual + tid;

    bool mismatch = false;
    // Early-exit loop
    for (int j = 0; j < sig_len; ++j) {
        char s = to_upper(s_ptr[j]);
        char g = to_upper(sig[j]);
        if (g != 'N' && s != 'N' && s != g) {
            mismatch = true;
            break;
        }
    }

    if (mismatch) return;

    // Compute sum of Phred scores (Phred = qual_char - 33) over the window
    int sum = 0;
    for (int j = 0; j < sig_len; ++j) {
        // Quality is Sanger-encoded. Clamp at 0+ if needed
        int phred = static_cast<int>(q_ptr[j]) - 33;
        if (phred < 0) phred = 0;
        sum += phred;
    }

    // Invert start_pos so that in case of tie (same sum), earlier position wins
    unsigned long long key = ( (static_cast<unsigned long long>(sum + 1) << 32) |
                               static_cast<unsigned long long>(0xFFFFFFFF - tid) );

    // AtomicMax across all windows
    atomicMax(best_key_out, key);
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

// Main entry point (host)
void runMatcher(const std::vector<klibpp::KSeq>& samples,
                const std::vector<klibpp::KSeq>& signatures,
                std::vector<MatchResult>& matches)
{
    matches.clear();
    // Don't pre-size - we'll only add samples that have matches

    if (samples.empty() || signatures.empty()) {
        return; // Nothing to match
    }

    // Host-side: pull out names, sequences, quals for packing
    std::vector<std::string> sample_names, sample_seqs, sample_quals;
    sample_names.reserve(samples.size());
    sample_seqs.reserve(samples.size());
    sample_quals.reserve(samples.size());

    for (const auto& s : samples) {
        sample_names.push_back(s.name);
        sample_seqs.push_back(s.seq);
        // If a sample has no qual for any reason, provide an all-zero quality string (defensive)
        if (!s.qual.empty() && s.qual.size() == s.seq.size()) {
            sample_quals.push_back(s.qual);
        } else {
            std::string q(s.seq.size(), '!'); // '!' = 0 in Phred+33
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

    // Pack them into flat arrays
    std::vector<char> h_samples_flat, h_quals_flat, h_sigs_flat;
    std::vector<int>  h_s_offsets, h_s_lengths, h_q_offsets, h_q_lengths, h_g_offsets, h_g_lengths;

    pack_strings(sample_seqs, h_samples_flat, h_s_offsets, h_s_lengths);
    pack_strings(sample_quals, h_quals_flat,  h_q_offsets, h_q_lengths);
    pack_strings(sig_seqs,    h_sigs_flat,    h_g_offsets, h_g_lengths);

    // Safety check
    if (h_samples_flat.empty() || h_sigs_flat.empty()) {
        return;
    }

    // Device buffers for sample & qual & signatures (flat)
    char *d_samples = nullptr, *d_quals = nullptr, *d_sigs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_samples, h_samples_flat.size()));
    CUDA_CHECK(cudaMalloc(&d_quals,   h_quals_flat.size()));
    CUDA_CHECK(cudaMalloc(&d_sigs,    h_sigs_flat.size()));

    CUDA_CHECK(cudaMemcpy(d_samples, h_samples_flat.data(), h_samples_flat.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_quals,   h_quals_flat.data(),   h_quals_flat.size(),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sigs,    h_sigs_flat.data(),    h_sigs_flat.size(),    cudaMemcpyHostToDevice));

    // For each sample: compute integrity hash (CPU), then scan signatures (GPU) and pick best
    for (size_t si = 0; si < samples.size(); ++si) {
        const int s_off = h_s_offsets[si];
        const int s_len = h_s_lengths[si];
        const int q_off = h_q_offsets[si];
        const int q_len = h_q_lengths[si]; // should equal s_len

        // Skip empty samples
        if (s_len == 0) {
            continue;
        }

        // Integrity hash: sum of all Phred in the whole sample, mod 97
        long long hash_sum = 0;
        for (int i = 0; i < q_len; ++i) {
            int phred = static_cast<int>(h_quals_flat[q_off + i]) - 33;
            if (phred < 0) phred = 0;
            hash_sum += phred;
        }
        int integrity = static_cast<int>( (hash_sum % 97 + 97) % 97 );

        // Track the best signature for this sample
        double best_score = -1.0;
        int    best_sig_idx = -1;

        for (size_t gi = 0; gi < signatures.size(); ++gi) {
            const int g_off = h_g_offsets[gi];
            const int g_len = h_g_lengths[gi];

            // Early skip if signature longer than sample or empty
            if (g_len > s_len || g_len == 0) {
                continue;
            }

            // Allocate a single 64-bit "best key" on device for this (sample, signature) pair
            unsigned long long *d_best_key = nullptr;
            CUDA_CHECK(cudaMalloc(&d_best_key, sizeof(unsigned long long)));
            CUDA_CHECK(cudaMemset(d_best_key, 0, sizeof(unsigned long long))); // 0 means "no match seen yet"

            // Launch: one thread per window start
            int total_windows = s_len - g_len + 1;
            int block = 256;
            int grid  = (total_windows + block - 1) / block;
            
            if (grid <= 0 || total_windows <= 0) {
                CUDA_CHECK(cudaFree(d_best_key));
                continue;
            }

            best_window_kernel<<<grid, block>>>(
                d_samples + s_off, s_len,
                d_quals   + q_off,
                d_sigs    + g_off, g_len,
                d_best_key
            );
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            // Copy back the best result
            unsigned long long h_best_key = 0;
            CUDA_CHECK(cudaMemcpy(&h_best_key, d_best_key, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_best_key));

            if (h_best_key == 0ULL) {
                // no exact match found for this signature in this sample
                continue;
            }

            // Decode key (remember we inverted start_pos)
            unsigned int start_inverted = static_cast<unsigned int>(h_best_key & 0xFFFFFFFFULL);
            unsigned int start = 0xFFFFFFFF - start_inverted; // Undo inversion
            unsigned int sum_p1 = static_cast<unsigned int>(h_best_key >> 32);
            int best_sum = static_cast<int>(sum_p1) - 1; // undo "+1"

            // Compute average Phred over the window
            double score = static_cast<double>(best_sum) / static_cast<double>(g_len);

            // Pick best signature for sample; tie-break by lexicographic signature name
            if (score > best_score) {
                best_score = score;
                best_sig_idx = static_cast<int>(gi);
            } else if (score == best_score && best_sig_idx >= 0) {
                if (sig_names[gi] < sig_names[best_sig_idx]) {
                    best_sig_idx = static_cast<int>(gi);
                }
            }
        }

        // Only add result if a match was found
        if (best_sig_idx >= 0) {
            MatchResult r;
            r.sample_name = sample_names[si];
            r.signature_name = sig_names[best_sig_idx];
            r.match_score = best_score;
            r.integrity_hash = integrity;
            matches.push_back(std::move(r));
        }
        // If no match found (best_sig_idx < 0), don't add anything to matches vector
    }

    // Cleanup device buffers
    CUDA_CHECK(cudaFree(d_samples));
    CUDA_CHECK(cudaFree(d_quals));
    CUDA_CHECK(cudaFree(d_sigs));
}

