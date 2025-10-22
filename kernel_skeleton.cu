#include "kseq/kseq.h"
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

#ifndef MAX_SHARED_SIG_LEN
#define MAX_SHARED_SIG_LEN 4096
#endif

#ifndef BATCH_SIZE
#define BATCH_SIZE 1024
#endif

// ----------------------------------
// Kernel: one thread per (sample_in_batch, signature)
// Inside each thread: scan all windows, keep best by
// (sum of Phred, tie → rightmost start). Write best_sum (or -1 if none).
// ----------------------------------
__global__
void pair_scan_kernel(const char* __restrict__ samples_flat,
                      const char* __restrict__ quals_flat,
                      const int*  __restrict__ s_offsets,
                      const int*  __restrict__ s_lengths,
                      int num_samples_batch,

                      const char* __restrict__ sigs_flat,
                      const int*  __restrict__ g_offsets,
                      const int*  __restrict__ g_lengths,
                      int num_sigs,

                      int* __restrict__ out_best_sum)  // len = num_samples_batch * num_sigs
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_pairs = num_samples_batch * num_sigs;
    if (tid >= total_pairs) return;

    const int bi = tid / num_sigs;   // sample index within batch
    const int gi = tid % num_sigs;   // signature index

    const int s_off = s_offsets[bi];
    const int s_len = s_lengths[bi];
    const int g_off = g_offsets[gi];
    const int g_len = g_lengths[gi];

    if (g_len <= 0 || s_len <= 0 || g_len > s_len) {
        out_best_sum[tid] = -1;
        return;
    }

    const char* s_base = samples_flat + s_off;
    const char* q_base = quals_flat   + s_off;  // quals flattened in the same order/lengths
    const char* g_base = sigs_flat    + g_off;

    // Optional: stage signature into shared memory (per-block), when it fits
    __shared__ char shared_sig[MAX_SHARED_SIG_LEN];
    const char* sig_ptr = g_base;

    // To safely share across all threads in block for potentially different gi,
    // we only use shared memory if ALL threads in the block target the same signature.
    // In this thread-per-pair model, threads in a block likely span multiple gi,
    // so we conservatively skip shared-caching unless num_sigs == 1.
    if (num_sigs == 1 && g_len <= MAX_SHARED_SIG_LEN) {
        for (int i = threadIdx.x; i < g_len; i += blockDim.x) shared_sig[i] = g_base[i];
        __syncthreads();
        sig_ptr = shared_sig;
    }

    const int total_windows = s_len - g_len + 1;

    int best_sum   = -1;
    int best_start = -1;

    // Full sequential scan of windows for this (sample, signature) pair
    for (int start = 0; start < total_windows; ++start) {
        const char* s_ptr = s_base + start;
        const char* q_ptr = q_base + start;

        // Quick first-char reject
        {
            const char s0 = s_ptr[0];
            const char g0 = sig_ptr[0];
            if (g0 != 'N' && s0 != 'N' && s0 != g0) continue;
        }

        // Optional sampled check for long signatures
        bool ok = true;
        if (g_len > 8) {
            #pragma unroll 4
            for (int j = 0; j < g_len; j += 4) {
                const char s = s_ptr[j];
                const char g = sig_ptr[j];
                if (g != 'N' && s != 'N' && s != g) { ok = false; break; }
            }
            if (!ok) continue;
        }

        // Full compare with 'N' wildcard
        #pragma unroll 8
        for (int j = 0; j < g_len; ++j) {
            const char s = s_ptr[j];
            const char g = sig_ptr[j];
            if (g != 'N' && s != 'N' && s != g) { ok = false; break; }
        }
        if (!ok) continue;

        // Sum Phred over window (clamp at 0)
        int sum = 0;
        #pragma unroll 8
        for (int j = 0; j < g_len; ++j) {
            int phred = int(q_ptr[j]) - 33;
            if (phred < 0) phred = 0;
            sum += phred;
        }

        // Keep best by (sum desc, start desc)
        if (sum > best_sum || (sum == best_sum && start > best_start)) {
            best_sum   = sum;
            best_start = start;
        }
    }

    out_best_sum[tid] = best_sum;  // -1 means "no match for this pair"
}

// ----------------------
// Host helper: pack strings
// ----------------------
static void pack_strings(const std::vector<std::string>& input,
                         std::vector<char>& flat,
                         std::vector<int>& offsets,
                         std::vector<int>& lengths)
{
    const size_t n = input.size();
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

// ----------------------
// Main entry point (host)
// ----------------------
void runMatcher(const std::vector<klibpp::KSeq>& samples,
                const std::vector<klibpp::KSeq>& signatures,
                std::vector<MatchResult>& matches)
{
    matches.clear();
    if (samples.empty() || signatures.empty()) return;

    // Extract names/seqs/quals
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
            sample_quals.emplace_back(s.seq.size(), '!'); // '!' => Phred 0
        }
    }

    std::vector<std::string> sig_names, sig_seqs;
    sig_names.reserve(signatures.size());
    sig_seqs.reserve(signatures.size());
    for (const auto& g : signatures) {
        sig_names.push_back(g.name);
        sig_seqs.push_back(g.seq);
    }

    // Pack signatures once and copy to device (resident)
    std::vector<char> h_sigs_flat;
    std::vector<int>  h_g_offsets, h_g_lengths;
    pack_strings(sig_seqs, h_sigs_flat, h_g_offsets, h_g_lengths);

    char *d_sigs = nullptr;
    int  *d_g_offsets = nullptr, *d_g_lengths = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sigs,      h_sigs_flat.size()));
    CUDA_CHECK(cudaMalloc(&d_g_offsets, h_g_offsets.size()  * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_g_lengths, h_g_lengths.size()  * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_sigs,      h_sigs_flat.data(), h_sigs_flat.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g_offsets, h_g_offsets.data(), h_g_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g_lengths, h_g_lengths.data(), h_g_lengths.size() * sizeof(int), cudaMemcpyHostToDevice));

    // We’ll process samples in batches; for convenience, precompute integrity hashes on host
    std::vector<int> integrity_hash(samples.size(), 0);
    for (size_t i = 0; i < samples.size(); ++i) {
        long long sum = 0;
        for (char qc : sample_quals[i]) {
            int phred = int(qc) - 33;
            if (phred < 0) phred = 0;
            sum += phred;
        }
        integrity_hash[i] = int((sum % 97 + 97) % 97);
    }

    matches.reserve(samples.size()); // at most one per sample (only if matched)

    // Batch loop
    const int num_sigs = static_cast<int>(signatures.size());
    for (size_t batch_start = 0; batch_start < samples.size(); batch_start += BATCH_SIZE) {
        const size_t batch_end = std::min(batch_start + size_t(BATCH_SIZE), samples.size());
        const int batch_len = static_cast<int>(batch_end - batch_start);

        // Slice this batch’s names/seqs/quals
        std::vector<std::string> batch_seqs;  batch_seqs.reserve(batch_len);
        std::vector<std::string> batch_quals; batch_quals.reserve(batch_len);

        for (size_t i = batch_start; i < batch_end; ++i) {
            batch_seqs.push_back(sample_seqs[i]);
            batch_quals.push_back(sample_quals[i]);
        }

        // Pack batch samples and quals, and copy to device
        std::vector<char> h_samples_flat, h_quals_flat;
        std::vector<int>  h_s_offsets, h_s_lengths;
        pack_strings(batch_seqs,  h_samples_flat, h_s_offsets, h_s_lengths);
        pack_strings(batch_quals, h_quals_flat,  h_s_offsets /*reuse index structure*/, h_s_lengths /*reuse*/);

        char *d_samples = nullptr, *d_quals = nullptr;
        int  *d_s_offsets = nullptr, *d_s_lengths = nullptr;
        CUDA_CHECK(cudaMalloc(&d_samples,   h_samples_flat.size()));
        CUDA_CHECK(cudaMalloc(&d_quals,     h_quals_flat.size()));
        CUDA_CHECK(cudaMalloc(&d_s_offsets, h_s_offsets.size()  * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_s_lengths, h_s_lengths.size()  * sizeof(int)));

        CUDA_CHECK(cudaMemcpy(d_samples,   h_samples_flat.data(), h_samples_flat.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_quals,     h_quals_flat.data(),   h_quals_flat.size(),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_offsets, h_s_offsets.data(),    h_s_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_lengths, h_s_lengths.data(),    h_s_lengths.size() * sizeof(int), cudaMemcpyHostToDevice));

        // Output buffer: best_sum per (sample_in_batch, signature)
        const int total_pairs = batch_len * num_sigs;
        int *d_best_sums = nullptr;
        CUDA_CHECK(cudaMalloc(&d_best_sums, total_pairs * sizeof(int)));

        // Launch kernel: thread-per-pair
        const int threadsPerBlock = 256;
        int blocks = (total_pairs + threadsPerBlock - 1) / threadsPerBlock;
        if (blocks <= 0) blocks = 1;
        if (blocks > 65535) blocks = 65535;

        pair_scan_kernel<<<blocks, threadsPerBlock>>>(
            d_samples, d_quals, d_s_offsets, d_s_lengths, batch_len,
            d_sigs, d_g_offsets, d_g_lengths, num_sigs,
            d_best_sums
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // Bring back best sums for the batch
        std::vector<int> h_best_sums(total_pairs);
        CUDA_CHECK(cudaMemcpy(h_best_sums.data(), d_best_sums, total_pairs * sizeof(int), cudaMemcpyDeviceToHost));

        // For each sample in batch, pick the best signature (avg Phred; tie → lexicographic by name)
        for (int bi = 0; bi < batch_len; ++bi) {
            double best_score = -1.0;
            int    best_sig   = -1;

            for (int gi = 0; gi < num_sigs; ++gi) {
                const int best_sum = h_best_sums[bi * num_sigs + gi];
                if (best_sum < 0) continue; // no match for this pair

                const int g_len = h_g_lengths[gi];
                const double avg = double(best_sum) / double(g_len);

                if (avg > best_score) {
                    best_score = avg;
                    best_sig   = gi;
                } else if (avg == best_score && best_sig >= 0) {
                    if (sig_names[gi] < sig_names[best_sig]) best_sig = gi;
                }
            }

            if (best_sig >= 0) {
                const size_t global_sample_idx = batch_start + size_t(bi);
                MatchResult r;
                r.sample_name    = sample_names[global_sample_idx];
                r.signature_name = sig_names[best_sig];
                r.match_score    = best_score;
                r.integrity_hash = integrity_hash[global_sample_idx];
                matches.push_back(std::move(r));
            }
            // else: this sample had no matching signature → emit nothing
        }

        // Free batch device buffers
        CUDA_CHECK(cudaFree(d_best_sums));
        CUDA_CHECK(cudaFree(d_samples));
        CUDA_CHECK(cudaFree(d_quals));
        CUDA_CHECK(cudaFree(d_s_offsets));
        CUDA_CHECK(cudaFree(d_s_lengths));
    }

    // Free resident signature buffers
    CUDA_CHECK(cudaFree(d_sigs));
    CUDA_CHECK(cudaFree(d_g_offsets));
    CUDA_CHECK(cudaFree(d_g_lengths));
}

