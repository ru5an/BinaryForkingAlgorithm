#include "parallel_sorting.h"

#include <cmath>
#include <algorithm>
#include <chrono>
#include <random>
#include <memory>

#include <tbb/tbb.h>

uint64_t hash_combine(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void comparison_sort(std::vector<int>& A, const SortConfig& config) {
    size_t n = A.size();


    if (n <= config.threshold) {
        std::sort(A.begin(), A.end());
        return;
    }

    while (true) {
        size_t sample_size = static_cast<size_t>(std::floor(std::cbrt(n) * std::log2(static_cast<double>(n))));
        if (sample_size == 0) sample_size = 1;

        std::vector<int> samples;
        std::mt19937 generator(static_cast<unsigned int>(std::chrono::system_clock::now().time_since_epoch().count()));
        std::uniform_int_distribution<size_t> distribution(0, n - 1);

        for (size_t i = 0; i < sample_size; ++i) {
            samples.push_back(A[distribution(generator)]);
        }

        std::sort(samples.begin(), samples.end());

        size_t num_pivots = static_cast<size_t>(std::floor(std::cbrt(n)));
        if (num_pivots == 0) num_pivots = 1;

        std::vector<int> pivots;
        size_t step = static_cast<size_t>(std::floor(std::log2(static_cast<double>(n))));
        for (size_t i = step - 1; i < samples.size(); i += step) {
            if (pivots.size() < num_pivots) pivots.push_back(samples[i]);
        }

        size_t num_buckets = pivots.size() + 1;
        size_t bucket_capacity = 2 * config.c1 * config.r * (static_cast<size_t>(std::ceil(std::pow(static_cast<double>(n), 2.0 / 3.0))));

        auto slots_occupied = std::make_unique<std::atomic<bool>[]>(num_buckets * bucket_capacity);
        tbb::parallel_for(size_t(0), num_buckets * bucket_capacity, [&](size_t i) {
            slots_occupied[i].store(false, std::memory_order_relaxed);
            });

        std::vector<int> flat_buckets_data(num_buckets * bucket_capacity);

        std::atomic<bool> failed(false);

        size_t max_retries = config.c2 * static_cast<size_t>(std::ceil(std::log2(static_cast<double>(n))));

        tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
            for (size_t i = r.begin(); i != r.end(); ++i) {
                size_t b_idx = std::upper_bound(pivots.begin(), pivots.end(), A[i]) - pivots.begin();

                bool placed = false;
                size_t seed = hash_combine(i);
                for (size_t retry = 0; retry < max_retries; ++retry) {
                    seed = hash_combine(seed + retry);
                    size_t pos = seed % bucket_capacity;
                    size_t global_idx = b_idx * bucket_capacity + pos;

                    if (!slots_occupied[global_idx].exchange(true, std::memory_order_acquire)) {
                        flat_buckets_data[global_idx] = A[i];
                        placed = true;
                        break;
                    }
                }
                if (!placed) failed.store(true);
            }
            });

        if (failed.load()) {
            continue;
        }

        std::vector<std::vector<int>> clean_buckets(num_buckets);

        tbb::parallel_for(size_t(0), num_buckets, [&](size_t i) {
            clean_buckets[i].reserve(bucket_capacity / 2);
            for (size_t j = 0; j < bucket_capacity; ++j) {
                if (slots_occupied[i * bucket_capacity + j].load(std::memory_order_relaxed)) {
                    clean_buckets[i].push_back(flat_buckets_data[i * bucket_capacity + j]);
                }
            }
            });

        tbb::parallel_for(size_t(0), num_buckets, [&](size_t i) {
            if (!clean_buckets[i].empty()) comparison_sort(clean_buckets[i], config);
            });

        size_t offset = 0;
        for (const auto& b : clean_buckets) {
            std::copy(b.begin(), b.end(), A.begin() + offset);
            offset += b.size();
        }
        break;
    }
}