#include "parallel_sorting.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

// ============================================================================
// ОПТИМІЗОВАНА РЕАЛІЗАЦІЯ У МОДЕЛІ БІНАРНОГО РОЗГАЛУЖЕННЯ (Sample Sort):
// - Зберігає рекурсивне розбиття на n^(1/3) + 1 кошиків за випадковими зразками
// - Замінює 24x розріджений буфер і атомарні колізії на кеш-локальний
//   підрахунок блокових гістограм + префіксні зміщення + щільний буфер розміру n
// - Рекурсія працює по суміжних діапазонах вказівників без зайвих алокацій
// ============================================================================
namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

void sample_sort_range(int* data, int* scratch, size_t n, const SortConfig& config, uint64_t seed) {
    if (n <= config.threshold) {
        std::sort(data, data + n);
        return;
    }

    // 1. Відбір n^(1/3) * log2(n) випадкових зразків та виділення n^(1/3) опорних елементів
    double log2_n = std::log2(static_cast<double>(n));
    size_t sample_size = static_cast<size_t>(std::floor(std::cbrt(static_cast<double>(n)) * log2_n));
    if (sample_size == 0) sample_size = 1;

    std::vector<int> samples(sample_size);
    uint64_t rng_state = splitmix64(seed ^ n);
    for (size_t i = 0; i < sample_size; ++i) {
        rng_state = splitmix64(rng_state);
        samples[i] = data[rng_state % n];
    }
    std::sort(samples.begin(), samples.end());

    size_t num_pivots = static_cast<size_t>(std::floor(std::cbrt(static_cast<double>(n))));
    if (num_pivots == 0) num_pivots = 1;
    size_t step = std::max<size_t>(1, static_cast<size_t>(std::floor(log2_n)));

    std::vector<int> pivots;
    pivots.reserve(num_pivots);
    for (size_t i = step - 1; i < samples.size() && pivots.size() < num_pivots; i += step) {
        pivots.push_back(samples[i]);
    }
    // Захист від виродженого випадку однакових опорних (усі елементи майже рівні)
    pivots.erase(std::unique(pivots.begin(), pivots.end()), pivots.end());
    if (pivots.empty()) {
        std::sort(data, data + n);
        return;
    }

    const size_t num_buckets = pivots.size() + 1;

    // 2. Блокове розбиття для безконфліктного підрахунку локальних гістограм
    const size_t block_size = 4096;
    const size_t num_blocks = (n + block_size - 1) / block_size;
    std::vector<uint16_t> bucket_ids(n);
    std::vector<size_t> hist(num_blocks * num_buckets, 0);

    tbb::parallel_for(size_t(0), num_blocks, [&](size_t blk) {
        size_t start = blk * block_size;
        size_t end = std::min(start + block_size, n);
        size_t* local_hist = hist.data() + blk * num_buckets;
        const int* p_beg = pivots.data();
        const int* p_end = p_beg + pivots.size();

        for (size_t i = start; i < end; ++i) {
            size_t b = static_cast<size_t>(std::upper_bound(p_beg, p_end, data[i]) - p_beg);
            bucket_ids[i] = static_cast<uint16_t>(b);
            ++local_hist[b];
        }
    });

    // 3. Обчислення префіксних зміщень для кожного кошика і кожного блоку
    std::vector<size_t> bucket_offsets(num_buckets + 1, 0);
    size_t running = 0;
    for (size_t b = 0; b < num_buckets; ++b) {
        bucket_offsets[b] = running;
        for (size_t blk = 0; blk < num_blocks; ++blk) {
            size_t c = hist[blk * num_buckets + b];
            hist[blk * num_buckets + b] = running;
            running += c;
        }
    }
    bucket_offsets[num_buckets] = running;

    // 4. Паралельне розкладання елементів у щільний буфер scratch без атомарних операцій
    tbb::parallel_for(size_t(0), num_blocks, [&](size_t blk) {
        size_t start = blk * block_size;
        size_t end = std::min(start + block_size, n);
        size_t* local_pos = hist.data() + blk * num_buckets;

        for (size_t i = start; i < end; ++i) {
            size_t b = bucket_ids[i];
            scratch[local_pos[b]++] = data[i];
        }
    });

    // 5. Перенесення ущільнених кошиків назад у data (паралельно) та рекурсивне сортування
    tbb::parallel_for(size_t(0), num_buckets, [&](size_t b) {
        size_t b_start = bucket_offsets[b];
        size_t b_len = bucket_offsets[b + 1] - b_start;
        if (b_len == 0) return;

        std::memcpy(data + b_start, scratch + b_start, b_len * sizeof(int));
        if (b_len > 1 && b_len < n) {
            sample_sort_range(data + b_start, scratch + b_start, b_len, config, seed ^ (b * 0x9e3779b97f4a7c15ULL));
        } else if (b_len == n) {
            // Усі елементи потрапили в один кошик
            std::sort(data + b_start, data + b_start + b_len);
        }
    });
}

} // namespace

void comparison_sort(std::vector<int>& A, const SortConfig& config) {
    size_t n = A.size();
    if (n <= config.threshold) {
        std::sort(A.begin(), A.end());
        return;
    }

    std::vector<int> scratch(n);
    uint64_t seed = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    sample_sort_range(A.data(), scratch.data(), n, config, seed);
}
