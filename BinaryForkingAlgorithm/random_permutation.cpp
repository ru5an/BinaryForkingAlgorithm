#include "random_permutation.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_scan.h>
#include <tbb/parallel_sort.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <utility>

// ============================================================================
// ОПТИМІЗОВАНА РЕАЛІЗАЦІЯ У МОДЕЛІ БІНАРНОГО РОЗГАЛУЖЕННЯ:
// - Лінійне паралельне напівсортування O(n) через підрахунок + parallel_scan
//   замість порівняльного tbb::parallel_sort O(n log n)
// - Швидкий неупереджений генератор SplitMix64 (thread_local)
// - Поріг зернистості (n <= 2048) для уникнення накладних витрат на малих n
// ============================================================================
namespace {

struct FastSplitMix64 {
    uint64_t state;

    explicit FastSplitMix64(uint64_t seed) : state(seed) {}

    inline uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Неупереджена генерація у діапазоні [0, bound - 1]
    inline int uniform(int bound) {
        uint64_t m = static_cast<uint64_t>(bound);
        uint64_t threshold = (0ULL - m) % m;
        uint64_t x;
        do {
            x = next();
        } while (x < threshold);
        return static_cast<int>(x % m);
    }
};

FastSplitMix64& thread_rng() {
    thread_local FastSplitMix64 rng(
        (static_cast<uint64_t>(std::random_device{}()) << 32) ^
        static_cast<uint64_t>(std::random_device{}()));
    return rng;
}

constexpr int kPermSeqThreshold = 2048;

} // namespace

void build_dependency_tree(int n, std::vector<PermNode>& nodes) {
    nodes.resize(static_cast<size_t>(n));
    if (n <= 0) return;

    // Швидкий послідовний шлях нижче порогу атомізації n_base
    if (n <= kPermSeqThreshold) {
        auto& rng = thread_rng();
        std::vector<int> counts(static_cast<size_t>(n), 0);
        int total_edges = 0;

        for (int i = 0; i < n; ++i) {
            nodes[i].id = i;
            nodes[i].parent = -1;
            nodes[i].left_child = -1;
            nodes[i].right_child = -1;
            nodes[i].ts_flag.clear();
            int h = (i == 0) ? 0 : rng.uniform(i + 1);
            nodes[i].h_val = h;
            if (h != i) {
                ++counts[h];
                ++total_edges;
            }
        }

        std::vector<int> offsets(static_cast<size_t>(n) + 1, 0);
        for (int i = 0; i < n; ++i) {
            offsets[i + 1] = offsets[i] + counts[i];
        }

        std::vector<int> write_pos = offsets;
        std::vector<int> grouped_src(static_cast<size_t>(total_edges));
        for (int i = 0; i < n; ++i) {
            int h = nodes[i].h_val;
            if (h != i) {
                grouped_src[write_pos[h]++] = i;
            }
        }

        for (int dest = 0; dest < n; ++dest) {
            int start = offsets[dest];
            int end = offsets[dest + 1];
            if (start == end) continue;
            // При послідовному проході src вже відсортовані за зростанням
            nodes[dest].left_child = grouped_src[start];
            nodes[grouped_src[start]].parent = dest;
            for (int k = start; k + 1 < end; ++k) {
                nodes[grouped_src[k]].right_child = grouped_src[k + 1];
                nodes[grouped_src[k + 1]].parent = grouped_src[k];
            }
        }

        for (int i = 0; i < n; ++i) {
            nodes[i].expected_children = (nodes[i].left_child != -1) + (nodes[i].right_child != -1);
        }
        return;
    }

    // Паралельне лінійне напівсортування O(n) роботи та O(log n) спану
    std::vector<int> counts(static_cast<size_t>(n), 0);

    // 1. Ініціалізація вузлів, генерація переходів та підрахунок розмірів груп
    tbb::parallel_for(tbb::blocked_range<int>(0, n, 4096), [&](const tbb::blocked_range<int>& r) {
        auto& rng = thread_rng();
        for (int i = r.begin(); i != r.end(); ++i) {
            nodes[i].id = i;
            nodes[i].parent = -1;
            nodes[i].left_child = -1;
            nodes[i].right_child = -1;
            nodes[i].ts_flag.clear();
            int h = (i == 0) ? 0 : rng.uniform(i + 1);
            nodes[i].h_val = h;
            if (h != i) {
                std::atomic_ref<int>(counts[h]).fetch_add(1, std::memory_order_relaxed);
            }
        }
    });

    // 2. Паралельна префіксна сума (O(n) роботи, O(log n) спану у моделі БР)
    std::vector<int> offsets(static_cast<size_t>(n) + 1, 0);
    int total_edges = tbb::parallel_scan(
        tbb::blocked_range<int>(0, n, 8192),
        0,
        [&](const tbb::blocked_range<int>& r, int sum, bool is_final_scan) -> int {
            int temp = sum;
            for (int i = r.begin(); i != r.end(); ++i) {
                if (is_final_scan) {
                    offsets[i] = temp;
                }
                temp += counts[i];
            }
            return temp;
        },
        [](int left, int right) -> int { return left + right; }
    );
    offsets[n] = total_edges;

    // 3. Паралельне розкидання ребер по групах (лінійне групування за dest)
    std::vector<int> write_pos(offsets.begin(), offsets.begin() + n);
    std::vector<int> grouped_src(static_cast<size_t>(total_edges));

    tbb::parallel_for(tbb::blocked_range<int>(0, n, 4096), [&](const tbb::blocked_range<int>& r) {
        for (int i = r.begin(); i != r.end(); ++i) {
            int h = nodes[i].h_val;
            if (h != i) {
                int pos = std::atomic_ref<int>(write_pos[h]).fetch_add(1, std::memory_order_relaxed);
                grouped_src[pos] = i;
            }
        }
    });

    // 4. Локальне впорядкування малих груп та паралельне зв'язування дерева
    tbb::parallel_for(tbb::blocked_range<int>(0, n, 4096), [&](const tbb::blocked_range<int>& r) {
        for (int dest = r.begin(); dest != r.end(); ++dest) {
            int start = offsets[dest];
            int end = offsets[dest + 1];
            int len = end - start;
            if (len == 0) continue;
            if (len > 1) {
                std::sort(grouped_src.begin() + start, grouped_src.begin() + end);
            }
            int first_src = grouped_src[start];
            nodes[dest].left_child = first_src;
            nodes[first_src].parent = dest;
            for (int k = start; k + 1 < end; ++k) {
                int curr_s = grouped_src[k];
                int next_s = grouped_src[k + 1];
                nodes[curr_s].right_child = next_s;
                nodes[next_s].parent = curr_s;
            }
        }
    });

    // 5. Обчислення лічильників очікуваних нащадків
    tbb::parallel_for(tbb::blocked_range<int>(0, n, 4096), [&](const tbb::blocked_range<int>& r) {
        for (int i = r.begin(); i != r.end(); ++i) {
            nodes[i].expected_children = (nodes[i].left_child != -1) + (nodes[i].right_child != -1);
        }
    });
}

void execute_random_permutation(int n, const std::vector<PermNode>& nodes, std::vector<int>& A) {
    auto process_leaf = [&](int i) {
        if (nodes[i].expected_children != 0) return;
        int curr_idx = i;
        while (true) {
            int h = nodes[curr_idx].h_val;
            if (curr_idx != h) {
                std::swap(A[curr_idx], A[h]);
            }
            int p_idx = nodes[curr_idx].parent;
            if (p_idx == -1) {
                break;
            }
            if (nodes[p_idx].expected_children == 1) {
                curr_idx = p_idx;
            } else {
                bool already_set = nodes[p_idx].ts_flag.test_and_set(std::memory_order_acq_rel);
                if (!already_set) {
                    break;
                }
                curr_idx = p_idx;
            }
        }
    };

    if (n <= kPermSeqThreshold) {
        for (int i = 0; i < n; ++i) {
            process_leaf(i);
        }
        return;
    }

    tbb::parallel_for(tbb::blocked_range<int>(0, n, 4096), [&](const tbb::blocked_range<int>& r) {
        for (int i = r.begin(); i != r.end(); ++i) {
            process_leaf(i);
        }
    });
}

void sequential_knuth_shuffle(std::vector<int>& A, uint64_t seed) {
    std::mt19937 rng(static_cast<unsigned int>(seed));
    for (int i = static_cast<int>(A.size()) - 1; i > 0; --i) {
        std::uniform_int_distribution<int> dist(0, i);
        int j = dist(rng);
        std::swap(A[i], A[j]);
    }
}

namespace {

void print_perm_subtree(
    const std::vector<PermNode>& nodes,
    int idx,
    const std::string& prefix,
    bool is_last,
    bool is_root) {
    if (idx == -1) return;

    if (!is_root) {
        std::cout << prefix << (is_last ? "└── " : "├── ");
    } else {
        std::cout << "  ";
    }
    std::cout << "[" << nodes[idx].id << "] (ціль h=" << nodes[idx].h_val << ")\n";

    std::vector<int> children;
    if (nodes[idx].left_child != -1) children.push_back(nodes[idx].left_child);
    if (nodes[idx].right_child != -1) children.push_back(nodes[idx].right_child);

    std::string next_prefix = is_root ? "  " : (prefix + (is_last ? "    " : "│   "));
    for (size_t i = 0; i < children.size(); ++i) {
        print_perm_subtree(nodes, children[i], next_prefix, i + 1 == children.size(), false);
    }
}

} // namespace

void print_permutation_tree(const std::vector<PermNode>& nodes) {
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].parent == -1) {
            print_perm_subtree(nodes, static_cast<int>(i), "", true, true);
        }
    }
}
