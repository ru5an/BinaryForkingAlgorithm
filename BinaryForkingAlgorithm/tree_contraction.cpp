#include "tree_contraction.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>

std::string LinearFunc::to_string() const {
    int64_t sa = static_cast<int64_t>(a);
    int64_t sb = static_cast<int64_t>(b);

    if (sa == 0) {
        return std::to_string(sb);
    }

    std::string term;
    if (sa == 1) {
        term = "x";
    } else if (sa == -1) {
        term = "-x";
    } else {
        term = std::to_string(sa) + "x";
    }

    if (sb == 0) {
        return term;
    }
    if (sb > 0) {
        return term + " + " + std::to_string(sb);
    }
    uint64_t abs_b = 0ULL - b;
    return term + " - " + std::to_string(abs_b);
}

int64_t evaluate_sequential(const std::vector<TreeNode>& nodes, int root_id) {
    if (root_id < 0 || root_id >= static_cast<int>(nodes.size())) {
        throw std::invalid_argument("Некоректний ідентифікатор кореня дерева.");
    }

    std::vector<int> s1;
    std::vector<int> postorder;
    s1.reserve(nodes.size());
    postorder.reserve(nodes.size());

    s1.push_back(root_id);
    while (!s1.empty()) {
        int v = s1.back();
        s1.pop_back();
        postorder.push_back(v);
        if (!nodes[v].is_leaf) {
            if (nodes[v].left != -1) s1.push_back(nodes[v].left);
            if (nodes[v].right != -1) s1.push_back(nodes[v].right);
        }
    }

    std::vector<uint64_t> val(nodes.size(), 0);
    for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
        int v = *it;
        if (nodes[v].is_leaf) {
            val[v] = static_cast<uint64_t>(nodes[v].value);
        } else {
            uint64_t lv = val[nodes[v].left];
            uint64_t rv = val[nodes[v].right];
            switch (nodes[v].op) {
                case '+': val[v] = lv + rv; break;
                case '-': val[v] = lv - rv; break;
                case '*': val[v] = lv * rv; break;
                default: throw std::runtime_error("Невідома арифметична операція.");
            }
        }
    }
    return static_cast<int64_t>(val[root_id]);
}

namespace {

inline LinearFunc build_step_func(char op, const LinearFunc& parent_func, int64_t leaf_val, bool leaf_is_left) {
    uint64_t av = parent_func.a;
    uint64_t bv = parent_func.b;
    uint64_t c = static_cast<uint64_t>(leaf_val);

    switch (op) {
        case '+':
            return LinearFunc{av, av * c + bv};
        case '*':
            return LinearFunc{av * c, bv};
        case '-':
            if (leaf_is_left) {
                return LinearFunc{0ULL - av, av * c + bv};
            }
            return LinearFunc{av, bv - av * c};
        default:
            throw std::runtime_error("Невідома арифметична операція у вузлі.");
    }
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Ітеративне (безпечне для стеку) обчислення M(v) і L(v) на піддереві
void compute_M_L_iterative(std::vector<TreeNode>& nodes, int subroot) {
    std::vector<int> s1;
    std::vector<int> postorder;
    s1.reserve(256);
    postorder.reserve(256);

    s1.push_back(subroot);
    while (!s1.empty()) {
        int v = s1.back();
        s1.pop_back();
        postorder.push_back(v);
        if (!nodes[v].is_leaf) {
            if (nodes[v].left != -1) s1.push_back(nodes[v].left);
            if (nodes[v].right != -1) s1.push_back(nodes[v].right);
        }
    }

    for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
        int v = *it;
        if (nodes[v].is_leaf) {
            nodes[v].M = nodes[v].priority;
            nodes[v].L = nodes[v].priority;
        } else {
            int64_t lm = nodes[nodes[v].left].M;
            int64_t rm = nodes[nodes[v].right].M;
            nodes[v].M = std::max(lm, rm);
            nodes[v].L = std::min(lm, rm);
        }
    }
}

// Гібридне паралельне обчислення M(v) і L(v): parallel_invoke на верхніх рівнях,
// ітеративний обхід нижче порогу глибини (захист від переповнення стеку на ланцюгах)
void compute_M_L_hybrid(std::vector<TreeNode>& nodes, int v, int depth, int max_parallel_depth) {
    if (nodes[v].is_leaf) {
        nodes[v].M = nodes[v].priority;
        nodes[v].L = nodes[v].priority;
        return;
    }
    if (depth >= max_parallel_depth) {
        compute_M_L_iterative(nodes, v);
        return;
    }

    int l = nodes[v].left;
    int r = nodes[v].right;
    tbb::parallel_invoke(
        [&]() { compute_M_L_hybrid(nodes, l, depth + 1, max_parallel_depth); },
        [&]() { compute_M_L_hybrid(nodes, r, depth + 1, max_parallel_depth); }
    );
    int64_t lm = nodes[l].M;
    int64_t rm = nodes[r].M;
    nodes[v].M = std::max(lm, rm);
    nodes[v].L = std::min(lm, rm);
}

} // namespace

// ============================================================================
// ОПТИМІЗОВАНА РЕАЛІЗАЦІЯ У МОДЕЛІ БІНАРНОГО РОЗГАЛУЖЕННЯ:
// - Паралельна генерація унікальних 63-бітних випадкових пріоритетів O(1) спану
//   замість послідовного std::shuffle
// - Гібридне паралельне обчислення міток M(v) і L(v) через tbb::parallel_invoke
// - Усунення послідовного збирання вектора initial_ready
// - Локальні лічильники операцій rake у кожному блоці (прибрано конкуренцію
//   на глобальному атомарному rake_counter)
// ============================================================================
ContractionStats parallel_tree_contraction(
    std::vector<TreeNode>& nodes,
    int root_id,
    const std::vector<int>& leaf_ids,
    bool assign_random_priorities,
    uint64_t seed,
    bool trace) {
    const int num_nodes = static_cast<int>(nodes.size());
    const int num_leaves = static_cast<int>(leaf_ids.size());

    ContractionStats stats;
    if (num_leaves == 0 || root_id < 0 || root_id >= num_nodes) {
        throw std::invalid_argument("Порожнє дерево або некоректний корінь.");
    }

    // 1. Паралельна ініціалізація орієнтації нащадків і лінійних функцій
    tbb::parallel_for(tbb::blocked_range<int>(0, num_nodes, 4096), [&](const tbb::blocked_range<int>& r) {
        for (int i = r.begin(); i != r.end(); ++i) {
            nodes[i].func = LinearFunc{1, 0};
            nodes[i].remaining_deps.store(0, std::memory_order_relaxed);
            if (!nodes[i].is_leaf) {
                int l = nodes[i].left;
                int r_ch = nodes[i].right;
                if (l != -1) {
                    nodes[l].parent = i;
                    nodes[l].is_left_child = true;
                }
                if (r_ch != -1) {
                    nodes[r_ch].parent = i;
                    nodes[r_ch].is_left_child = false;
                }
            }
        }
    });
    nodes[root_id].parent = -1;
    nodes[root_id].is_left_child = false;

    if (num_leaves == 1) {
        nodes[root_id].priority = 0;
        nodes[root_id].M = 0;
        nodes[root_id].L = 0;
        stats.surviving_leaf_id = root_id;
        stats.final_func = nodes[root_id].func;
        stats.result = stats.final_func.eval(nodes[root_id].value);
        return stats;
    }

    // 2. Паралельне призначення унікальних випадкових пріоритетів (без std::shuffle)
    if (assign_random_priorities) {
        tbb::parallel_for(tbb::blocked_range<int>(0, num_leaves, 4096), [&](const tbb::blocked_range<int>& r) {
            for (int i = r.begin(); i != r.end(); ++i) {
                uint64_t h = splitmix64(seed ^ static_cast<uint64_t>(i));
                // 39 випадкових старших бітів + 24 молодші біти індексу гарантують унікальність
                int64_t pri = static_cast<int64_t>((h & 0x7FFFFFFFFF000000ULL) | (static_cast<uint64_t>(i) & 0xFFFFFFULL));
                nodes[leaf_ids[i]].priority = pri;
            }
        });
    }

    auto t_label_start = std::chrono::steady_clock::now();

    // 3. Гібридне паралельне обчислення міток M(v) і L(v)
    int max_par_depth = (num_nodes >= 4096) ? 6 : 0;
    compute_M_L_hybrid(nodes, root_id, 0, max_par_depth);

    // 4. Паралельна ініціалізація залежностей та маркування початково готових вузлів
    std::vector<uint8_t> is_ready(static_cast<size_t>(num_nodes), 0);
    std::atomic<int> ready_counter{0};

    tbb::parallel_for(tbb::blocked_range<int>(0, num_nodes, 4096), [&](const tbb::blocked_range<int>& r) {
        int local_ready = 0;
        for (int i = r.begin(); i != r.end(); ++i) {
            if (nodes[i].is_leaf) continue;
            int deps = 0;
            int p = nodes[i].parent;
            int l = nodes[i].left;
            int rc = nodes[i].right;
            int64_t my_L = nodes[i].L;
            if (p != -1 && !nodes[p].is_leaf && nodes[p].L < my_L) ++deps;
            if (l != -1 && !nodes[l].is_leaf && nodes[l].L < my_L) ++deps;
            if (rc != -1 && !nodes[rc].is_leaf && nodes[rc].L < my_L) ++deps;
            nodes[i].remaining_deps.store(deps, std::memory_order_relaxed);
            if (deps == 0) {
                is_ready[i] = 1;
                ++local_ready;
            }
        }
        if (local_ready > 0) {
            ready_counter.fetch_add(local_ready, std::memory_order_relaxed);
        }
    });

    auto t_label_end = std::chrono::steady_clock::now();
    stats.label_time_ms = std::chrono::duration<double, std::milli>(t_label_end - t_label_start).count();
    stats.initial_ready_count = ready_counter.load(std::memory_order_relaxed);

    if (trace) {
        std::cout << "\n--- Етап розмітки дерева (мітки M(v), L(v) та залежності) ---\n";
        for (int i = 0; i < num_nodes; ++i) {
            if (!nodes[i].is_leaf) {
                int deps = nodes[i].remaining_deps.load(std::memory_order_relaxed);
                std::cout << "  Вузол " << nodes[i].name
                          << " ('" << nodes[i].op << "')"
                          << " | M = " << nodes[i].M
                          << " | L = " << nodes[i].L
                          << " | deps = " << deps
                          << (deps == 0 ? " -> ГОТОВИЙ ДО СТАРТУ" : " -> відкладений")
                          << "\n";
            }
        }
        std::cout << "--- Початок асинхронного паралельного стиснення (rake) ---\n";
    }

    std::atomic<int> rake_counter{0};
    std::atomic<int> final_leaf{-1};
    std::mutex trace_mutex;

    auto t_contract_start = std::chrono::steady_clock::now();

    // 5. Асинхронне стиснення без глобальних бар'єрів та без конкуренції за rake_counter
    tbb::parallel_for(tbb::blocked_range<int>(0, num_nodes, 4096), [&](const tbb::blocked_range<int>& r) {
        int local_rakes = 0;
        for (int idx = r.begin(); idx != r.end(); ++idx) {
            if (!is_ready[idx]) continue;

            int curr = idx;
            while (curr != -1) {
                int l = nodes[curr].left;
                int rc = nodes[curr].right;

                int leaf = -1;
                int sibling = -1;
                bool leaf_is_left = false;

                if (l != -1 && nodes[l].is_leaf && nodes[l].priority == nodes[curr].L) {
                    leaf = l;
                    sibling = rc;
                    leaf_is_left = true;
                } else {
                    assert(rc != -1 && nodes[rc].is_leaf && nodes[rc].priority == nodes[curr].L);
                    leaf = rc;
                    sibling = l;
                    leaf_is_left = false;
                }

                int64_t leaf_val = nodes[leaf].func.eval(nodes[leaf].value);
                LinearFunc step_g = build_step_func(nodes[curr].op, nodes[curr].func, leaf_val, leaf_is_left);
                nodes[sibling].func = LinearFunc::compose(step_g, nodes[sibling].func);

                int p = nodes[curr].parent;
                nodes[sibling].parent = p;
                nodes[sibling].is_left_child = nodes[curr].is_left_child;
                if (p != -1) {
                    if (nodes[curr].is_left_child) {
                        nodes[p].left = sibling;
                    } else {
                        nodes[p].right = sibling;
                    }
                }

                bool has_internal_p = (p != -1 && !nodes[p].is_leaf);
                bool has_internal_s = (!nodes[sibling].is_leaf);

                int next_node = -1;
                if (has_internal_p && has_internal_s) {
                    next_node = (nodes[p].L < nodes[sibling].L) ? p : sibling;
                } else if (has_internal_p) {
                    next_node = p;
                } else if (has_internal_s) {
                    next_node = sibling;
                } else {
                    final_leaf.store(sibling, std::memory_order_release);
                }

                if (trace) {
                    std::lock_guard<std::mutex> lock(trace_mutex);
                    std::cout << "  [rake] Вузол " << nodes[curr].name
                              << " ('" << nodes[curr].op << "', L=" << nodes[curr].L << ")"
                              << " згортає листок " << nodes[leaf].name
                              << " (значення=" << leaf_val << ", p=" << nodes[leaf].priority << ")"
                              << " -> сусід " << nodes[sibling].name
                              << " отримує f(x) = " << nodes[sibling].func.to_string();
                    if (next_node != -1) {
                        std::cout << " | перехід до " << nodes[next_node].name << "\n";
                    } else {
                        std::cout << " | стиснення завершено\n";
                    }
                }

                ++local_rakes;

                if (next_node == -1) {
                    break;
                }

                int prev_deps = nodes[next_node].remaining_deps.fetch_sub(1, std::memory_order_acq_rel);
                curr = (prev_deps == 1) ? next_node : -1;
            }
        }
        if (local_rakes > 0) {
            rake_counter.fetch_add(local_rakes, std::memory_order_relaxed);
        }
    });

    auto t_contract_end = std::chrono::steady_clock::now();
    stats.contract_time_ms = std::chrono::duration<double, std::milli>(t_contract_end - t_contract_start).count();
    stats.total_rakes = rake_counter.load(std::memory_order_relaxed);

    int survivor = final_leaf.load(std::memory_order_acquire);
    assert(survivor != -1 && nodes[survivor].is_leaf && nodes[survivor].priority == nodes[root_id].M);

    stats.surviving_leaf_id = survivor;
    stats.final_func = nodes[survivor].func;
    stats.result = stats.final_func.eval(nodes[survivor].value);
    return stats;
}
