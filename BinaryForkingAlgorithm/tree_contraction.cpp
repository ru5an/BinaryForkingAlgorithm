#include "tree_contraction.h"

#include <tbb/parallel_for.h>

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

    // Ітеративний постфіксний обхід (explicit stack), безпечний для вироджених ланцюгів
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
                case '+':
                    val[v] = lv + rv;
                    break;
                case '-':
                    val[v] = lv - rv;
                    break;
                case '*':
                    val[v] = lv * rv;
                    break;
                default:
                    throw std::runtime_error("Невідома арифметична операція.");
            }
        }
    }
    return static_cast<int64_t>(val[root_id]);
}

namespace {

LinearFunc build_step_func(char op, const LinearFunc& parent_func, int64_t leaf_val, bool leaf_is_left) {
    uint64_t av = parent_func.a;
    uint64_t bv = parent_func.b;
    uint64_t c = static_cast<uint64_t>(leaf_val);

    switch (op) {
        case '+':
            // av * (c + u) + bv = av * u + (av * c + bv)
            return LinearFunc{av, av * c + bv};
        case '*':
            // av * (c * u) + bv = (av * c) * u + bv
            return LinearFunc{av * c, bv};
        case '-':
            if (leaf_is_left) {
                // av * (c - u) + bv = (-av) * u + (av * c + bv)
                return LinearFunc{0ULL - av, av * c + bv};
            }
            // av * (u - c) + bv = av * u + (bv - av * c)
            return LinearFunc{av, bv - av * c};
        default:
            throw std::runtime_error("Невідома арифметична операція у вузлі.");
    }
}

} // namespace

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

    // 1. Ініціалізація орієнтації нащадків (left/right) та функцій вузлів
    tbb::parallel_for(0, num_nodes, [&](int i) {
        nodes[i].func = LinearFunc{1, 0};
        nodes[i].remaining_deps.store(0, std::memory_order_relaxed);
        if (!nodes[i].is_leaf) {
            int l = nodes[i].left;
            int r = nodes[i].right;
            if (l != -1) {
                nodes[l].parent = i;
                nodes[l].is_left_child = true;
            }
            if (r != -1) {
                nodes[r].parent = i;
                nodes[r].is_left_child = false;
            }
        }
    });
    nodes[root_id].parent = -1;
    nodes[root_id].is_left_child = false;

    // Вироджений тривіальний випадок: дерево складається з одного листка
    if (num_leaves == 1) {
        nodes[root_id].priority = 0;
        nodes[root_id].M = 0;
        nodes[root_id].L = 0;
        stats.surviving_leaf_id = root_id;
        stats.final_func = nodes[root_id].func;
        stats.result = stats.final_func.eval(nodes[root_id].value);
        return stats;
    }

    // 2. Призначення пріоритетів листкам (0 .. num_leaves - 1)
    if (assign_random_priorities) {
        std::vector<int> perm(num_leaves);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937_64 rng(seed);
        std::shuffle(perm.begin(), perm.end(), rng);

        tbb::parallel_for(0, num_leaves, [&](int i) {
            nodes[leaf_ids[i]].priority = perm[i];
        });
    }

    auto t_label_start = std::chrono::steady_clock::now();

    // 3. Обчислення міток M(v) і L(v) (ітеративний postorder без ризику переповнення стеку)
    std::vector<int> s1;
    std::vector<int> postorder;
    s1.reserve(num_nodes);
    postorder.reserve(num_nodes);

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

    for (auto it = postorder.rbegin(); it != postorder.rend(); ++it) {
        int v = *it;
        if (nodes[v].is_leaf) {
            nodes[v].M = nodes[v].priority;
            nodes[v].L = nodes[v].priority;
        } else {
            int lm = nodes[nodes[v].left].M;
            int rm = nodes[nodes[v].right].M;
            nodes[v].M = std::max(lm, rm);
            nodes[v].L = std::min(lm, rm);
        }
    }

    // 4. Паралельна ініціалізація лічильників залежностей (до 3 сусідніх внутрішніх вузлів)
    tbb::parallel_for(0, num_nodes, [&](int i) {
        if (nodes[i].is_leaf) return;
        int deps = 0;
        int p = nodes[i].parent;
        int l = nodes[i].left;
        int r = nodes[i].right;
        if (p != -1 && !nodes[p].is_leaf && nodes[p].L < nodes[i].L) ++deps;
        if (l != -1 && !nodes[l].is_leaf && nodes[l].L < nodes[i].L) ++deps;
        if (r != -1 && !nodes[r].is_leaf && nodes[r].L < nodes[i].L) ++deps;
        nodes[i].remaining_deps.store(deps, std::memory_order_relaxed);
    });

    auto t_label_end = std::chrono::steady_clock::now();
    stats.label_time_ms = std::chrono::duration<double, std::milli>(t_label_end - t_label_start).count();

    // Збираємо початково готові вершини (локальні мінімуми мітки L)
    std::vector<int> initial_ready;
    for (int i = 0; i < num_nodes; ++i) {
        if (!nodes[i].is_leaf && nodes[i].remaining_deps.load(std::memory_order_relaxed) == 0) {
            initial_ready.push_back(i);
        }
    }
    stats.initial_ready_count = static_cast<int>(initial_ready.size());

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

    // 5. Асинхронне стиснення без глобальних бар'єрів синхронізації
    tbb::parallel_for(0, static_cast<int>(initial_ready.size()), [&](int idx) {
        int curr = initial_ready[idx];
        while (curr != -1) {
            int l = nodes[curr].left;
            int r = nodes[curr].right;

            int leaf = -1;
            int sibling = -1;
            bool leaf_is_left = false;

            if (l != -1 && nodes[l].is_leaf && nodes[l].priority == nodes[curr].L) {
                leaf = l;
                sibling = r;
                leaf_is_left = true;
            } else {
                assert(r != -1 && nodes[r].is_leaf && nodes[r].priority == nodes[curr].L);
                leaf = r;
                sibling = l;
                leaf_is_left = false;
            }

            // Локальне згортання листка (rake)
            int64_t leaf_val = nodes[leaf].func.eval(nodes[leaf].value);
            LinearFunc step_g = build_step_func(nodes[curr].op, nodes[curr].func, leaf_val, leaf_is_left);
            nodes[sibling].func = LinearFunc::compose(step_g, nodes[sibling].func);

            // Переприв'язка вцілілого сусіда замість видаленого вузла curr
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

            // Визначення сусіднього внутрішнього вузла з меншою міткою L для активації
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
                // Останнє згортання: в дереві залишився єдиний листок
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

            rake_counter.fetch_add(1, std::memory_order_relaxed);

            if (next_node == -1) {
                break;
            }

            // Локальний консенсус без блокувань: останній прибулий потік продовжує підйом
            int prev_deps = nodes[next_node].remaining_deps.fetch_sub(1, std::memory_order_acq_rel);
            if (prev_deps == 1) {
                curr = next_node;
            } else {
                curr = -1;
            }
        }
    });

    auto t_contract_end = std::chrono::steady_clock::now();
    stats.contract_time_ms = std::chrono::duration<double, std::milli>(t_contract_end - t_contract_start).count();
    stats.total_rakes = rake_counter.load(std::memory_order_relaxed);

    int survivor = final_leaf.load(std::memory_order_acquire);
    assert(survivor != -1 && nodes[survivor].is_leaf && nodes[survivor].priority == num_leaves - 1);

    stats.surviving_leaf_id = survivor;
    stats.final_func = nodes[survivor].func;
    stats.result = stats.final_func.eval(nodes[survivor].value);
    return stats;
}
