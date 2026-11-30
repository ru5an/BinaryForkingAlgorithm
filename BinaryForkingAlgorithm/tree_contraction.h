#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

/**
 * Лінійна функція виду f(x) = a * x + b у точному 64-бітному модульному кільці.
 * Використовується для акумуляції частково згорнутих арифметичних операцій
 * під час виконання паралельного стиснення дерев (операція rake).
 */
struct LinearFunc {
    uint64_t a = 1;
    uint64_t b = 0;

    int64_t eval(int64_t x) const {
        return static_cast<int64_t>(a * static_cast<uint64_t>(x) + b);
    }

    static LinearFunc compose(const LinearFunc& outer, const LinearFunc& inner) {
        return LinearFunc{
            outer.a * inner.a,
            outer.a * inner.b + outer.b
        };
    }

    std::string to_string() const;
};

/**
 * Вузол бінарного дерева арифметичного виразу для паралельного стиснення.
 * Кожна внутрішня вершина має рівно двох нащадків (left, right).
 */
struct TreeNode {
    int id = -1;
    std::string name;
    bool is_leaf = false;
    char op = 0;          // '+', '-', '*' для внутрішніх вершин
    int64_t value = 0;    // числове значення для листків

    int parent = -1;
    int left = -1;
    int right = -1;
    bool is_left_child = false;

    int priority = -1;    // випадковий пріоритет листка у [0, n-1]
    int M = -1;           // максимальне число (найнижчий пріоритет) у піддереві
    int L = -1;           // мітка спарювання L(v) = min(M(left), M(right))

    LinearFunc func;      // накопичена функція f_v(x) = a*x + b
    std::atomic<int> remaining_deps{0};

    TreeNode() = default;

    TreeNode(TreeNode&& other) noexcept
        : id(other.id),
          name(std::move(other.name)),
          is_leaf(other.is_leaf),
          op(other.op),
          value(other.value),
          parent(other.parent),
          left(other.left),
          right(other.right),
          is_left_child(other.is_left_child),
          priority(other.priority),
          M(other.M),
          L(other.L),
          func(other.func),
          remaining_deps(other.remaining_deps.load(std::memory_order_relaxed)) {}

    TreeNode& operator=(TreeNode&& other) noexcept {
        if (this != &other) {
            id = other.id;
            name = std::move(other.name);
            is_leaf = other.is_leaf;
            op = other.op;
            value = other.value;
            parent = other.parent;
            left = other.left;
            right = other.right;
            is_left_child = other.is_left_child;
            priority = other.priority;
            M = other.M;
            L = other.L;
            func = other.func;
            remaining_deps.store(other.remaining_deps.load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        }
        return *this;
    }

    TreeNode(const TreeNode&) = delete;
    TreeNode& operator=(const TreeNode&) = delete;
};

/**
 * Статистика та результат виконання паралельного стиснення дерева.
 */
struct ContractionStats {
    int64_t result = 0;
    int surviving_leaf_id = -1;
    LinearFunc final_func;
    double label_time_ms = 0.0;
    double contract_time_ms = 0.0;
    int initial_ready_count = 0;
    int total_rakes = 0;
};

/**
 * Послідовне (ітеративне, без ризику переповнення стеку) обчислення виразу
 * для верифікації коректності та порівняльного аналізу.
 */
int64_t evaluate_sequential(const std::vector<TreeNode>& nodes, int root_id);

/**
 * Асинхронне паралельне стиснення бінарного дерева на базі моделі бінарного
 * розгалуження (Blelloch et al., розд. 8) із використанням Intel TBB.
 *
 * УВАГА: модифікує вказівники parent/left/right і поля func у векторі nodes.
 */
ContractionStats parallel_tree_contraction(
    std::vector<TreeNode>& nodes,
    int root_id,
    const std::vector<int>& leaf_ids,
    bool assign_random_priorities,
    uint64_t seed = 42,
    bool trace = false);
