#ifndef RANDOM_PERMUTATION_H
#define RANDOM_PERMUTATION_H

#include <atomic>
#include <cstdint>
#include <vector>

/**
 * Вузол бінарного дерева залежностей для паралельного алгоритму
 * випадкових перестановок (адаптація алгоритму Кнута).
 */
struct PermNode {
    int id = 0;
    int h_val = 0;
    int parent = -1;
    int left_child = -1;
    int right_child = -1;
    mutable std::atomic_flag ts_flag = ATOMIC_FLAG_INIT;
    int expected_children = 0;

    PermNode() = default;

    PermNode(PermNode&& other) noexcept
        : id(other.id),
          h_val(other.h_val),
          parent(other.parent),
          left_child(other.left_child),
          right_child(other.right_child),
          expected_children(other.expected_children) {}

    PermNode& operator=(PermNode&& other) noexcept {
        if (this != &other) {
            id = other.id;
            h_val = other.h_val;
            parent = other.parent;
            left_child = other.left_child;
            right_child = other.right_child;
            expected_children = other.expected_children;
            ts_flag.clear();
        }
        return *this;
    }

    PermNode(const PermNode&) = delete;
    PermNode& operator=(const PermNode&) = delete;
};

/**
 * Спрямоване ребро графа залежностей (src -> dest).
 */
struct PermEdge {
    int dest;
    int src;
};

/**
 * Паралельно будує бінарне дерево залежностей для випадкових переходів h_i in [0, i].
 */
void build_dependency_tree(int n, std::vector<PermNode>& nodes);

/**
 * Виконує асинхронні операції обміну від листків до кореня дерева залежностей
 * без глобальних бар'єрів (синхронізація через атомарний прапорець test-and-set).
 */
void execute_random_permutation(int n, const std::vector<PermNode>& nodes, std::vector<int>& A);

/**
 * Класичний послідовний алгоритм тасування Кнута (еталон для порівняння).
 */
void sequential_knuth_shuffle(std::vector<int>& A, uint64_t seed);

/**
 * Виводить побудоване дерево залежностей перестановок у консоль.
 */
void print_permutation_tree(const std::vector<PermNode>& nodes);

#endif
