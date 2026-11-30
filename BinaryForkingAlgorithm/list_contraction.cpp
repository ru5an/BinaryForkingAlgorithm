#include "list_contraction.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>

#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

// ============================================================================
// ОПТИМІЗОВАНА РЕАЛІЗАЦІЯ У МОДЕЛІ БІНАРНОГО РОЗГАЛУЖЕННЯ:
// - Прибрано tbb::concurrent_vector і tbb::task_group на кожен вузол
// - Прямий tbb::parallel_for із контролем зернистості (blocked_range)
// - Детермінований запис лівого/правого нащадка (child1/child2) без CAS
// - Двофазне розгортання expand_ranks через parallel_invoke з порогом глибини
// - Швидкий SplitMix64 для унікальних пріоритетів
// ============================================================================
void link_nodes(Node* first, Node* second) {
    if (first) {
        first->next = second;
    }
    if (second) {
        second->prev = first;
    }
}

namespace {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t get_pri(const Node* v) {
    return (v == nullptr) ? std::numeric_limits<uint64_t>::max() : v->priority;
}

void expand_ranks_seq(Node* root) {
    // Ітеративний обхід піддерева без рекурсії стеку та накладних витрат TBB
    std::vector<Node*> stack;
    stack.reserve(64);
    stack.push_back(root);

    while (!stack.empty()) {
        Node* curr = stack.back();
        stack.pop_back();

        Node* c1 = curr->child1.load(std::memory_order_relaxed);
        Node* c2 = curr->child2.load(std::memory_order_relaxed);

        if (c1) {
            c1->rank_next = c1->saved_next ? (c1->saved_next->rank_next + c1->saved_weight_next) : c1->saved_weight_next;
            c1->rank_prev = c1->saved_prev ? (c1->saved_prev->rank_prev + c1->saved_weight_prev) : c1->saved_weight_prev;
            stack.push_back(c1);
        }
        if (c2) {
            c2->rank_next = c2->saved_next ? (c2->saved_next->rank_next + c2->saved_weight_next) : c2->saved_weight_next;
            c2->rank_prev = c2->saved_prev ? (c2->saved_prev->rank_prev + c2->saved_weight_prev) : c2->saved_weight_prev;
            stack.push_back(c2);
        }
    }
}

void expand_ranks_parallel(Node* curr, int depth, int max_parallel_depth) {
    if (depth >= max_parallel_depth) {
        expand_ranks_seq(curr);
        return;
    }

    Node* c1 = curr->child1.load(std::memory_order_relaxed);
    Node* c2 = curr->child2.load(std::memory_order_relaxed);

    if (c1) {
        c1->rank_next = c1->saved_next ? (c1->saved_next->rank_next + c1->saved_weight_next) : c1->saved_weight_next;
        c1->rank_prev = c1->saved_prev ? (c1->saved_prev->rank_prev + c1->saved_weight_prev) : c1->saved_weight_prev;
    }
    if (c2) {
        c2->rank_next = c2->saved_next ? (c2->saved_next->rank_next + c2->saved_weight_next) : c2->saved_weight_next;
        c2->rank_prev = c2->saved_prev ? (c2->saved_prev->rank_prev + c2->saved_weight_prev) : c2->saved_weight_prev;
    }

    if (c1 && c2) {
        tbb::parallel_invoke(
            [c1, depth, max_parallel_depth]() { expand_ranks_parallel(c1, depth + 1, max_parallel_depth); },
            [c2, depth, max_parallel_depth]() { expand_ranks_parallel(c2, depth + 1, max_parallel_depth); }
        );
    } else if (c1) {
        expand_ranks_parallel(c1, depth + 1, max_parallel_depth);
    } else if (c2) {
        expand_ranks_parallel(c2, depth + 1, max_parallel_depth);
    }
}

} // namespace

void assign_random_priorities(std::vector<Node*>& nodes) {
    size_t n = nodes.size();
    std::random_device rd;
    uint64_t base_seed = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());

    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 4096), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            // Молодші 24 біти гарантують строгу унікальність пріоритетів при n < 2^24
            uint64_t h = splitmix64(base_seed ^ static_cast<uint64_t>(i));
            nodes[i]->priority = (h & ~0xFFFFFFULL) | (static_cast<uint64_t>(i) & 0xFFFFFFULL);
        }
    });
}

void parallel_list_contraction(std::vector<Node*>& nodes) {
    size_t n = nodes.size();
    if (n == 0) return;

    std::vector<uint8_t> is_initial_leaf(n, 0);

    // 1. Ініціалізація ваг, прапорців та виявлення початкових листків без concurrent_vector
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 4096), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            Node* c = nodes[i];
            c->weight_next = (c->next != nullptr) ? 1 : 0;
            c->weight_prev = (c->prev != nullptr) ? 1 : 0;
            c->child1.store(nullptr, std::memory_order_relaxed);
            c->child2.store(nullptr, std::memory_order_relaxed);

            uint64_t pri_c = get_pri(c);
            uint64_t pri_p = get_pri(c->prev);
            uint64_t pri_n = get_pri(c->next);

            if (pri_c < pri_p && pri_c < pri_n) {
                is_initial_leaf[i] = 1;
            }

            int dependencies = (pri_p < pri_c) + (pri_n < pri_c);
            c->flag.store(dependencies == 2 ? 0 : 1, std::memory_order_relaxed);
        }
    });

    // 2. Асинхронне стиснення напряму в parallel_for (без створення окремих task_group задач)
    tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 4096), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            if (!is_initial_leaf[i]) continue;

            Node* curr = nodes[i];
            while (!(curr->prev == nullptr && curr->next == nullptr)) {
                Node* p = curr->prev;
                Node* nxt = curr->next;

                curr->saved_next = nxt;
                curr->saved_weight_next = curr->weight_next;
                curr->saved_prev = p;
                curr->saved_weight_prev = curr->weight_prev;

                if (p) {
                    p->next = nxt;
                    p->weight_next += curr->weight_next;
                }
                if (nxt) {
                    nxt->prev = p;
                    nxt->weight_prev += curr->weight_prev;
                }

                bool parent_is_prev = (get_pri(p) < get_pri(nxt));
                Node* parent = parent_is_prev ? p : nxt;
                if (parent == nullptr) break;

                // Лівий сусід завжди пише в child1, правий — у child2 (без CAS)
                if (parent_is_prev) {
                    parent->child2.store(curr, std::memory_order_relaxed);
                } else {
                    parent->child1.store(curr, std::memory_order_relaxed);
                }

                // Локальний консенсус test-and-set
                if (parent->flag.exchange(1, std::memory_order_acq_rel) == 0) {
                    break;
                }
                curr = parent;
            }
        }
    });
}

Node* parallel_list_ranking(std::vector<Node*>& nodes) {
    Node* root = nullptr;
    for (Node* node : nodes) {
        if (node->prev == nullptr && node->next == nullptr) {
            root = node;
            break;
        }
    }

    if (root) {
        root->rank_next = root->weight_next;
        root->rank_prev = root->weight_prev;

        // Паралельне розгалуження лише на верхніх рівнях (контроль зернистості)
        int max_depth = (nodes.size() >= 4096) ? 6 : 0;
        expand_ranks_parallel(root, 0, max_depth);
    }

    return root;
}

void print_dependency_tree(Node* node, const std::string& prefix, bool is_last) {
    if (!node) return;

    std::cout << prefix << (is_last ? "└── " : "├── ") << node->name << "\n";

    Node* c1 = node->child1.load(std::memory_order_relaxed);
    Node* c2 = node->child2.load(std::memory_order_relaxed);

    std::vector<Node*> children;
    if (c1) children.push_back(c1);
    if (c2) children.push_back(c2);

    for (size_t i = 0; i < children.size(); ++i) {
        bool last_child = (i == children.size() - 1);
        std::string new_prefix = prefix + (is_last ? "    " : "│   ");
        print_dependency_tree(children[i], new_prefix, last_child);
    }
}
