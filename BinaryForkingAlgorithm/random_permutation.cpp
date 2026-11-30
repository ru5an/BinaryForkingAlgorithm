#include "random_permutation.h"

#include <tbb/parallel_for.h>
#include <tbb/parallel_sort.h>

#include <algorithm>
#include <iostream>
#include <random>
#include <string>
#include <utility>

void build_dependency_tree(int n, std::vector<PermNode>& nodes) {
    nodes.resize(static_cast<size_t>(n));

    tbb::parallel_for(0, n, [&](int i) {
        nodes[i].id = i;
        nodes[i].parent = -1;
        nodes[i].left_child = -1;
        nodes[i].right_child = -1;
        nodes[i].ts_flag.clear();
        if (i == 0) {
            nodes[i].h_val = 0;
        } else {
            thread_local std::mt19937 rng(std::random_device{}());
            std::uniform_int_distribution<int> dist(0, i);
            nodes[i].h_val = dist(rng);
        }
    });

    std::vector<PermEdge> edges(static_cast<size_t>(n));
    tbb::parallel_for(0, n, [&](int i) {
        if (nodes[i].h_val != i) {
            edges[i] = { nodes[i].h_val, i };
        } else {
            edges[i] = { -1, i };
        }
    });

    tbb::parallel_sort(edges.begin(), edges.end(), [](const PermEdge& a, const PermEdge& b) {
        if (a.dest != b.dest) return a.dest < b.dest;
        return a.src < b.src;
    });

    tbb::parallel_for(0, n, [&](int i) {
        if (edges[i].dest == -1) return;
        int dest = edges[i].dest;
        int curr_src = edges[i].src;

        if (i == 0 || edges[i - 1].dest != dest) {
            nodes[dest].left_child = curr_src;
            nodes[curr_src].parent = dest;
        }
        if (i + 1 < n && edges[i + 1].dest == dest) {
            int next_src = edges[i + 1].src;
            nodes[curr_src].right_child = next_src;
            nodes[next_src].parent = curr_src;
        }
    });

    tbb::parallel_for(0, n, [&](int i) {
        nodes[i].expected_children = (nodes[i].left_child != -1) + (nodes[i].right_child != -1);
    });
}

void execute_random_permutation(int n, const std::vector<PermNode>& nodes, std::vector<int>& A) {
    tbb::parallel_for(0, n, [&](int i) {
        if (nodes[i].expected_children == 0) {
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
                    } else {
                        curr_idx = p_idx;
                    }
                }
            }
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
