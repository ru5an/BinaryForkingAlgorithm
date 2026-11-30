#ifndef LIST_CONTRACTION_H
#define LIST_CONTRACTION_H

#include <atomic>
#include <vector>
#include <stdint.h>
#include <string>

struct Node {
    char name;
    uint64_t priority;
    Node* prev = nullptr;
    Node* next = nullptr;
    std::atomic<int> flag{ 0 };

    uint64_t rank_next = 0;
    uint64_t rank_prev = 0;

    uint64_t weight_next = 1;
    uint64_t weight_prev = 1;

    Node* saved_next = nullptr;
    uint64_t saved_weight_next = 0;

    Node* saved_prev = nullptr;
    uint64_t saved_weight_prev = 0;

    std::atomic<Node*> child1{ nullptr };
    std::atomic<Node*> child2{ nullptr };
};

void link_nodes(Node* first, Node* second);

void assign_random_priorities(std::vector<Node*>& nodes);
void parallel_list_contraction(std::vector<Node*>& nodes);
Node* parallel_list_ranking(std::vector<Node*>& nodes);

void print_dependency_tree(Node* node, const std::string& prefix = "", bool is_last = true);

#endif