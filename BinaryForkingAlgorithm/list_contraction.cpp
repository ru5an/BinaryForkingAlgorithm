#include "list_contraction.h"
#include <limits>
#include <iostream>
#include <tbb/tbb.h>
#include <random>

void link_nodes(Node* first, Node* second) {
    if (first) {
        first->next = second;
    }
    if (second) {
        second->prev = first;
    }
}

void assign_random_priorities(std::vector<Node*>& nodes) {
    size_t n = nodes.size();

    std::random_device rd;

    uint64_t base_seed = rd();

    tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
        std::mt19937_64 local_gen(base_seed + r.begin());

        for (size_t i = r.begin(); i != r.end(); ++i) {
            nodes[i]->priority = local_gen();
        }
        });
}

uint64_t get_pri(Node* v) {
    return (v == nullptr) ? std::numeric_limits<uint64_t>::max() : v->priority;
}

void expand_ranks(Node* curr, tbb::task_group& tg) {
    Node* c1 = curr->child1.load(std::memory_order_relaxed);
    Node* c2 = curr->child2.load(std::memory_order_relaxed);

    if (c1) {
        c1->rank_next = c1->saved_next ? (c1->saved_next->rank_next + c1->saved_weight_next) : c1->saved_weight_next;
        c1->rank_prev = c1->saved_prev ? (c1->saved_prev->rank_prev + c1->saved_weight_prev) : c1->saved_weight_prev;
        tg.run([c1, &tg]() { expand_ranks(c1, tg); });
    }
    if (c2) {
        c2->rank_next = c2->saved_next ? (c2->saved_next->rank_next + c2->saved_weight_next) : c2->saved_weight_next;
        c2->rank_prev = c2->saved_prev ? (c2->saved_prev->rank_prev + c2->saved_weight_prev) : c2->saved_weight_prev;
        tg.run([c2, &tg]() { expand_ranks(c2, tg); });
    }
}

void parallel_list_contraction(std::vector<Node*>& nodes) {
    size_t n = nodes.size();

    tbb::concurrent_vector<Node*> initial_leaves;

    tbb::parallel_for(tbb::blocked_range<size_t>(0, n), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            Node* c = nodes[i];
            c->weight_next = (c->next != nullptr) ? 1 : 0;
            c->weight_prev = (c->prev != nullptr) ? 1 : 0;

            if ((get_pri(c) < get_pri(c->prev)) && (get_pri(c) < get_pri(c->next))) {
                initial_leaves.push_back(c);
            }

            int dependencies = 0;
            if (get_pri(c->prev) < get_pri(c)) dependencies++;
            if (get_pri(c->next) < get_pri(c)) dependencies++;

            if (dependencies == 2) {
                c->flag.store(0, std::memory_order_relaxed);
            }
            else {
                c->flag.store(1, std::memory_order_relaxed);
            }
        }
        });

    tbb::task_group contraction_tg;
    size_t num_leaves = initial_leaves.size();

    tbb::parallel_for(tbb::blocked_range<size_t>(0, num_leaves), [&](const tbb::blocked_range<size_t>& r) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
            Node* c = initial_leaves[i];

            if (get_pri(c) < get_pri(c->prev) && get_pri(c) < get_pri(c->next)) {
                contraction_tg.run([c]() {
                    Node* curr = c;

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

                        Node* parent = (get_pri(p) < get_pri(nxt)) ? p : nxt;
                        if (parent == nullptr) break;

                        Node* expected = nullptr;
                        if (!parent->child1.compare_exchange_strong(expected, curr, std::memory_order_acq_rel)) {
                            parent->child2.store(curr, std::memory_order_release);
                        }

                        if (parent->flag.exchange(1, std::memory_order_acq_rel) == 0) {
                            break;
                        }
                        curr = parent;
                    }
                    });
            }
        }
        });

    contraction_tg.wait();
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

        tbb::task_group expansion_tg;
        expand_ranks(root, expansion_tg);
        expansion_tg.wait();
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
