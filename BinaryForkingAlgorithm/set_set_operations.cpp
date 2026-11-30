#include "set_set_operations.h"

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <iterator>
#include <utility>
#include <stdexcept>
#include <tbb/tbb.h>

#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>

size_t effective_size(std::shared_ptr<const WbbNode> node) {
    if (!node) return 0;
    return node->eff_size;
}

bool contains(std::shared_ptr<const WbbNode> T, int key) {
    while (T) {
        if (T->key == key) return !T->is_tomb;
        if (key < T->key) T = T->left;
        else T = T->right;
    }
    return false;
}

int select_kth_single(std::shared_ptr<const WbbNode> T, size_t k) {
    while (T) {
        size_t left_size = T->left ? (T->left->weight - 1) : 0;
        size_t current_rank = left_size + 1;
        if (current_rank == k) return T->key;
        if (k <= left_size) T = T->left;
        else {
            k -= current_rank;
            T = T->right;
        }
    }
    throw std::runtime_error("Ранг поза межами дерева.");
}

size_t count_less_than(std::shared_ptr<const WbbNode> root, int key) {
    size_t count = 0;
    while (root) {
        if (root->key < key) {
            count += (root->left ? root->left->weight - 1 : 0) + 1;
            root = root->right;
        }
        else {
            root = root->left;
        }
    }
    return count;
}

std::shared_ptr<WbbNode> rebalance_by_rotation(std::shared_ptr<WbbNode> T);
std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> rebalance(std::shared_ptr<WbbNode> T_prime, bool last);
std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> persistent_split(std::shared_ptr<const WbbNode> T, int key);

std::shared_ptr<WbbNode> clone_tree(std::shared_ptr<const WbbNode> T) {
    if (!T) return nullptr;
    auto copy = std::make_shared<WbbNode>(*T);
    copy->left = clone_tree(T->left);
    copy->right = clone_tree(T->right);
    return copy;
}

void flatten_tree(std::shared_ptr<const WbbNode> node, std::vector<int>& elements) {
    if (!node) return;
    flatten_tree(node->left, elements);
    if (!node->is_tomb) elements.push_back(node->key);
    flatten_tree(node->right, elements);
}

std::shared_ptr<WbbNode> build_balanced_from_sorted(const std::vector<int>& vec, int low, int high) {
    if (low >= high) return nullptr;
    int mid = low + (high - low) / 2;
    auto node = std::make_shared<WbbNode>();
    node->key = vec[mid];
    node->left = build_balanced_from_sorted(vec, low, mid);
    node->right = build_balanced_from_sorted(vec, mid + 1, high);

    node->weight = (node->left ? node->left->weight : 1) + (node->right ? node->right->weight : 1);
    node->eff_size = (node->left ? node->left->eff_size : 0) + (node->right ? node->right->eff_size : 0) + 1;
    return node;
}

std::shared_ptr<WbbNode> make_persistent_node(int key, std::shared_ptr<WbbNode> left, std::shared_ptr<WbbNode> right, bool is_tomb) {
    auto n = std::make_shared<WbbNode>();
    n->key = key; n->left = left; n->right = right; n->is_tomb = is_tomb;
    n->weight = (left ? left->weight : 1) + (right ? right->weight : 1);
    n->eff_size = (left ? left->eff_size : 0) + (right ? right->eff_size : 0) + (is_tomb ? 0 : 1);
    return n;
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> persistent_split(std::shared_ptr<const WbbNode> T, int key) {
    if (!T) return std::make_pair(nullptr, nullptr);
    auto non_const_left = std::const_pointer_cast<WbbNode>(T->left);
    auto non_const_right = std::const_pointer_cast<WbbNode>(T->right);

    if (key < T->key) {
        std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> res = persistent_split(T->left, key);
        auto new_R = make_persistent_node(T->key, res.second, non_const_right, T->is_tomb);
        return std::make_pair(res.first, rebalance_by_rotation(new_R));
    }
    else if (key > T->key) {
        std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> res = persistent_split(T->right, key);
        auto new_L = make_persistent_node(T->key, non_const_left, res.first, T->is_tomb);
        return std::make_pair(rebalance_by_rotation(new_L), res.second);
    }
    else {
        return std::make_pair(non_const_left, non_const_right);
    }
}

std::shared_ptr<WbbNode> persistent_split(std::shared_ptr<const WbbNode> T, int low, int high) {
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> split1 = persistent_split(T, low);
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> split2 = persistent_split(split1.second, high);
    return split2.first;
}

int find_kth_combined(std::shared_ptr<const WbbNode> t1, std::shared_ptr<const WbbNode> t2, size_t k) {
    if (!t1) return select_kth_single(t2, k);
    if (!t2) return select_kth_single(t1, k);

    size_t r1 = t1->left ? (t1->left->weight - 1) : 0;
    size_t r2 = count_less_than(t2, t1->key);
    size_t total_rank = r1 + r2 + 1;
    bool t2_has_key = contains(t2, t1->key);

    if (k == total_rank || (t2_has_key && k == total_rank + 1)) {
        return t1->key;
    }

    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> split_res = persistent_split(t2, t1->key);
    if (k < total_rank) {
        return find_kth_combined(t1->left, split_res.first, k);
    }
    else {
        size_t skipped = total_rank + (t2_has_key ? 1 : 0);
        return find_kth_combined(t1->right, split_res.second, k - skipped);
    }
}

std::vector<int> find_splitters(std::shared_ptr<const WbbNode> T1, std::shared_ptr<const WbbNode> T2, size_t d, size_t b) {
    std::vector<int> splitters(d + 1);
    splitters[0] = -2147483647; splitters[d] = 2147483647;
    tbb::parallel_for(size_t(1), d, [&](size_t i) {
        splitters[i] = find_kth_combined(T1, T2, i * b);
        });
    return splitters;
}

std::shared_ptr<WbbNode> rotate_left(std::shared_ptr<WbbNode> x) {
    if (!x || !x->right) return x;
    auto y = x->right;
    auto new_x = std::make_shared<WbbNode>(*x);
    auto new_y = std::make_shared<WbbNode>(*y);

    new_x->right = new_y->left;
    new_y->left = new_x;

    new_x->weight = (new_x->left ? new_x->left->weight : 1) + (new_x->right ? new_x->right->weight : 1);
    new_x->eff_size = (new_x->left ? new_x->left->eff_size : 0) + (new_x->right ? new_x->right->eff_size : 0) + (new_x->is_tomb ? 0 : 1);

    new_y->weight = (new_y->left ? new_y->left->weight : 1) + (new_y->right ? new_y->right->weight : 1);
    new_y->eff_size = (new_y->left ? new_y->left->eff_size : 0) + (new_y->right ? new_y->right->eff_size : 0) + (new_y->is_tomb ? 0 : 1);
    return new_y;
}

std::shared_ptr<WbbNode> rotate_right(std::shared_ptr<WbbNode> y) {
    if (!y || !y->left) return y;
    auto x = y->left;
    auto new_x = std::make_shared<WbbNode>(*x);
    auto new_y = std::make_shared<WbbNode>(*y);

    new_y->left = new_x->right;
    new_x->right = new_y;

    new_y->weight = (new_y->left ? new_y->left->weight : 1) + (new_y->right ? new_y->right->weight : 1);
    new_y->eff_size = (new_y->left ? new_y->left->eff_size : 0) + (new_y->right ? new_y->right->eff_size : 0) + (new_y->is_tomb ? 0 : 1);

    new_x->weight = (new_x->left ? new_x->left->weight : 1) + (new_x->right ? new_x->right->weight : 1);
    new_x->eff_size = (new_x->left ? new_x->left->eff_size : 0) + (new_x->right ? new_x->right->eff_size : 0) + (new_x->is_tomb ? 0 : 1);
    return new_x;
}

std::shared_ptr<WbbNode> rebalance_by_rotation(std::shared_ptr<WbbNode> T) {
    if (!T) return nullptr;
    size_t w = T->weight;
    size_t lw = T->left ? T->left->weight : 1;
    size_t rw = T->right ? T->right->weight : 1;

    if (lw < WBB_ALPHA_PARAM * w) {
        size_t r_lw = T->right->left ? T->right->left->weight : 1;
        if (r_lw >= (1.0 - WBB_ALPHA_PARAM) * T->right->weight) T->right = rotate_right(T->right);
        return rotate_left(T);
    }
    if (rw < WBB_ALPHA_PARAM * w) {
        size_t l_rw = T->left->right ? T->left->right->weight : 1;
        if (l_rw >= (1.0 - WBB_ALPHA_PARAM) * T->left->weight) T->left = rotate_left(T->left);
        return rotate_right(T);
    }
    return T;
}

std::shared_ptr<WbbNode> base_case_intersection(std::shared_ptr<const WbbNode> T1, std::shared_ptr<const WbbNode> T2) {
    std::vector<int> common;
    struct Collector {
        std::shared_ptr<const WbbNode> t1_ptr;
        std::vector<int>& target;
        void collect(const Collector& self, std::shared_ptr<const WbbNode> n) const {
            if (!n) return;
            self.collect(self, n->left);
            if (contains(t1_ptr, n->key)) target.push_back(n->key);
            self.collect(self, n->right);
        }
    };
    Collector{ T1, common }.collect(Collector{ T1, common }, T2);
    return build_balanced_from_sorted(common, 0, static_cast<int>(common.size()));
}

std::shared_ptr<WbbNode> base_case_difference(std::shared_ptr<const WbbNode> T1, std::shared_ptr<const WbbNode> T2, bool t1_minus_t2) {
    std::vector<int> t1_elements, t2_elements, result;
    flatten_tree(T1, t1_elements);
    flatten_tree(T2, t2_elements);

    if (t1_minus_t2) {
        std::set_difference(t1_elements.begin(), t1_elements.end(), t2_elements.begin(), t2_elements.end(), std::back_inserter(result));
    }
    else {
        std::set_difference(t2_elements.begin(), t2_elements.end(), t1_elements.begin(), t1_elements.end(), std::back_inserter(result));
    }
    return build_balanced_from_sorted(result, 0, static_cast<int>(result.size()));
}

std::shared_ptr<WbbNode> base_case_union(std::shared_ptr<const WbbNode> T1, std::shared_ptr<const WbbNode> T2) {
    std::vector<int> t1_elements, t2_elements, merged;
    flatten_tree(T1, t1_elements); flatten_tree(T2, t2_elements);
    std::set_union(t1_elements.begin(), t1_elements.end(), t2_elements.begin(), t2_elements.end(), std::back_inserter(merged));
    return build_balanced_from_sorted(merged, 0, static_cast<int>(merged.size()));
}

std::shared_ptr<WbbNode> base_case(std::shared_ptr<const WbbNode> T1, std::shared_ptr<const WbbNode> T2, SetOperation op) {
    switch (op) {
    case SetOperation::Union:             return base_case_union(T1, T2);
    case SetOperation::Intersection:      return base_case_intersection(T1, T2);
    case SetOperation::Difference_T1_T2:  return base_case_difference(T1, T2, true);
    case SetOperation::Difference_T2_T1:  return base_case_difference(T1, T2, false);
    }
    return nullptr;
}

bool needs_reconstruction(std::shared_ptr<const WbbNode> T) {
    if (!T) return false;
    size_t el = effective_size(T->left); size_t er = effective_size(T->right);
    double factor = 2.0 / WBB_ALPHA_PARAM;
    return ((el + 1) > factor * (er + 1) || (er + 1) > factor * (el + 1));
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> flatten_and_reconstruct(std::shared_ptr<const WbbNode> T, bool last) {
    std::vector<int> elements; flatten_tree(T, elements);
    std::shared_ptr<WbbNode> ext_element = nullptr;
    if (last && !elements.empty()) {
        int last_key = elements.back(); elements.pop_back();
        ext_element = std::make_shared<WbbNode>(); ext_element->key = last_key;
    }
    return std::make_pair(build_balanced_from_sorted(elements, 0, static_cast<int>(elements.size())), ext_element);
}

std::shared_ptr<WbbNode> connect(std::shared_ptr<WbbNode> left, std::shared_ptr<WbbNode> root, std::shared_ptr<WbbNode> right) {
    if (!root) return nullptr;
    auto new_root = std::make_shared<WbbNode>(*root);
    new_root->left = left; new_root->right = right; new_root->is_tomb = false;
    new_root->weight = (left ? left->weight : 1) + (right ? right->weight : 1);
    new_root->eff_size = (left ? left->eff_size : 0) + (right ? right->eff_size : 0) + 1;
    return new_root;
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> assemble_and_rotate(
    std::shared_ptr<WbbNode> T_prime,
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> left_res,
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> right_res,
    bool last)
{
    std::shared_ptr<WbbNode> T_l = left_res.first;
    std::shared_ptr<WbbNode> e_l = left_res.second;
    std::shared_ptr<WbbNode> T_r = right_res.first;
    std::shared_ptr<WbbNode> e_r = right_res.second;

    std::shared_ptr<WbbNode> T; std::shared_ptr<WbbNode> e;

    if (effective_size(T_r) == 0 && last) {
        T = T_l; e = T_prime->is_tomb ? e_l : T_prime;
    }
    else {
        e = e_r;
        if (T_prime->is_tomb) {
            if (e_l != nullptr) {
                T = connect(T_l, e_l, T_r);
            }
            else {
                T = T_r;
            }
        }
        else {
            T = connect(T_l, T_prime, T_r);
        }
    }
    return std::make_pair(rebalance_by_rotation(T), e);
}

std::shared_ptr<WbbNode> build_skeleton(
    const std::vector<std::shared_ptr<WbbNode>>& chunks,
    const std::vector<int>& splitters,
    const std::vector<uint8_t>& splitters_tomb,
    size_t c_low, size_t c_high,
    size_t s_low, size_t s_high)
{
    if (c_low == c_high) return chunks[c_low];

    size_t c_mid = c_low + (c_high - c_low) / 2;
    size_t s_mid = s_low + (s_high - s_low) / 2;

    auto root = std::make_shared<WbbNode>();
    root->key = splitters[s_mid];
    root->is_tomb = (splitters_tomb[s_mid] != 0);

    root->left = build_skeleton(chunks, splitters, splitters_tomb, c_low, c_mid, s_low, s_mid - 1);
    root->right = build_skeleton(chunks, splitters, splitters_tomb, c_mid + 1, c_high, s_mid + 1, s_high);

    root->weight = (root->left ? root->left->weight : 1) + (root->right ? root->right->weight : 1);
    root->eff_size = (root->left ? root->left->eff_size : 0) + (root->right ? root->right->eff_size : 0) + (root->is_tomb ? 0 : 1);
    return root;
}

std::shared_ptr<WbbNode> connect_chunks(const std::vector<std::shared_ptr<WbbNode>>& chunks, const std::vector<int>& splitters, const std::vector<uint8_t>& splitters_tomb) {
    if (chunks.empty()) return nullptr;
    return build_skeleton(chunks, splitters, splitters_tomb, 0, chunks.size() - 1, 1, splitters.size() - 2);
}

std::shared_ptr<WbbNode> sketch(std::shared_ptr<WbbNode> T1, std::shared_ptr<WbbNode> T2, SetOperation op) {
    if (!T1) {
        if (op == SetOperation::Union || op == SetOperation::Difference_T2_T1) return T2;
        return nullptr;
    }
    if (!T2) {
        if (op == SetOperation::Union || op == SetOperation::Difference_T1_T2) return T1;
        return nullptr;
    }

    size_t n_prime = T1->weight - 1;
    size_t m_prime = T2->weight - 1;

    if (m_prime < std::sqrt(static_cast<double>(n_prime + m_prime))) {
        return base_case(T1, T2, op);
    }

    size_t d = size_t(1) << static_cast<size_t>(std::ceil(std::log2(std::sqrt(static_cast<double>(m_prime + n_prime)))));
    size_t b = (m_prime + n_prime) / d;

    std::vector<int> splitters = find_splitters(T1, T2, d, b);
    std::vector<uint8_t> splitters_tomb(d + 1, 0);

    tbb::parallel_for(size_t(1), d, [&](size_t i) {
        int key = splitters[i];
        if (op == SetOperation::Intersection) {
            splitters_tomb[i] = !(contains(T1, key) && contains(T2, key)) ? 1 : 0;
        }
        else if (op == SetOperation::Difference_T1_T2) {
            splitters_tomb[i] = contains(T2, key) ? 1 : 0;
        }
        else if (op == SetOperation::Difference_T2_T1) {
            splitters_tomb[i] = contains(T1, key) ? 1 : 0;
        }
        });

    std::vector<std::shared_ptr<WbbNode>> chunks(d);
    tbb::parallel_for(size_t(0), d, [&](size_t i) {
        auto T1_i = persistent_split(T1, splitters[i], splitters[i + 1]);
        auto T2_i = persistent_split(T2, splitters[i], splitters[i + 1]);
        chunks[i] = sketch(T1_i, T2_i, op);
        });

    return connect_chunks(chunks, splitters, splitters_tomb);
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> rebalance(std::shared_ptr<WbbNode> T_prime, bool last) {
    if (effective_size(T_prime) == 0) return std::make_pair(nullptr, nullptr);
    if (needs_reconstruction(T_prime)) return flatten_and_reconstruct(T_prime, last);

    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> left_res;
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> right_res;
    bool root_is_tomb = T_prime->is_tomb;

    tbb::parallel_invoke(
        [&] { left_res = rebalance(T_prime->left, root_is_tomb); },
        [&] { right_res = rebalance(T_prime->right, last); }
    );

    return assemble_and_rotate(T_prime, left_res, right_res, last);
}

std::shared_ptr<WbbNode> parallel_set_operation(std::shared_ptr<WbbNode> T1, std::shared_ptr<WbbNode> T2, SetOperation op) {
    if (op != SetOperation::Difference_T1_T2 && (effective_size(T1) < effective_size(T2))) {
        std::swap(T1, T2);
    }
    auto sketch_tree = sketch(T1, T2, op);
    return rebalance(sketch_tree, false).first;
}