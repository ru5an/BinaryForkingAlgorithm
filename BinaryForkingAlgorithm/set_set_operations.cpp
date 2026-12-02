#include "set_set_operations.h"

#include <tbb/parallel_for.h>
#include <tbb/parallel_invoke.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <utility>

// ============================================================================
// ОПТИМІЗОВАНА РЕАЛІЗАЦІЯ У МОДЕЛІ БІНАРНОГО РОЗГАЛУЖЕННЯ (WBB[alpha]):
// - Усі read-only обходи працюють через сирі вказівники const WbbNode*
//   (нуль атомарних змін лічильників std::shared_ptr під час пошуку)
// - Пошук k-го спільного розділювача find_kth_combined без алокацій пам'яті
// - Поріг зернистості для tbb::parallel_invoke у rebalance та parallel_for у sketch
// ============================================================================
namespace {

constexpr size_t kSetParallelThreshold = 512;

inline size_t node_size(const WbbNode* node) {
    return node ? (node->weight - 1) : 0;
}

inline size_t effective_size_raw(const WbbNode* node) {
    return node ? node->eff_size : 0;
}

bool contains_raw(const WbbNode* T, int key) {
    while (T) {
        if (T->key == key) return !T->is_tomb;
        T = (key < T->key) ? T->left.get() : T->right.get();
    }
    return false;
}

int select_kth_single_raw(const WbbNode* T, size_t k) {
    while (T) {
        size_t left_sz = node_size(T->left.get());
        size_t cur_rank = left_sz + 1;
        if (cur_rank == k) return T->key;
        if (k <= left_sz) {
            T = T->left.get();
        } else {
            k -= cur_rank;
            T = T->right.get();
        }
    }
    throw std::runtime_error("Ранг поза межами дерева.");
}

size_t count_less_than_raw(const WbbNode* root, int key) {
    size_t count = 0;
    while (root) {
        if (root->key < key) {
            count += node_size(root->left.get()) + 1;
            root = root->right.get();
        } else {
            root = root->left.get();
        }
    }
    return count;
}

size_t count_less_or_equal_raw(const WbbNode* root, int key) {
    size_t count = 0;
    while (root) {
        if (root->key <= key) {
            count += node_size(root->left.get()) + 1;
            root = root->right.get();
        } else {
            root = root->left.get();
        }
    }
    return count;
}

// Пошук k-го найменшого елемента серед T1 + T2 (дублікати рахуються двічі)
// без жодної динамічної алокації пам'яті та без виклику persistent_split
bool try_find_kth_in_first(const WbbNode* t1, const WbbNode* t2, size_t k, int& out_key) {
    const WbbNode* cur = t1;
    size_t base_r1 = 0;
    while (cur) {
        size_t r1 = base_r1 + node_size(cur->left.get());
        size_t r2_less = count_less_than_raw(t2, cur->key);
        size_t r2_le = count_less_or_equal_raw(t2, cur->key);

        if (k > r1 + r2_less && k <= r1 + 1 + r2_le) {
            out_key = cur->key;
            return true;
        }
        if (k <= r1 + r2_less) {
            cur = cur->left.get();
        } else {
            base_r1 = r1 + 1;
            cur = cur->right.get();
        }
    }
    return false;
}

int find_kth_combined_raw(const WbbNode* t1, const WbbNode* t2, size_t k) {
    if (!t1) return select_kth_single_raw(t2, k);
    if (!t2) return select_kth_single_raw(t1, k);

    int ans = 0;
    if (try_find_kth_in_first(t1, t2, k, ans)) return ans;
    if (try_find_kth_in_first(t2, t1, k, ans)) return ans;
    throw std::runtime_error("Не вдалося знайти k-й спільний розділювач.");
}

void flatten_tree_raw(const WbbNode* node, std::vector<int>& elements) {
    if (!node) return;
    flatten_tree_raw(node->left.get(), elements);
    if (!node->is_tomb) elements.push_back(node->key);
    flatten_tree_raw(node->right.get(), elements);
}

std::shared_ptr<WbbNode> make_persistent_node(
    int key,
    std::shared_ptr<WbbNode> left,
    std::shared_ptr<WbbNode> right,
    bool is_tomb) {
    auto n = std::make_shared<WbbNode>();
    n->key = key;
    n->weight = (left ? left->weight : 1) + (right ? right->weight : 1);
    n->eff_size = (left ? left->eff_size : 0) + (right ? right->eff_size : 0) + (is_tomb ? 0 : 1);
    n->is_tomb = is_tomb;
    n->left = std::move(left);
    n->right = std::move(right);
    return n;
}

std::shared_ptr<WbbNode> rotate_left(const std::shared_ptr<WbbNode>& x) {
    if (!x || !x->right) return x;
    const auto& y = x->right;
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

std::shared_ptr<WbbNode> rotate_right(const std::shared_ptr<WbbNode>& y) {
    if (!y || !y->left) return y;
    const auto& x = y->left;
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

    if (lw < WBB_ALPHA_PARAM * w && T->right) {
        size_t r_lw = T->right->left ? T->right->left->weight : 1;
        if (r_lw >= (1.0 - WBB_ALPHA_PARAM) * T->right->weight) {
            auto copy = std::make_shared<WbbNode>(*T);
            copy->right = rotate_right(copy->right);
            return rotate_left(copy);
        }
        return rotate_left(T);
    }
    if (rw < WBB_ALPHA_PARAM * w && T->left) {
        size_t l_rw = T->left->right ? T->left->right->weight : 1;
        if (l_rw >= (1.0 - WBB_ALPHA_PARAM) * T->left->weight) {
            auto copy = std::make_shared<WbbNode>(*T);
            copy->left = rotate_left(copy->left);
            return rotate_right(copy);
        }
        return rotate_right(T);
    }
    return T;
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> persistent_split(
    const std::shared_ptr<WbbNode>& T, int key) {
    if (!T) return { nullptr, nullptr };

    if (key < T->key) {
        auto res = persistent_split(T->left, key);
        auto new_R = make_persistent_node(T->key, std::move(res.second), T->right, T->is_tomb);
        return { std::move(res.first), rebalance_by_rotation(std::move(new_R)) };
    }
    if (key > T->key) {
        auto res = persistent_split(T->right, key);
        auto new_L = make_persistent_node(T->key, T->left, std::move(res.first), T->is_tomb);
        return { rebalance_by_rotation(std::move(new_L)), std::move(res.second) };
    }
    return { T->left, T->right };
}

std::shared_ptr<WbbNode> persistent_split_range(
    const std::shared_ptr<WbbNode>& T, int low, int high) {
    auto split1 = persistent_split(T, low);
    auto split2 = persistent_split(split1.second, high);
    return std::move(split2.first);
}

std::vector<int> find_splitters(const WbbNode* T1, const WbbNode* T2, size_t d, size_t b) {
    std::vector<int> splitters(d + 1);
    splitters[0] = -2147483647;
    splitters[d] = 2147483647;

    if (d <= 8) {
        for (size_t i = 1; i < d; ++i) {
            splitters[i] = find_kth_combined_raw(T1, T2, i * b);
        }
    } else {
        tbb::parallel_for(size_t(1), d, [&](size_t i) {
            splitters[i] = find_kth_combined_raw(T1, T2, i * b);
        });
    }
    return splitters;
}

std::shared_ptr<WbbNode> base_case_intersection(const WbbNode* T1, const WbbNode* T2) {
    const WbbNode* small = (effective_size_raw(T1) < effective_size_raw(T2)) ? T1 : T2;
    const WbbNode* large = (small == T1) ? T2 : T1;
    std::vector<int> common;
    common.reserve(effective_size_raw(small));
    auto collect = [&](auto&& self, const WbbNode* n) -> void {
        if (!n) return;
        self(self, n->left.get());
        if (!n->is_tomb && contains_raw(large, n->key)) common.push_back(n->key);
        self(self, n->right.get());
    };
    collect(collect, small);
    return build_balanced_from_sorted(common, 0, static_cast<int>(common.size()));
}

std::shared_ptr<WbbNode> base_case_difference(const WbbNode* T1, const WbbNode* T2, bool t1_minus_t2) {
    std::vector<int> t1_elements, t2_elements, result;
    t1_elements.reserve(effective_size_raw(T1));
    t2_elements.reserve(effective_size_raw(T2));
    flatten_tree_raw(T1, t1_elements);
    flatten_tree_raw(T2, t2_elements);

    if (t1_minus_t2) {
        result.reserve(t1_elements.size());
        std::set_difference(t1_elements.begin(), t1_elements.end(), t2_elements.begin(), t2_elements.end(), std::back_inserter(result));
    } else {
        result.reserve(t2_elements.size());
        std::set_difference(t2_elements.begin(), t2_elements.end(), t1_elements.begin(), t1_elements.end(), std::back_inserter(result));
    }
    return build_balanced_from_sorted(result, 0, static_cast<int>(result.size()));
}

std::shared_ptr<WbbNode> base_case_union(const WbbNode* T1, const WbbNode* T2) {
    std::vector<int> t1_elements, t2_elements, merged;
    t1_elements.reserve(effective_size_raw(T1));
    t2_elements.reserve(effective_size_raw(T2));
    flatten_tree_raw(T1, t1_elements);
    flatten_tree_raw(T2, t2_elements);
    merged.reserve(t1_elements.size() + t2_elements.size());
    std::set_union(t1_elements.begin(), t1_elements.end(), t2_elements.begin(), t2_elements.end(), std::back_inserter(merged));
    return build_balanced_from_sorted(merged, 0, static_cast<int>(merged.size()));
}

std::shared_ptr<WbbNode> base_case(const WbbNode* T1, const WbbNode* T2, SetOperation op) {
    switch (op) {
        case SetOperation::Union:            return base_case_union(T1, T2);
        case SetOperation::Intersection:     return base_case_intersection(T1, T2);
        case SetOperation::Difference_T1_T2: return base_case_difference(T1, T2, true);
        case SetOperation::Difference_T2_T1: return base_case_difference(T1, T2, false);
    }
    return nullptr;
}

bool needs_reconstruction(const WbbNode* T) {
    if (!T) return false;
    size_t el = effective_size_raw(T->left.get());
    size_t er = effective_size_raw(T->right.get());
    double factor = 2.0 / WBB_ALPHA_PARAM;
    return ((el + 1) > factor * (er + 1) || (er + 1) > factor * (el + 1));
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> flatten_and_reconstruct(const WbbNode* T, bool last) {
    std::vector<int> elements;
    elements.reserve(effective_size_raw(T));
    flatten_tree_raw(T, elements);

    std::shared_ptr<WbbNode> ext_element = nullptr;
    if (last && !elements.empty()) {
        int last_key = elements.back();
        elements.pop_back();
        ext_element = std::make_shared<WbbNode>();
        ext_element->key = last_key;
    }
    return { build_balanced_from_sorted(elements, 0, static_cast<int>(elements.size())), std::move(ext_element) };
}

std::shared_ptr<WbbNode> connect_nodes(
    std::shared_ptr<WbbNode> left,
    const std::shared_ptr<WbbNode>& root,
    std::shared_ptr<WbbNode> right) {
    if (!root) return nullptr;
    return make_persistent_node(root->key, std::move(left), std::move(right), false);
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> assemble_and_rotate(
    const std::shared_ptr<WbbNode>& T_prime,
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> left_res,
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> right_res,
    bool last) {
    auto T_l = std::move(left_res.first);
    auto e_l = std::move(left_res.second);
    auto T_r = std::move(right_res.first);
    auto e_r = std::move(right_res.second);

    std::shared_ptr<WbbNode> T;
    std::shared_ptr<WbbNode> e;

    if (last && !e_r) {
        T = std::move(T_l);
        e = T_prime->is_tomb ? std::move(e_l) : T_prime;
    } else {
        e = std::move(e_r);
        if (T_prime->is_tomb) {
            T = e_l ? connect_nodes(std::move(T_l), e_l, std::move(T_r)) : std::move(T_r);
        } else {
            T = connect_nodes(std::move(T_l), T_prime, std::move(T_r));
        }
    }
    return { rebalance_by_rotation(std::move(T)), std::move(e) };
}

std::shared_ptr<WbbNode> build_skeleton(
    const std::vector<std::shared_ptr<WbbNode>>& chunks,
    const std::vector<int>& splitters,
    const std::vector<uint8_t>& splitters_tomb,
    size_t c_low, size_t c_high,
    size_t s_low, size_t s_high) {
    if (c_low == c_high) return chunks[c_low];

    size_t c_mid = c_low + (c_high - c_low) / 2;
    size_t s_mid = s_low + (s_high - s_low) / 2;

    auto left = build_skeleton(chunks, splitters, splitters_tomb, c_low, c_mid, s_low, s_mid - 1);
    auto right = build_skeleton(chunks, splitters, splitters_tomb, c_mid + 1, c_high, s_mid + 1, s_high);
    return make_persistent_node(splitters[s_mid], std::move(left), std::move(right), splitters_tomb[s_mid] != 0);
}

std::shared_ptr<WbbNode> sketch(const std::shared_ptr<WbbNode>& T1, const std::shared_ptr<WbbNode>& T2, SetOperation op) {
    if (!T1) {
        return (op == SetOperation::Union || op == SetOperation::Difference_T2_T1) ? T2 : nullptr;
    }
    if (!T2) {
        return (op == SetOperation::Union || op == SetOperation::Difference_T1_T2) ? T1 : nullptr;
    }

    size_t n_prime = T1->weight - 1;
    size_t m_prime = T2->weight - 1;
    size_t total = m_prime + n_prime;

    if (std::min(n_prime, m_prime) < std::sqrt(static_cast<double>(total))) {
        return base_case(T1.get(), T2.get(), op);
    }

    size_t d = size_t(1) << static_cast<size_t>(std::ceil(std::log2(std::sqrt(static_cast<double>(total)))));
    size_t b = total / d;
    if (d < 2 || b < 2) {
        return base_case(T1.get(), T2.get(), op);
    }

    std::vector<int> splitters = find_splitters(T1.get(), T2.get(), d, b);
    std::vector<uint8_t> splitters_tomb(d + 1, 0);

    auto mark_tomb = [&](size_t i) {
        int key = splitters[i];
        if (op == SetOperation::Intersection) {
            splitters_tomb[i] = !(contains_raw(T1.get(), key) && contains_raw(T2.get(), key)) ? 1 : 0;
        } else if (op == SetOperation::Difference_T1_T2) {
            splitters_tomb[i] = contains_raw(T2.get(), key) ? 1 : 0;
        } else if (op == SetOperation::Difference_T2_T1) {
            splitters_tomb[i] = contains_raw(T1.get(), key) ? 1 : 0;
        }
    };

    if (d <= 8) {
        for (size_t i = 1; i < d; ++i) mark_tomb(i);
    } else {
        tbb::parallel_for(size_t(1), d, mark_tomb);
    }

    std::vector<std::shared_ptr<WbbNode>> chunks(d);
    auto process_chunk = [&](size_t i) {
        std::shared_ptr<WbbNode> T1_i;
        std::shared_ptr<WbbNode> T2_i;
        if (i == 0) {
            T1_i = persistent_split(T1, splitters[1]).first;
            T2_i = persistent_split(T2, splitters[1]).first;
        } else if (i + 1 == d) {
            T1_i = persistent_split(T1, splitters[d - 1]).second;
            T2_i = persistent_split(T2, splitters[d - 1]).second;
        } else {
            T1_i = persistent_split_range(T1, splitters[i], splitters[i + 1]);
            T2_i = persistent_split_range(T2, splitters[i], splitters[i + 1]);
        }
        chunks[i] = sketch(T1_i, T2_i, op);
    };

    if (n_prime + m_prime < kSetParallelThreshold) {
        for (size_t i = 0; i < d; ++i) process_chunk(i);
    } else {
        tbb::parallel_for(size_t(0), d, process_chunk);
    }

    return build_skeleton(chunks, splitters, splitters_tomb, 0, chunks.size() - 1, 1, splitters.size() - 2);
}

std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> rebalance(
    const std::shared_ptr<WbbNode>& T_prime, bool last) {
    size_t eff = effective_size_raw(T_prime.get());
    if (eff == 0) return { nullptr, nullptr };
    if (needs_reconstruction(T_prime.get())) {
        return flatten_and_reconstruct(T_prime.get(), last);
    }

    bool root_is_tomb = T_prime->is_tomb;
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> left_res;
    std::pair<std::shared_ptr<WbbNode>, std::shared_ptr<WbbNode>> right_res;

    // Поріг зернистості: уникаємо створення задач TBB для дрібних піддерев
    if (eff < kSetParallelThreshold) {
        left_res = rebalance(T_prime->left, root_is_tomb);
        right_res = rebalance(T_prime->right, last);
    } else {
        tbb::parallel_invoke(
            [&] { left_res = rebalance(T_prime->left, root_is_tomb); },
            [&] { right_res = rebalance(T_prime->right, last); }
        );
    }

    return assemble_and_rotate(T_prime, std::move(left_res), std::move(right_res), last);
}

} // namespace

void flatten_tree(std::shared_ptr<const WbbNode> node, std::vector<int>& elements) {
    flatten_tree_raw(node.get(), elements);
}

std::shared_ptr<WbbNode> build_balanced_from_sorted(const std::vector<int>& vec, int low, int high) {
    if (low >= high) return nullptr;
    int mid = low + (high - low) / 2;
    auto left = build_balanced_from_sorted(vec, low, mid);
    auto right = build_balanced_from_sorted(vec, mid + 1, high);
    return make_persistent_node(vec[mid], std::move(left), std::move(right), false);
}

std::shared_ptr<WbbNode> parallel_set_operation(
    std::shared_ptr<WbbNode> T1,
    std::shared_ptr<WbbNode> T2,
    SetOperation op) {
    if ((op == SetOperation::Intersection || op == SetOperation::Union) &&
        (effective_size_raw(T1.get()) < effective_size_raw(T2.get()))) {
        std::swap(T1, T2);
    }
    auto sketch_tree = sketch(T1, T2, op);
    return rebalance(sketch_tree, false).first;
}
