#ifndef SET_SET_OPERATIONS_H
#define SET_SET_OPERATIONS_H

#include <memory>
#include <vector>

inline constexpr double WBB_ALPHA_PARAM = 0.25;

enum class SetOperation { Union, Intersection, Difference_T1_T2, Difference_T2_T1 };

struct WbbNode {
    int key;
    std::shared_ptr<WbbNode> left;
    std::shared_ptr<WbbNode> right;

    size_t weight = 1;
    size_t eff_size = 1;
    bool is_tomb = false;
};

std::shared_ptr<WbbNode> build_balanced_from_sorted(const std::vector<int>& vec, int low, int high);
std::shared_ptr<WbbNode> parallel_set_operation(std::shared_ptr<WbbNode> T1, std::shared_ptr<WbbNode> T2, SetOperation op);
void flatten_tree(std::shared_ptr<const WbbNode> node, std::vector<int>& elements);

#endif
