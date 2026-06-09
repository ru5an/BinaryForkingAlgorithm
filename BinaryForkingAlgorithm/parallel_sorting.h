#ifndef PARALLEL_SORTING_H
#define PARALLEL_SORTING_H

#include <vector>

struct SortConfig {
	size_t threshold = 3;
	size_t c1 = 4;
	size_t r = 3;
	size_t c2 = 2;
};

void comparison_sort(std::vector<int>& A, const SortConfig& config);

#endif