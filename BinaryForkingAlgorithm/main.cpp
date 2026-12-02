#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <tbb/parallel_sort.h>
#include <tbb/info.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "random_permutation.h"
#include "list_contraction.h"
#include "tree_contraction.h"
#include "expr_parser.h"
#include "parallel_sorting.h"
#include "set_set_operations.h"

namespace {

struct BenchmarkRow {
    std::string name;
    std::string size_label;
    double seq_ms = 0.0;
    double par_phase_ms = 0.0;
    double par_total_ms = 0.0;
    bool has_separate_phase = false;
    bool passed = false;
};

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void print_section_header(const std::string& title) {
    std::cout << "\n========================================================================\n";
    std::cout << title << "\n";
    std::cout << "========================================================================\n";
}

const char* status_tag(bool ok) {
    return ok ? "[УСПІХ]" : "[ПОМИЛКА]";
}

const char* short_status_tag(bool ok) {
    return ok ? "[ОК]" : "[ПОМИЛКА]";
}

// =============================================================================
// БЛОК 1: Паралельна генерація випадкових перестановок (розділ 3.1)
// =============================================================================
void test_random_permutation(std::vector<BenchmarkRow>& summary) {
    print_section_header("БЛОК 1: Паралельна генерація випадкових перестановок (алгоритм Кнута)");

    // 1.1 Функціональний тест (n = 10)
    const int n_demo = 10;
    std::vector<int> demo_arr(n_demo);
    std::iota(demo_arr.begin(), demo_arr.end(), 0);
    std::vector<PermNode> demo_nodes;
    build_dependency_tree(n_demo, demo_nodes);

    std::cout << "[1.1] Функціональний тест (n = " << n_demo << "):\n";
    std::cout << "  Початковий масив:      ";
    for (int x : demo_arr) std::cout << x << " ";
    std::cout << "\n";
    std::cout << "  Дерево залежностей:\n";
    print_permutation_tree(demo_nodes);

    execute_random_permutation(n_demo, demo_nodes, demo_arr);
    std::cout << "  Отримана перестановка: ";
    for (int x : demo_arr) std::cout << x << " ";
    std::cout << "\n";

    std::vector<int> sorted_check = demo_arr;
    std::sort(sorted_check.begin(), sorted_check.end());
    bool integrity_ok = true;
    for (int i = 0; i < n_demo; ++i) {
        if (sorted_check[i] != i) integrity_ok = false;
    }
    assert(integrity_ok);
    std::cout << "  Перевірка цілісності: " << status_tag(integrity_ok) << "\n\n";

    // 1.2 Статистичний тест рівномірності (n = 3, 600 000 запусків)
    std::cout << "[1.2] Статистичний тест на рівномірність (n = 3, 600 000 запусків):\n";
    const int trials = 600'000;
    std::map<std::array<int, 3>, int> freq;
    std::vector<PermNode> stat_nodes;
    std::vector<int> stat_arr(3);

    for (int t = 0; t < trials; ++t) {
        stat_arr = { 1, 2, 3 };
        build_dependency_tree(3, stat_nodes);
        execute_random_permutation(3, stat_nodes, stat_arr);
        freq[{stat_arr[0], stat_arr[1], stat_arr[2]}]++;
    }

    const double expected = trials / 6.0;
    double chi2 = 0.0;
    double max_rel_dev = 0.0;
    for (const auto& [perm, count] : freq) {
        double diff = count - expected;
        chi2 += (diff * diff) / expected;
        double rel = std::abs(diff) / expected * 100.0;
        if (rel > max_rel_dev) max_rel_dev = rel;
        std::cout << "  [" << perm[0] << " " << perm[1] << " " << perm[2] << "] : "
                  << std::setw(7) << count << " (відхилення "
                  << std::showpos << std::setprecision(2) << (diff / expected * 100.0)
                  << std::noshowpos << std::setprecision(3) << " %)\n";
    }
    bool stat_ok = (freq.size() == 6 && chi2 < 11.07);
    std::cout << "  Макс. відносне відхилення: " << max_rel_dev << " %\n";
    std::cout << "  Критерій Пірсона chi^2 = " << chi2 << " (критичне 11.07 при alpha=0.05) -> "
              << (stat_ok ? "[УСПІХ]" : "[УВАГА]") << "\n\n";

    // 1.3 Порівняльний бенчмарк (n = 10 000 000)
    const int n_bench = 10'000'000;
    std::cout << "[1.3] Порівняльний аналіз продуктивності (n = " << n_bench << "):\n";

    std::vector<int> seq_arr(n_bench);
    std::iota(seq_arr.begin(), seq_arr.end(), 0);
    auto t0 = Clock::now();
    sequential_knuth_shuffle(seq_arr, 42);
    auto t1 = Clock::now();
    double seq_ms = elapsed_ms(t0, t1);

    std::vector<int> par_arr(n_bench);
    std::iota(par_arr.begin(), par_arr.end(), 0);
    std::vector<PermNode> bench_nodes;

    auto tp0 = Clock::now();
    build_dependency_tree(n_bench, bench_nodes);
    auto tp1 = Clock::now();
    execute_random_permutation(n_bench, bench_nodes, par_arr);
    auto tp2 = Clock::now();

    double prep_ms = elapsed_ms(tp0, tp1);
    double swap_ms = elapsed_ms(tp1, tp2);
    double total_ms = prep_ms + swap_ms;

    // Перевірка збереження суми індексів як швидка перевірка цілісності
    uint64_t expected_sum = static_cast<uint64_t>(n_bench) * (n_bench - 1ULL) / 2ULL;
    uint64_t actual_sum = std::accumulate(par_arr.begin(), par_arr.end(), uint64_t(0));
    bool bench_ok = (actual_sum == expected_sum);
    assert(bench_ok);

    std::cout << "  Послідовний алгоритм Кнута:     " << seq_ms << " мс\n";
    std::cout << "  Паралельна побудова дерева:     " << prep_ms << " мс ("
              << (prep_ms / total_ms * 100.0) << " %)\n";
    std::cout << "  Паралельна фаза обмінів (TS):   " << swap_ms << " мс ("
              << (swap_ms / total_ms * 100.0) << " %)\n";
    std::cout << "  Паралельний повний час:         " << total_ms << " мс\n";
    std::cout << "  Прискорення фази / повне:       " << (seq_ms / swap_ms) << "x / "
              << (seq_ms / total_ms) << "x\n";
    std::cout << "  Перевірка цілісності (сума):    " << status_tag(bench_ok) << "\n";

    summary.push_back({
        "Випадкові перестановки", "n = 10 000 000", seq_ms, swap_ms, total_ms, true, integrity_ok && bench_ok
    });
}

// =============================================================================
// БЛОК 2: Паралельне стиснення та ранжування списків (розділ 3.2)
// =============================================================================
void test_list_contraction(std::vector<BenchmarkRow>& summary) {
    print_section_header("БЛОК 2: Паралельне стиснення та ранжування двозв'язних списків");

    // 2.1 Функціональний тест (8 вузлів A..H)
    std::cout << "[2.1] Функціональний тест (8 вузлів A..H):\n";
    std::vector<Node*> demo_nodes = {
        new Node{ 'A', 8 }, new Node{ 'B', 2 }, new Node{ 'C', 4 }, new Node{ 'D', 1 },
        new Node{ 'E', 6 }, new Node{ 'F', 5 }, new Node{ 'G', 3 }, new Node{ 'H', 7 }
    };
    for (size_t i = 0; i + 1 < demo_nodes.size(); ++i) {
        link_nodes(demo_nodes[i], demo_nodes[i + 1]);
    }

    std::cout << "  Список:     ";
    for (size_t i = 0; i < demo_nodes.size(); ++i) {
        std::cout << demo_nodes[i]->name << (i + 1 < demo_nodes.size() ? "->" : "\n");
    }
    std::cout << "  Пріоритети: ";
    for (size_t i = 0; i < demo_nodes.size(); ++i) {
        std::cout << demo_nodes[i]->priority << (i + 1 < demo_nodes.size() ? "->" : "\n");
    }

    parallel_list_contraction(demo_nodes);
    Node* root = parallel_list_ranking(demo_nodes);

    bool demo_ok = (root != nullptr && root->name == 'A');
    assert(demo_ok);
    for (size_t i = 0; i < demo_nodes.size(); ++i) {
        uint64_t exp_prev = static_cast<uint64_t>(i);
        uint64_t exp_next = static_cast<uint64_t>(demo_nodes.size() - 1 - i);
        if (demo_nodes[i]->rank_prev != exp_prev || demo_nodes[i]->rank_next != exp_next) {
            demo_ok = false;
        }
        std::cout << "  Вузол [" << demo_nodes[i]->name << "] -> ранг від голови: "
                  << demo_nodes[i]->rank_prev << ", до хвоста: " << demo_nodes[i]->rank_next << "\n";
    }
    assert(demo_ok);
    std::cout << "  Дерево залежностей:\n";
    print_dependency_tree(root, "  ");
    for (Node* p : demo_nodes) delete p;
    std::cout << "  Перевірка рангів і кореня: " << status_tag(demo_ok) << "\n\n";

    // 2.2 Порівняльний тест продуктивності (n = 100 000 вузлів)
    const size_t n_list = 100'000;
    std::cout << "[2.2] Порівняльний аналіз (n = " << n_list << " вузлів):\n";

    std::vector<Node> pool(n_list);
    std::vector<Node*> ptrs(n_list);
    for (size_t i = 0; i < n_list; ++i) {
        pool[i].name = static_cast<char>('A' + (i % 26));
        ptrs[i] = &pool[i];
    }
    for (size_t i = 0; i + 1 < n_list; ++i) {
        link_nodes(ptrs[i], ptrs[i + 1]);
    }

    // Послідовний еталон ранжування проходом по вказівниках
    std::vector<uint64_t> seq_ranks(n_list, 0);
    auto ts0 = Clock::now();
    {
        uint64_t r = 0;
        for (Node* cur = ptrs[0]; cur != nullptr; cur = cur->next) {
            seq_ranks[r] = r;
            ++r;
        }
    }
    auto ts1 = Clock::now();
    double seq_ms = elapsed_ms(ts0, ts1);

    auto tp0 = Clock::now();
    assign_random_priorities(ptrs);
    auto tp1 = Clock::now();
    parallel_list_contraction(ptrs);
    parallel_list_ranking(ptrs);
    auto tp2 = Clock::now();

    double pri_ms = elapsed_ms(tp0, tp1);
    double contract_rank_ms = elapsed_ms(tp1, tp2);
    double total_ms = pri_ms + contract_rank_ms;

    bool large_ok = true;
    for (size_t i = 0; i < n_list; ++i) {
        if (pool[i].rank_prev != i || pool[i].rank_next != (n_list - 1 - i)) {
            large_ok = false;
            break;
        }
    }
    assert(large_ok);

    std::cout << "  Послідовне ранжування:               " << seq_ms << " мс\n";
    std::cout << "  Паралельне призначення пріоритетів:  " << pri_ms << " мс\n";
    std::cout << "  Паралельне стиснення + розгортання:  " << contract_rank_ms << " мс\n";
    std::cout << "  Паралельний повний час:              " << total_ms << " мс\n";
    std::cout << "  Перевірка всіх " << n_list << " рангів:       " << status_tag(large_ok) << "\n";

    summary.push_back({
        "Стиснення/ранжування списків", "n = 100 000", seq_ms, contract_rank_ms, total_ms, true, demo_ok && large_ok
    });
}

// =============================================================================
// БЛОК 3: Паралельне стиснення дерев і парсер виразів (розділ 3.2)
// =============================================================================
struct BuiltTree {
    std::vector<TreeNode> nodes;
    int root_id = -1;
    std::vector<int> leaf_ids;
};

int add_tree_leaf(BuiltTree& t, const std::string& name, int64_t val, int pri = -1) {
    int id = static_cast<int>(t.nodes.size());
    TreeNode n;
    n.id = id; n.name = name; n.is_leaf = true; n.value = val; n.priority = pri;
    t.nodes.push_back(std::move(n));
    t.leaf_ids.push_back(id);
    return id;
}

int add_tree_internal(BuiltTree& t, const std::string& name, char op, int left, int right) {
    int id = static_cast<int>(t.nodes.size());
    TreeNode n;
    n.id = id; n.name = name; n.is_leaf = false; n.op = op; n.left = left; n.right = right;
    t.nodes.push_back(std::move(n));
    return id;
}

BuiltTree build_section_3_2_tree() {
    BuiltTree t;
    t.nodes.reserve(11);
    int l2 = add_tree_leaf(t, "2", 2, 0);
    int l6 = add_tree_leaf(t, "6", 6, 1);
    int l3 = add_tree_leaf(t, "3", 3, 2);
    int l4 = add_tree_leaf(t, "4", 4, 3);
    int l7 = add_tree_leaf(t, "7", 7, 4);
    int l5 = add_tree_leaf(t, "5", 5, 5);
    int nC = add_tree_internal(t, "C", '*', l4, l2);
    int nB = add_tree_internal(t, "B", '+', nC, l5);
    int nA = add_tree_internal(t, "A", '*', l3, nB);
    int nD = add_tree_internal(t, "D", '+', l7, l6);
    int nR = add_tree_internal(t, "R", '+', nA, nD);
    t.root_id = nR;
    return t;
}

BuiltTree build_random_expr_tree(int num_leaves, uint64_t seed) {
    BuiltTree t;
    t.nodes.reserve(2 * num_leaves - 1);
    t.leaf_ids.reserve(num_leaves);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> val_dist(-20, 20);
    const char ops[3] = { '+', '-', '*' };
    std::uniform_int_distribution<int> op_dist(0, 2);

    std::vector<int> frontier;
    frontier.reserve(num_leaves);
    for (int i = 0; i < num_leaves; ++i) {
        frontier.push_back(add_tree_leaf(t, "L" + std::to_string(i), val_dist(rng)));
    }
    int k = 0;
    while (frontier.size() > 1) {
        std::uniform_int_distribution<size_t> pair_dist(0, frontier.size() - 2);
        size_t pos = pair_dist(rng);
        int pid = add_tree_internal(t, "N" + std::to_string(k++), ops[op_dist(rng)], frontier[pos], frontier[pos + 1]);
        frontier[pos] = pid;
        frontier[pos + 1] = frontier.back();
        frontier.pop_back();
    }
    t.root_id = frontier[0];
    return t;
}

BuiltTree build_chain_expr_tree(int num_leaves, uint64_t seed) {
    BuiltTree t;
    t.nodes.reserve(2 * num_leaves - 1);
    t.leaf_ids.reserve(num_leaves);
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> val_dist(-10, 10);
    const char ops[3] = { '+', '-', '*' };
    std::uniform_int_distribution<int> op_dist(0, 2);

    int curr = add_tree_leaf(t, "L0", val_dist(rng));
    for (int i = 1; i < num_leaves; ++i) {
        int nl = add_tree_leaf(t, "L" + std::to_string(i), val_dist(rng));
        curr = (i % 2 == 0)
            ? add_tree_internal(t, "C" + std::to_string(i), ops[op_dist(rng)], curr, nl)
            : add_tree_internal(t, "C" + std::to_string(i), ops[op_dist(rng)], nl, curr);
    }
    t.root_id = curr;
    return t;
}

void test_tree_contraction_and_parser(std::vector<BenchmarkRow>& summary) {
    print_section_header("БЛОК 3: Паралельне стиснення дерев та парсер арифметичних виразів");

    // 3.1 Контрольний приклад із підрозділу 3.2
    std::cout << "[3.1] Контрольний вираз E = (3 * (4 * 2 + 5)) + (7 + 6) = 52:\n";
    BuiltTree ex = build_section_3_2_tree();
    int64_t seq_ex = evaluate_sequential(ex.nodes, ex.root_id);
    ContractionStats par_ex = parallel_tree_contraction(ex.nodes, ex.root_id, ex.leaf_ids, false, 0, true);
    bool ex_ok = (par_ex.result == 52 && seq_ex == 52 && par_ex.surviving_leaf_id >= 0);
    assert(ex_ok);
    std::string ex_leaf_name = (par_ex.surviving_leaf_id >= 0) ? ex.nodes[par_ex.surviving_leaf_id].name : "?";
    std::cout << "  Фінальна функція на листку " << ex_leaf_name
              << ": f(x) = " << par_ex.final_func.to_string()
              << ", f(5) = " << par_ex.result << " " << status_tag(ex_ok) << "\n\n";

    // 3.2 Тестування рядкового парсера та 50 випадкових дерев
    std::cout << "[3.2] Перевірка парсера рядкових виразів та 50 випадкових дерев:\n";
    struct Case { const char* expr; int64_t expected; };
    const Case cases[] = {
        {"(3 * (4 * 2 + 5)) + (7 + 6)", 52},
        {"10 - 3 - 2", 5},
        {"2 + 3 * 4 - 5", 9},
        {"-(2 + 3) * (4 - 7)", 15},
        {"-5 + 2 * (-3 + 7)", 3},
        {"42", 42},
    };
    bool parser_ok = true;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        ParsedExpressionTree p = parse_arithmetic_expression(cases[i].expr);
        if (i == 0) {
            std::cout << "  Розібране дерево для \"" << cases[i].expr << "\":\n";
            print_expression_tree(p.nodes, p.root_id, std::cout);
        }
        int64_t s = evaluate_sequential(p.nodes, p.root_id);
        ContractionStats r = parallel_tree_contraction(p.nodes, p.root_id, p.leaf_ids, true, 100ULL + i, false);
        bool case_ok = (s == cases[i].expected && r.result == cases[i].expected);
        if (!case_ok) parser_ok = false;
        assert(case_ok);
        std::cout << "  \"" << cases[i].expr << "\" = " << r.result << " " << short_status_tag(case_ok) << "\n";
    }
    bool rnd_ok = true;
    for (int t = 1; t <= 50; ++t) {
        int nl = (t == 1) ? 1 : t * 20;
        BuiltTree rnd = build_random_expr_tree(nl, 1000ULL + t);
        int64_t s = evaluate_sequential(rnd.nodes, rnd.root_id);
        ContractionStats r = parallel_tree_contraction(rnd.nodes, rnd.root_id, rnd.leaf_ids, true, 5000ULL + t, false);
        bool tree_ok = (r.result == s && r.total_rakes == nl - 1);
        if (!tree_ok) rnd_ok = false;
        assert(tree_ok);
    }
    std::cout << "  50 випадкових дерев (1..1000 листків): " << status_tag(rnd_ok) << "\n\n";

    // 3.3 Вироджене дерево-ланцюг (200 000 листків)
    const int n_chain = 200'000;
    std::cout << "[3.3] Вироджене дерево-ланцюг (" << n_chain << " листків, висота " << (n_chain - 1) << "):\n";
    BuiltTree chain = build_chain_expr_tree(n_chain, 2026);
    auto tc0 = Clock::now();
    int64_t seq_chain = evaluate_sequential(chain.nodes, chain.root_id);
    auto tc1 = Clock::now();
    double seq_chain_ms = elapsed_ms(tc0, tc1);

    ContractionStats par_chain = parallel_tree_contraction(chain.nodes, chain.root_id, chain.leaf_ids, true, 777, false);
    bool chain_ok = (par_chain.result == seq_chain && par_chain.total_rakes == n_chain - 1);
    assert(chain_ok);
    double par_chain_total = par_chain.label_time_ms + par_chain.contract_time_ms;

    std::cout << "  Стартових потоків: " << par_chain.initial_ready_count
              << " | Послідовний: " << seq_chain_ms << " мс"
              << " | Розмітка: " << par_chain.label_time_ms << " мс"
              << " | Стиснення: " << par_chain.contract_time_ms << " мс"
              << " | Прискорення фази: " << (seq_chain_ms / par_chain.contract_time_ms) << "x\n"
              << "  Збіг з послідовним еталоном: " << status_tag(chain_ok) << "\n\n";

    summary.push_back({
        "Стиснення дерев (ланцюг)", "200 000 листків", seq_chain_ms, par_chain.contract_time_ms, par_chain_total, true, chain_ok
    });

    // 3.4 Велике випадкове дерево (500 000 листків)
    const int n_large = 500'000;
    std::cout << "[3.4] Велике випадкове дерево (" << n_large << " листків, " << (2 * n_large - 1) << " вузлів):\n";
    BuiltTree large = build_random_expr_tree(n_large, 9999);
    auto tl0 = Clock::now();
    int64_t seq_large = evaluate_sequential(large.nodes, large.root_id);
    auto tl1 = Clock::now();
    double seq_large_ms = elapsed_ms(tl0, tl1);

    ContractionStats par_large = parallel_tree_contraction(large.nodes, large.root_id, large.leaf_ids, true, 8888, false);
    bool large_ok = (par_large.result == seq_large && par_large.total_rakes == n_large - 1);
    assert(large_ok);
    double par_large_total = par_large.label_time_ms + par_large.contract_time_ms;

    std::cout << "  Стартових потоків: " << par_large.initial_ready_count
              << " | Послідовний: " << seq_large_ms << " мс"
              << " | Розмітка: " << par_large.label_time_ms << " мс"
              << " | Стиснення: " << par_large.contract_time_ms << " мс"
              << " | Прискорення фази: " << (seq_large_ms / par_large.contract_time_ms) << "x\n"
              << "  Збіг з послідовним еталоном: " << status_tag(large_ok) << "\n";

    summary.push_back({
        "Стиснення дерев (випадкове)", "500 000 листків", seq_large_ms, par_large.contract_time_ms, par_large_total, true,
        ex_ok && parser_ok && rnd_ok && large_ok
    });
}

// =============================================================================
// БЛОК 4: Паралельне вибіркове сортування (розділ 3.3)
// =============================================================================
void test_parallel_sorting(std::vector<BenchmarkRow>& summary) {
    print_section_header("БЛОК 4: Паралельне рандомізоване вибіркове сортування (Sample Sort)");

    // 4.1 Контрольний приклад (n = 12)
    std::vector<int> small_arr = { 12, 2, 4, 3, 5, 10, 1, 9, 11, 7, 6, 8 };
    std::vector<int> small_expected = small_arr;
    std::sort(small_expected.begin(), small_expected.end());
    std::cout << "[4.1] Контрольний масив (n = 12): ";
    for (int x : small_arr) std::cout << x << " ";
    std::cout << "\n";

    SortConfig small_cfg;
    small_cfg.threshold = 3;
    comparison_sort(small_arr, small_cfg);
    bool small_ok = (small_arr == small_expected);
    assert(small_ok);
    std::cout << "      Відсортований масив: ";
    for (int x : small_arr) std::cout << x << " ";
    std::cout << " " << status_tag(small_ok) << "\n\n";

    // 4.2 Порівняльний бенчмарк (n = 1 000 000)
    const size_t n_sort = 1'000'000;
    std::cout << "[4.2] Порівняльний аналіз (n = " << n_sort << " випадкових елементів):\n";

    std::vector<int> base_data(n_sort);
    std::mt19937 gen(2026);
    std::uniform_int_distribution<int> dis(1, static_cast<int>(n_sort));
    for (int& x : base_data) x = dis(gen);

    std::vector<int> seq_data = base_data;
    auto ts0 = Clock::now();
    std::sort(seq_data.begin(), seq_data.end());
    auto ts1 = Clock::now();
    double seq_ms = elapsed_ms(ts0, ts1);

    std::vector<int> tbb_data = base_data;
    auto tt0 = Clock::now();
    tbb::parallel_sort(tbb_data.begin(), tbb_data.end());
    auto tt1 = Clock::now();
    double tbb_ms = elapsed_ms(tt0, tt1);

    std::vector<int> par_data = base_data;
    SortConfig cfg;
    cfg.threshold = 10'000;
    auto tp0 = Clock::now();
    comparison_sort(par_data, cfg);
    auto tp1 = Clock::now();
    double par_ms = elapsed_ms(tp0, tp1);

    bool ok = std::is_sorted(par_data.begin(), par_data.end()) && (par_data == seq_data) && (tbb_data == seq_data);
    assert(ok);

    std::cout << "  Послідовний std::sort:                  " << seq_ms << " мс\n";
    std::cout << "  Бібліотечний tbb::parallel_sort:        " << tbb_ms << " мс (прискорення "
              << (seq_ms / tbb_ms) << "x)\n";
    std::cout << "  Реалізований sample sort (threshold=10k):" << par_ms << " мс (відн. std::sort "
              << (seq_ms / par_ms) << "x)\n";
    std::cout << "  Поелементна верифікація:                " << status_tag(ok) << "\n";

    summary.push_back({
        "Вибіркове сортування", "n = 1 000 000", seq_ms, par_ms, par_ms, false, small_ok && ok
    });
}

// =============================================================================
// БЛОК 5: Паралельні операції над впорядкованими множинами (розділ 3.3)
// =============================================================================
std::vector<int> make_sorted_unique_set(size_t count, int max_val, uint64_t seed) {
    std::mt19937 rng(static_cast<unsigned int>(seed));
    std::uniform_int_distribution<int> dist(1, max_val);
    std::vector<int> v;
    v.reserve(count);
    for (size_t i = 0; i < count; ++i) v.push_back(dist(rng));
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

void test_set_set_operations(std::vector<BenchmarkRow>& summary) {
    print_section_header("БЛОК 5: Паралельні операції над впорядкованими множинами (WBB[alpha])");

    // 5.1 Контрольний приклад із підрозділу 3.3
    std::vector<int> setA = { 1, 3, 4, 6, 8, 10, 11, 12, 13, 15 };
    std::vector<int> setB = { 1, 2, 5, 8, 11, 14 };
    auto T1 = build_balanced_from_sorted(setA, 0, static_cast<int>(setA.size()));
    auto T2 = build_balanced_from_sorted(setB, 0, static_cast<int>(setB.size()));

    std::vector<int> par_inter, par_union, par_diff;
    flatten_tree(parallel_set_operation(T1, T2, SetOperation::Intersection), par_inter);
    flatten_tree(parallel_set_operation(T1, T2, SetOperation::Union), par_union);
    flatten_tree(parallel_set_operation(T1, T2, SetOperation::Difference_T1_T2), par_diff);

    std::vector<int> exp_inter = { 1, 8, 11 };
    std::vector<int> exp_union = { 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15 };
    std::vector<int> exp_diff = { 3, 4, 6, 10, 12, 13, 15 };
    bool demo_ok = (par_inter == exp_inter && par_union == exp_union && par_diff == exp_diff);
    assert(demo_ok);

    std::cout << "[5.1] Контрольний приклад (|S1| = 10, |S2| = 6):\n";
    std::cout << "  S1:         "; for (int x : setA) std::cout << x << " "; std::cout << "\n";
    std::cout << "  S2:         "; for (int x : setB) std::cout << x << " "; std::cout << "\n";
    std::cout << "  Перетин:    "; for (int x : par_inter) std::cout << x << " "; std::cout << "\n";
    std::cout << "  Об'єднання: "; for (int x : par_union) std::cout << x << " "; std::cout << "\n";
    std::cout << "  Різниця:    "; for (int x : par_diff) std::cout << x << " "; std::cout << "\n";
    std::cout << "  Перевірка результатів: " << status_tag(demo_ok) << "\n\n";

    // 5.2 Асиметричний пакетний режим (n ~ 100 000, m ~ 1 000)
    std::vector<int> bigA = make_sorted_unique_set(120'000, 500'000, 111);
    std::vector<int> smallB = make_sorted_unique_set(1'050, 500'000, 222);
    auto treeBigA = build_balanced_from_sorted(bigA, 0, static_cast<int>(bigA.size()));
    auto treeSmallB = build_balanced_from_sorted(smallB, 0, static_cast<int>(smallB.size()));

    std::cout << "[5.2] Асиметричний пакетний режим (|S1| = " << bigA.size()
              << ", |S2| = " << smallB.size() << "):\n";

    std::vector<int> stl_inter, stl_union, stl_diff;
    auto tsi0 = Clock::now();
    std::set_intersection(bigA.begin(), bigA.end(), smallB.begin(), smallB.end(), std::back_inserter(stl_inter));
    auto tsi1 = Clock::now();
    double stl_inter_ms = elapsed_ms(tsi0, tsi1);

    auto tpi0 = Clock::now();
    auto par_inter_tree = parallel_set_operation(treeBigA, treeSmallB, SetOperation::Intersection);
    auto tpi1 = Clock::now();
    double par_inter_ms = elapsed_ms(tpi0, tpi1);

    std::vector<int> check_inter;
    flatten_tree(par_inter_tree, check_inter);
    bool inter_ok = (check_inter == stl_inter);
    assert(inter_ok);

    std::set_union(bigA.begin(), bigA.end(), smallB.begin(), smallB.end(), std::back_inserter(stl_union));
    auto tpu0 = Clock::now();
    auto par_union_tree = parallel_set_operation(treeBigA, treeSmallB, SetOperation::Union);
    auto tpu1 = Clock::now();
    double par_union_ms = elapsed_ms(tpu0, tpu1);
    std::vector<int> check_union;
    flatten_tree(par_union_tree, check_union);
    bool union_ok = (check_union == stl_union);
    assert(union_ok);

    std::set_difference(bigA.begin(), bigA.end(), smallB.begin(), smallB.end(), std::back_inserter(stl_diff));
    auto tpd0 = Clock::now();
    auto par_diff_tree = parallel_set_operation(treeBigA, treeSmallB, SetOperation::Difference_T1_T2);
    auto tpd1 = Clock::now();
    double par_diff_ms = elapsed_ms(tpd0, tpd1);
    std::vector<int> check_diff;
    flatten_tree(par_diff_tree, check_diff);
    bool diff_ok = (check_diff == stl_diff);
    assert(diff_ok);

    std::cout << "  Перетин:    STL=" << stl_inter_ms << " мс | WBB-паралельно=" << par_inter_ms
              << " мс (спільних: " << check_inter.size() << ") " << short_status_tag(inter_ok) << "\n";
    std::cout << "  Об'єднання: WBB-паралельно=" << par_union_ms
              << " мс (всього: " << check_union.size() << ") " << short_status_tag(union_ok) << "\n";
    std::cout << "  Різниця:    WBB-паралельно=" << par_diff_ms
              << " мс (залишилось: " << check_diff.size() << ") " << short_status_tag(diff_ok) << "\n\n";

    summary.push_back({
        "Перетин множин (m << n)", "100k vs 1k", stl_inter_ms, par_inter_ms, par_inter_ms, false,
        demo_ok && inter_ok && union_ok && diff_ok
    });

    // 5.3 Збалансований режим (n ~ 50 000, m ~ 50 000)
    std::vector<int> balA = make_sorted_unique_set(55'000, 200'000, 333);
    std::vector<int> balB = make_sorted_unique_set(55'000, 200'000, 444);
    auto treeBalA = build_balanced_from_sorted(balA, 0, static_cast<int>(balA.size()));
    auto treeBalB = build_balanced_from_sorted(balB, 0, static_cast<int>(balB.size()));

    std::vector<int> stl_bal_inter, stl_bal_union, stl_bal_diff;
    auto tsb0 = Clock::now();
    std::set_intersection(balA.begin(), balA.end(), balB.begin(), balB.end(), std::back_inserter(stl_bal_inter));
    auto tsb1 = Clock::now();
    double stl_bal_ms = elapsed_ms(tsb0, tsb1);

    auto tpb0 = Clock::now();
    auto par_bal_tree = parallel_set_operation(treeBalA, treeBalB, SetOperation::Intersection);
    auto tpb1 = Clock::now();
    double par_bal_ms = elapsed_ms(tpb0, tpb1);

    std::vector<int> check_bal_inter;
    flatten_tree(par_bal_tree, check_bal_inter);
    bool bal_inter_ok = (check_bal_inter == stl_bal_inter);
    assert(bal_inter_ok);

    std::set_union(balA.begin(), balA.end(), balB.begin(), balB.end(), std::back_inserter(stl_bal_union));
    auto tpbu0 = Clock::now();
    auto par_bal_union_tree = parallel_set_operation(treeBalA, treeBalB, SetOperation::Union);
    auto tpbu1 = Clock::now();
    double par_bal_union_ms = elapsed_ms(tpbu0, tpbu1);
    std::vector<int> check_bal_union;
    flatten_tree(par_bal_union_tree, check_bal_union);
    bool bal_union_ok = (check_bal_union == stl_bal_union);
    assert(bal_union_ok);

    std::set_difference(balA.begin(), balA.end(), balB.begin(), balB.end(), std::back_inserter(stl_bal_diff));
    auto tpbd0 = Clock::now();
    auto par_bal_diff_tree = parallel_set_operation(treeBalA, treeBalB, SetOperation::Difference_T1_T2);
    auto tpbd1 = Clock::now();
    double par_bal_diff_ms = elapsed_ms(tpbd0, tpbd1);
    std::vector<int> check_bal_diff;
    flatten_tree(par_bal_diff_tree, check_bal_diff);
    bool bal_diff_ok = (check_bal_diff == stl_bal_diff);
    assert(bal_diff_ok);

    std::cout << "[5.3] Збалансований режим (|S1| = " << balA.size()
              << ", |S2| = " << balB.size() << "):\n";
    std::cout << "  Перетин:    STL=" << stl_bal_ms << " мс | WBB-паралельно=" << par_bal_ms
              << " мс (спільних: " << check_bal_inter.size() << ") " << short_status_tag(bal_inter_ok) << "\n";
    std::cout << "  Об'єднання: WBB-паралельно=" << par_bal_union_ms
              << " мс (всього: " << check_bal_union.size() << ") " << short_status_tag(bal_union_ok) << "\n";
    std::cout << "  Різниця:    WBB-паралельно=" << par_bal_diff_ms
              << " мс (залишилось: " << check_bal_diff.size() << ") " << short_status_tag(bal_diff_ok) << "\n";

    summary.push_back({
        "Перетин множин (m ~ n)", "50k vs 50k", stl_bal_ms, par_bal_ms, par_bal_ms, false,
        bal_inter_ok && bal_union_ok && bal_diff_ok
    });
}

// =============================================================================
// БЛОК 6: Зведена таблиця порівняльного аналізу результатів
// =============================================================================
size_t utf8_len(const std::string& s) {
    size_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++count;
    }
    return count;
}

std::string pad_utf8(const std::string& s, size_t width, bool align_left = true) {
    size_t len = utf8_len(s);
    if (len >= width) return s + " ";
    std::string spaces(width - len, ' ');
    return align_left ? (s + spaces) : (spaces + s);
}

void print_comparative_summary(const std::vector<BenchmarkRow>& rows) {
    print_section_header("БЛОК 6: ЗВЕДЕНИЙ ПОРІВНЯЛЬНИЙ АНАЛІЗ АЛГОРИТМІВ (Intel TBB)");
    std::cout << "Доступно апаратних потоків TBB: " << tbb::info::default_concurrency() << "\n\n";

    std::cout << pad_utf8("Алгоритм", 31, true)
              << pad_utf8("Розмірність", 18, true)
              << pad_utf8("Посл., мс", 12, false)
              << pad_utf8("Фаза, мс", 12, false)
              << pad_utf8("Повн., мс", 12, false)
              << pad_utf8("Приск. (ф/п)", 16, false)
              << "  Статус\n";
    std::cout << std::string(110, '-') << "\n";

    for (const auto& r : rows) {
        auto fmt_num = [](double v) {
            std::ostringstream os;
            os << std::fixed << std::setprecision(3) << v;
            return os.str();
        };
        std::ostringstream sp;
        sp << std::fixed << std::setprecision(2);
        if (r.has_separate_phase) {
            sp << (r.seq_ms / r.par_phase_ms) << "x / " << (r.seq_ms / r.par_total_ms) << "x";
        } else {
            sp << (r.seq_ms / r.par_total_ms) << "x";
        }

        std::cout << pad_utf8(r.name, 31, true)
                  << pad_utf8(r.size_label, 18, true)
                  << pad_utf8(fmt_num(r.seq_ms), 12, false)
                  << pad_utf8(fmt_num(r.has_separate_phase ? r.par_phase_ms : r.par_total_ms), 12, false)
                  << pad_utf8(fmt_num(r.par_total_ms), 12, false)
                  << pad_utf8(sp.str(), 16, false)
                  << "  " << (r.passed ? "[OK]" : "[ERR]") << "\n";
    }
    std::cout << std::string(110, '-') << "\n";
}

std::string trim_copy(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

void run_interactive_expression_evaluator() {
    print_section_header("ІНТЕРАКТИВНИЙ РЕЖИМ: Обчислення виразів методом стиснення дерев");
    std::string line;
    while (true) {
        std::cout << "\nВведіть арифметичний вираз (+, -, *, дужки; Enter або 'exit' для завершення):\n> ";
        if (!std::getline(std::cin, line)) break;
        std::string expr = trim_copy(line);
        if (expr.empty() || expr == "exit" || expr == "q" || expr == "вихід") break;

        try {
            ParsedExpressionTree parsed = parse_arithmetic_expression(expr);
            std::cout << "Побудовано дерево: листків = " << parsed.leaf_ids.size()
                      << ", вузлів = " << parsed.nodes.size() << ".\n";
            if (parsed.leaf_ids.size() <= 32) {
                print_expression_tree(parsed.nodes, parsed.root_id, std::cout);
            }
            int64_t seq_val = evaluate_sequential(parsed.nodes, parsed.root_id);
            bool trace = (parsed.leaf_ids.size() <= 16);
            ContractionStats par = parallel_tree_contraction(
                parsed.nodes, parsed.root_id, parsed.leaf_ids, true, 42, trace);
            bool match = (par.result == seq_val && par.surviving_leaf_id >= 0);
            assert(match);
            std::string leaf_name = (par.surviving_leaf_id >= 0) ? parsed.nodes[par.surviving_leaf_id].name : "?";
            std::cout << "  Фінальна функція: f(x) = " << par.final_func.to_string()
                      << " на листку " << leaf_name
                      << " -> результат = " << par.result << " (еталон: " << seq_val << ") "
                      << status_tag(match) << "\n";
        } catch (const std::exception& e) {
            std::cout << "  [ПОМИЛКА ПАРСИНГУ]: " << e.what() << "\n";
        }
    }
}

} // namespace

int main() {
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif

    std::cout << std::fixed << std::setprecision(3);

    std::vector<BenchmarkRow> summary;
    test_random_permutation(summary);
    test_list_contraction(summary);
    test_tree_contraction_and_parser(summary);
    test_parallel_sorting(summary);
    test_set_set_operations(summary);
    print_comparative_summary(summary);
    //run_interactive_expression_evaluator();

    bool all_passed = std::all_of(summary.begin(), summary.end(), [](const BenchmarkRow& r) { return r.passed; });
    return all_passed ? 0 : 1;
}
