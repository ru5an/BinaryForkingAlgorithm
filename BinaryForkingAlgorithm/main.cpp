#include <iostream>
#include <tbb/tbb.h>

#include "list_contraction.h"
#include "set_set_operations.h"
#include "parallel_sorting.h"

void list_ranking_test() {
    Node* a = new Node{ 'A', 8 };
    Node* b = new Node{ 'B', 2 };
    Node* c = new Node{ 'C', 4 };
    Node* d = new Node{ 'D', 1 };
    Node* e = new Node{ 'E', 6 };
    Node* f = new Node{ 'F', 5 };
    Node* g = new Node{ 'G', 3 };
    Node* h = new Node{ 'H', 7 };

    link_nodes(a, b);
    link_nodes(b, c);
    link_nodes(c, d);
    link_nodes(d, e);
    link_nodes(e, f);
    link_nodes(f, g);
    link_nodes(g, h);

    std::vector<Node*> nodes = { a, b, c, d, e, f, g, h };

    std::cout << "Список вершин:\t\t\t";

    for (size_t i = 0; i < nodes.size() - 2; ++i)
        std::cout << nodes[i]->name << "->";

    std::cout << nodes[nodes.size() - 1]->name << std::endl;

    std::cout << "Відповідні пріоритети вершин:\t";

    for (size_t i = 0; i < nodes.size() - 2; ++i)
        std::cout << nodes[i]->priority << "->";

    std::cout << nodes[nodes.size() - 1]->priority << std::endl;

    parallel_list_contraction(nodes);

    for (Node* node : nodes) {
        if (node->prev == nullptr && node->next == nullptr)
            std::cout << std::endl << "Остання вершина після стиснення: " << node->name << " з пріорітетом " << node->priority << std::endl;
    }

    Node* root = parallel_list_ranking(nodes);

    std::cout << "\nРезультати обчислень:\n";
    for (Node* node : nodes) {
        std::cout << "Вузол [" << node->name << "] -> Ранг від голови: "
            << node->rank_prev << ", Ранг до хвоста: " << node->rank_next << "\n";
    }

    std::cout << std::endl << "Побудоване дерево залежностей:" << std::endl;

    print_dependency_tree(root);

    for (Node* node : nodes) delete node;
}

void parallel_sorting_test() {
    const size_t N = 1'000'000;
    std::vector<int> data(N);

    std::mt19937 gen(static_cast<unsigned int>(std::chrono::system_clock::now().time_since_epoch().count()));
    std::uniform_int_distribution<> dis(1, N);

    std::cout << "Генерація " << N << " випадкових елементів..." << std::endl;
    for (int& x : data) {
        x = dis(gen);
    }

    if (!std::is_sorted(data.begin(), data.end()))
        std::cout << "Вхідний масив не відсортовано.";

    std::cout << std::endl;

    SortConfig config;
    config.threshold = 10'000;

    std::cout << "Початок сортування..." << std::endl;
    auto start = std::chrono::high_resolution_clock::now();

    comparison_sort(data, config);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    bool is_ok = std::is_sorted(data.begin(), data.end());

    std::cout << "-----------------------------------" << std::endl;
    std::cout << "Результат: " << (is_ok ? "УСПІШНО (Відсортовано)" : "ПОМИЛКА (Не відсортовано)") << std::endl;
    std::cout << "Час виконання: " << diff.count() << " секунд" << std::endl;
    std::cout << "-----------------------------------" << std::endl;
}

void set_set_operations_test() {
    std::vector<int> setA = { 1, 3, 4, 6, 8, 10, 11, 12, 13, 15 };
    std::vector<int> setB = { 1, 2, 5, 8, 11, 14 };
    
    auto T1 = build_balanced_from_sorted(setA, 0, setA.size());
    auto T2 = build_balanced_from_sorted(setB, 0, setB.size());

    std::cout << "Множина А: ";
    for (int elementA : setA)
        std::cout << elementA << " ";
    std::cout << std::endl;

    std::cout << "Множина В: ";
    for (int elementB : setB)
        std::cout << elementB << " ";
    std::cout << std::endl;
    
    std::cout << "--- Запуск паралельного перетину ---" << std::endl;
    auto inter_res = parallel_set_operation(T1, T2, SetOperation::Intersection);
    
    std::vector<int> final_elements;
    flatten_tree(inter_res, final_elements);
    
    std::cout << "Результат перетину: ";
    for (int val : final_elements) std::cout << val << " ";

    std::cout << std::endl << "--- Запуск паралельного об'єднання ---" << std::endl;
    auto union_res = parallel_set_operation(T1, T2, SetOperation::Union);

    final_elements = {};

    flatten_tree(union_res, final_elements);

    std::cout << "Результат об'єднання: ";
    for (int val : final_elements) std::cout << val << " ";

    std::cout << std::endl << "--- Запуск паралельної різниці ---" << std::endl;
    auto diff_res = parallel_set_operation(T1, T2, SetOperation::Difference_T1_T2);

    final_elements = {};

    flatten_tree(diff_res, final_elements);

    std::cout << "Результат різниці: ";
    for (int val : final_elements) std::cout << val << " ";
}

int main()
{
    SetConsoleCP(65001);
    SetConsoleOutputCP(65001);

    list_ranking_test();
    std::cout << std::endl;
    set_set_operations_test();
    std::cout << std::endl;
    parallel_sorting_test();
    std::cout << std::endl;

    return 0;
}
