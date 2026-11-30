#pragma once

#include "tree_contraction.h"

#include <iosfwd>
#include <string>
#include <vector>

/**
 * Результат розбору арифметичного виразу у строго бінарне дерево.
 */
struct ParsedExpressionTree {
    std::vector<TreeNode> nodes;
    int root_id = -1;
    std::vector<int> leaf_ids;
};

/**
 * Розбирає рядок з арифметичним виразом (підтримуються 64-бітні цілі числа,
 * бінарні операції +, -, *, унарні + та -, дужки (...) і пробіли) та будує
 * строго бінарне дерево, придатне для паралельного стиснення.
 *
 * У разі синтаксичної помилки викидає std::runtime_error з описом та позицією.
 */
ParsedExpressionTree parse_arithmetic_expression(const std::string& input);

/**
 * Друкує наочну деревоподібну структуру розібраного арифметичного виразу.
 */
void print_expression_tree(const std::vector<TreeNode>& nodes, int root_id, std::ostream& out);
