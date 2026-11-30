#include "expr_parser.h"

#include <cctype>
#include <cstdint>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>

namespace {

class ExpressionParser {
public:
    explicit ExpressionParser(const std::string& src) : src_(src) {}

    ParsedExpressionTree parse() {
        skip_ws();
        if (eof()) {
            throw std::runtime_error("Порожній вираз.");
        }

        int root = parse_expr(0);
        skip_ws();
        if (!eof()) {
            throw std::runtime_error(
                "Неочікуваний символ '" + std::string(1, peek()) +
                "' на позиції " + std::to_string(pos_ + 1) + ".");
        }

        tree_.root_id = root;
        return std::move(tree_);
    }

private:
    static constexpr int kMaxDepth = 512;

    const std::string& src_;
    size_t pos_ = 0;
    int internal_counter_ = 0;
    ParsedExpressionTree tree_;

    bool eof() const { return pos_ >= src_.size(); }

    char peek() const { return src_[pos_]; }

    void skip_ws() {
        while (!eof() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
            ++pos_;
        }
    }

    int add_leaf(int64_t value) {
        int id = static_cast<int>(tree_.nodes.size());
        TreeNode node;
        node.id = id;
        node.name = std::to_string(value);
        node.is_leaf = true;
        node.value = value;
        tree_.nodes.push_back(std::move(node));
        tree_.leaf_ids.push_back(id);
        return id;
    }

    int add_internal(char op, int left, int right) {
        int id = static_cast<int>(tree_.nodes.size());
        TreeNode node;
        node.id = id;
        node.name = "N" + std::to_string(++internal_counter_);
        node.is_leaf = false;
        node.op = op;
        node.left = left;
        node.right = right;
        tree_.nodes.push_back(std::move(node));
        return id;
    }

    int64_t parse_number(bool negative) {
        size_t start_pos = pos_;
        uint64_t limit = negative
            ? (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)
            : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

        uint64_t acc = 0;
        while (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) {
            uint64_t digit = static_cast<uint64_t>(peek() - '0');
            if (acc > (limit - digit) / 10ULL) {
                throw std::runtime_error(
                    "Переповнення 64-бітного цілого числа на позиції " +
                    std::to_string(start_pos + 1) + ".");
            }
            acc = acc * 10ULL + digit;
            ++pos_;
        }

        if (negative) {
            return static_cast<int64_t>(0ULL - acc);
        }
        return static_cast<int64_t>(acc);
    }

    int parse_expr(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("Перевищено максимальну глибину вкладеності виразу.");
        }

        int left = parse_term(depth + 1);
        while (true) {
            skip_ws();
            if (!eof() && (peek() == '+' || peek() == '-')) {
                char op = peek();
                ++pos_;
                int right = parse_term(depth + 1);
                left = add_internal(op, left, right);
            } else {
                break;
            }
        }
        return left;
    }

    int parse_term(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("Перевищено максимальну глибину вкладеності виразу.");
        }

        int left = parse_unary(depth + 1);
        while (true) {
            skip_ws();
            if (!eof() && peek() == '*') {
                ++pos_;
                int right = parse_unary(depth + 1);
                left = add_internal('*', left, right);
            } else if (!eof() && peek() == '/') {
                throw std::runtime_error(
                    "Оператор ділення '/' на позиції " + std::to_string(pos_ + 1) +
                    " не підтримується (підтримуються лише +, -, *).");
            } else {
                break;
            }
        }
        return left;
    }

    int parse_unary(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("Перевищено максимальну глибину вкладеності виразу.");
        }

        skip_ws();
        if (!eof() && peek() == '+') {
            ++pos_;
            return parse_unary(depth + 1);
        }
        if (!eof() && peek() == '-') {
            ++pos_;
            skip_ws();
            if (!eof() && std::isdigit(static_cast<unsigned char>(peek()))) {
                return add_leaf(parse_number(true));
            }
            // Для загального підвиразу -E будуємо суворо бінарний вузол (0 - E)
            int zero = add_leaf(0);
            int subexpr = parse_unary(depth + 1);
            return add_internal('-', zero, subexpr);
        }
        return parse_primary(depth + 1);
    }

    int parse_primary(int depth) {
        skip_ws();
        if (eof()) {
            throw std::runtime_error(
                "Неочікуваний кінець виразу на позиції " + std::to_string(pos_ + 1) +
                " (очікувалося число або '(').");
        }

        char c = peek();
        if (std::isdigit(static_cast<unsigned char>(c))) {
            return add_leaf(parse_number(false));
        }

        if (c == '(') {
            size_t open_pos = pos_;
            ++pos_;
            int inner = parse_expr(depth + 1);
            skip_ws();
            if (eof() || peek() != ')') {
                throw std::runtime_error(
                    "Очікувалася закриваюча дужка ')' для дужки на позиції " +
                    std::to_string(open_pos + 1) + ".");
            }
            ++pos_;
            return inner;
        }

        if (c == '/') {
            throw std::runtime_error(
                "Оператор ділення '/' на позиції " + std::to_string(pos_ + 1) +
                " не підтримується (підтримуються лише +, -, *).");
        }

        throw std::runtime_error(
            "Неочікуваний символ '" + std::string(1, c) + "' на позиції " +
            std::to_string(pos_ + 1) + " (очікувалося число або '(').");
    }
};

void print_subtree(
    const std::vector<TreeNode>& nodes,
    int id,
    const std::string& prefix,
    bool is_tail,
    bool is_root,
    std::ostream& out) {
    if (id < 0 || id >= static_cast<int>(nodes.size())) return;

    const TreeNode& node = nodes[id];
    if (!is_root) {
        out << prefix << (is_tail ? "└── " : "├── ");
    } else {
        out << "  ";
    }

    if (node.is_leaf) {
        out << "[" << node.value << "]\n";
    } else {
        out << node.name << " ('" << node.op << "')\n";
        std::string child_prefix = is_root ? "  " : (prefix + (is_tail ? "    " : "│   "));
        print_subtree(nodes, node.left, child_prefix, false, false, out);
        print_subtree(nodes, node.right, child_prefix, true, false, out);
    }
}

} // namespace

ParsedExpressionTree parse_arithmetic_expression(const std::string& input) {
    ExpressionParser parser(input);
    return parser.parse();
}

void print_expression_tree(const std::vector<TreeNode>& nodes, int root_id, std::ostream& out) {
    print_subtree(nodes, root_id, "", true, true, out);
}
