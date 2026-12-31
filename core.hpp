// core.hpp - the engine: tensor.cpp from gpt-from-scratch-cpp without its two mains.
// Only the MATMUL case of backward_step is different (marked CHANGED): same result, faster.
#pragma once
#include <iostream>
#include <iomanip>
#include <vector>
#include <unordered_set>
#include <stdexcept>
#include <memory>
#include <functional>
#include <cmath>
#include <set>
#include <string>
#include <fstream>
#include <iterator>
#include <algorithm>
#include <cctype>
#include <random>
#include <limits>
#include <filesystem>
#include <numeric>

const double NEGATIVE_INF = -std::numeric_limits<double>::infinity();

enum class Operator { NONE, ADD, MATMUL, CROSS_ENTROPY, EMBEDDING, RELU, LAYER_NORM, TRANSPOSE, SCALE, CAUSAL_MASK, SOFTMAX };

struct TensorNode {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<double> data;
    std::vector<double> grads;
    std::vector<std::shared_ptr<TensorNode>> inputs = {};
    Operator op = Operator::NONE;
    std::vector<double> probs = {};
    std::vector<std::size_t> targets = {};
    std::vector<std::size_t> ids = {};
    std::vector<double> spreads = {};
    double factor = 1.0;

    double& data_at(std::size_t row, std::size_t col) {
        return this->data[(row*this->cols)+col];
    }

    double data_at(std::size_t row, std::size_t col) const {
        return data[(row*cols)+col];
    }

    double& grad_at(std::size_t row, std::size_t col) {
        return this->grads[(row*this->cols)+col];
    }

    double grad_at(std::size_t row, std::size_t col) const {
        return grads[(row*cols)+col];
    }
};

struct Tensor {
    std::shared_ptr<TensorNode> node;

    Tensor(std::size_t num_rows, std::size_t num_cols)
    : node(std::make_shared<TensorNode>(num_rows, num_cols, std::vector<double>(num_cols*num_rows), std::vector<double>(num_cols*num_rows))) {}

    double& data_at(std::size_t row, std::size_t col) {
        return this->node->data_at(row, col);
    }

    double data_at(std::size_t row, std::size_t col) const {
        return node->data_at(row, col);
    }

    double& grad_at(std::size_t row, std::size_t col) {
        return this->node->grad_at(row, col);
    }

    double grad_at(std::size_t row, std::size_t col) const {
        return node->grad_at(row, col);
    }

    void print_data() const {
        for (std::size_t i=0; i<this->node->rows; i++) {
            for (std::size_t j=0; j<this->node->cols; j++) {
                std::cout << data_at(i, j) << " ";
            }
            std::cout << "\n";
        }
    }


    void print_grad() const {
        for (std::size_t i=0; i<this->node->rows; i++) {
            for (std::size_t j=0; j<this->node->cols; j++) {
                std::cout << grad_at(i, j) << " ";
            }
            std::cout << "\n";
        }
    }
};

Tensor layer_norm(const Tensor& x);
Tensor attention(const Tensor& x, const Tensor& Wk, const Tensor& Wq, const Tensor& Wv);
Tensor mlp(const Tensor& x, const Tensor& W1, const Tensor& W2);
Tensor operator+(const Tensor& a, const Tensor& b);

struct Block {
    Tensor Wk;
    Tensor Wq;
    Tensor Wv;
    Tensor W1;
    Tensor W2;

    explicit Block(std::size_t size) :
    Wk(size, size), Wq(size, size), Wv(size, size), W1(size, 4*size), W2(4*size, size) {}

    Tensor forward(const Tensor& x) const {
        const Tensor h = x + attention(layer_norm(x), Wk, Wq, Wv);
        return (h + mlp(layer_norm(h), W1, W2));
    }
};

Tensor embed(const Tensor& letters, const Tensor& positions, const std::vector<std::size_t>& ids);
Tensor matmul(const Tensor& t1, const Tensor& t2);

struct GPT {
    Tensor letters;
    Tensor positions;
    std::vector<Block> blocks;
    Tensor W;

    GPT(std::size_t size_vocab, std::size_t max_length, std::size_t size, std::size_t count_blocks) :
    letters(size_vocab, size), positions(max_length, size), W(size, size_vocab) {
        for (std::size_t i=0; i<count_blocks; i++) blocks.emplace_back(size);
    }

    Tensor forward(const std::vector<std::size_t>& ids) const {
        Tensor t = embed(letters, positions, ids);
        for (const Block& block : blocks) {
            t = block.forward(t);
        }
        return matmul(layer_norm(t), W);
    }

    std::vector<Tensor> params() const {
        std::vector<Tensor> v{letters, positions};
        for (const Block& block : blocks) {
            v.push_back(block.Wk);
            v.push_back(block.Wq);
            v.push_back(block.Wv);
            v.push_back(block.W1);
            v.push_back(block.W2);
        }
        v.push_back(W);

        return v;
    }
};

struct Adam {
    std::vector<std::vector<double>> m;
    std::vector<std::vector<double>> v;
    double rate;
    int t = 0;


    Adam(const std::vector<Tensor>& params, double rate) : rate(rate) {
        for (const Tensor& param : params) {
            m.emplace_back(param.node->data.size(), 0.0);
            v.emplace_back(param.node->data.size(), 0.0);
        }
    }

    void step(const std::vector<Tensor>& params) {
        t++;
        const double fix_m = 1.0 - std::pow(0.9, t);
        const double fix_v = 1.0 - std::pow(0.999, t);

        for (size_t p=0; p<params.size(); p++) {
            std::vector<double>& data = params[p].node->data;
            std::vector<double>& grads = params[p].node->grads;
            for (size_t i=0; i<data.size(); i++) {
                const double grad = grads[i];
                m[p][i] = 0.9 * m[p][i] + 0.1 * grad;
                v[p][i] = 0.999 * v[p][i] + 0.001 * grad * grad;
                const double m_hat = m[p][i] / fix_m;
                const double v_hat = v[p][i] / fix_v;
                data[i] -= rate*m_hat / (std::sqrt(v_hat) + 1e-8);
                grads[i] = 0.0;
            }
        }
    }
};

void save(const std::vector<Tensor>& params, const std::string& path) {
    const std::string temp = path + ".tmp";
    {
        std::ofstream out(temp, std::ios::binary);
        if (!out) throw std::runtime_error("could not open " + temp);
        for (const Tensor& param : params) {
            const std::vector<double>& data = param.node->data;
            out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
        }
        if (!out) throw std::runtime_error("could not write " + temp);
    }
    std::filesystem::rename(temp, path);   // a half-written file never replaces a good one
}

void load(const std::vector<Tensor>& params, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("could not open " + path);
    for (const Tensor& param : params) {
        std::vector<double>& data = param.node->data;
        in.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(double));
    }
    if (!in) throw std::runtime_error(path + " is too short for this model");
}

Tensor operator+(const Tensor& t1, const Tensor& t2) {
    if (t1.node->cols != t2.node->cols || t1.node->rows != t2.node->rows) throw std::invalid_argument("operator+: attempted to add two tensors of different sizes");

    Tensor t(t1.node->rows, t1.node->cols);

    for (std::size_t i=0; i<t1.node->data.size(); i++) {
        t.node->data[i] = t1.node->data[i] + t2.node->data[i];
    }

    t.node->inputs.push_back(t1.node);
    t.node->inputs.push_back(t2.node);
    t.node->op = Operator::ADD;

    return t;
}

Tensor matmul(const Tensor& t1, const Tensor& t2) {
    if (t1.node->cols != t2.node->rows) throw std::invalid_argument("matmul: Attempted matrix multiplication with incompatible matrices");

    Tensor out(t1.node->rows, t2.node->cols);

    for (std::size_t row=0; row<t1.node->rows; row++) {
        for (std::size_t k=0; k<t1.node->cols; k++) {
            const double scale = t1.data_at(row, k);
            for (std::size_t col = 0; col < t2.node->cols; col++) {
                out.data_at(row, col) +=  scale * t2.data_at(k, col);
            }
        }
    }

    out.node->inputs.push_back(t1.node);
    out.node->inputs.push_back(t2.node);
    out.node->op = Operator::MATMUL;

    return out;
}

// CHANGED from tensor.cpp: two small helpers for the MATMUL case below.
// Keeping 8 running sums instead of 1 lets the compiler add several numbers at once.
double dot(const double* a, const double* b, std::size_t n) {
    double sums[8] = {};
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        for (std::size_t lane=0; lane<8; lane++) sums[lane] += a[i+lane]*b[i+lane];
    }
    double total = 0.0;
    for (; i<n; i++) total += a[i]*b[i];
    for (const double sum : sums) total += sum;
    return total;
}

void add_scaled(double* out, const double* in, double factor, std::size_t n) {
    for (std::size_t i=0; i<n; i++) out[i] += factor*in[i];
}

void backward_step(const TensorNode& node) {
    switch (node.op) {
        case Operator::ADD: {
            const std::shared_ptr<TensorNode>& t1 = node.inputs[0];
            const std::shared_ptr<TensorNode>& t2 = node.inputs[1];
            for (std::size_t i=0; i<node.grads.size(); i++) {
                t1->grads[i] += node.grads[i];
                t2->grads[i] += node.grads[i];
            }
            break;
        }
        case Operator::MATMUL: {
            const std::shared_ptr<TensorNode>& t1 = node.inputs[0];
            const std::shared_ptr<TensorNode>& t2 = node.inputs[1];

            // CHANGED from tensor.cpp: same sums, split in two so the compiler can use vector instructions.
            const std::size_t cols = t2->cols;
            for (std::size_t row=0; row<t1->rows; row++) {
                const double* out_grad = &node.grads[row*cols];
                for (std::size_t k=0; k<t1->cols; k++) {
                    t1->grads[(row*t1->cols)+k] += dot(&t2->data[k*cols], out_grad, cols);
                    add_scaled(&t2->grads[k*cols], out_grad, t1->data[(row*t1->cols)+k], cols);
                }
            }

            break;
        }
        case Operator::CROSS_ENTROPY: {
            TensorNode& scores = *node.inputs[0];

            for (std::size_t row = 0; row < scores.rows; row++) {
                for (std::size_t col = 0; col < scores.cols; col++) {
                    const double said = node.probs[row * scores.cols + col];
                    const double wanted = (col==node.targets[row]) ? 1 : 0;

                    scores.grad_at(row, col) += ((said-wanted)/scores.rows)*node.grads[0];
                }
            }
            break;
        }
        case Operator::EMBEDDING: {
            TensorNode& table = *node.inputs[0];

            for (std::size_t row=0; row<node.ids.size(); row++) {
                for (std::size_t col=0; col<table.cols; col++) {
                    table.grad_at(node.ids[row], col) += node.grad_at(row, col);
                }
            }

            break;
        }
        case Operator::RELU: {
            TensorNode& input = *node.inputs[0];

            for (std::size_t row=0; row<node.rows; row++) {
                for (std::size_t col=0; col<node.cols; col++) {
                    if (input.data_at(row, col)>0) {
                        input.grad_at(row, col) += node.grad_at(row, col);
                    }
                }
            }

            break;
        }
        case Operator::LAYER_NORM: {
            TensorNode& input = *node.inputs[0];

            for (std::size_t row=0; row<node.rows; row++) {
                double average_grad = 0;
                double average_product = 0;

               for (std::size_t col=0; col<node.cols; col++) {
                    average_grad += node.grad_at(row, col);
                    average_product += node.grad_at(row, col)*node.data_at(row, col);
                }
                average_grad /= node.cols;
                average_product /= node.cols;

                for (std::size_t col=0; col<node.cols; col++) {
                    const double direct = node.grad_at(row, col);
                    const double through_spread = node.data_at(row, col)*average_product;
                    input.grad_at(row, col) += (direct-average_grad-through_spread)/node.spreads[row];
                }
            }
        break;
        }
        case Operator::TRANSPOSE: {
            TensorNode& input = *node.inputs[0];

            for (std::size_t row=0; row<node.rows; row++) {
                for (std::size_t col=0; col<node.cols; col++) {
                    input.grad_at(col, row) += node.grad_at(row, col);
                }
            }

            break;
        }
        case Operator::SCALE: {
            TensorNode& input = *node.inputs[0];

            for (std::size_t row=0; row<node.rows; row++) {
                for (std::size_t col=0; col<node.cols; col++) {
                    input.grad_at(row, col) += (node.grad_at(row, col)*node.factor);
                }
            }

            break;
        }
        case Operator::CAUSAL_MASK: {
            TensorNode& input = *node.inputs[0];

            for (std::size_t row=0; row<node.rows; row++) {
                for (std::size_t col=0; col<row+1; col++) {
                    input.grad_at(row, col) += node.grad_at(row, col);
                }
            }

            break;
        }
        case Operator::SOFTMAX: {
            TensorNode& input = *node.inputs[0];

            for (std::size_t row = 0; row < node.rows; row++) {
                double row_average = 0.0;
                for (std::size_t col = 0; col < node.cols; col++) {
                    row_average += (node.data_at(row, col)*node.grad_at(row, col));
                }

                for (std::size_t col = 0; col < node.cols; col++) {
                    const double share = node.data_at(row, col);
                    input.grad_at(row, col) += (share*(node.grad_at(row, col)-row_average));
                }
            }

            break;
        }
        case Operator::NONE:
            break;
    }
}


void make_node_list(TensorNode *node, std::vector<TensorNode*> &order, std::unordered_set<TensorNode*> &visited) {
    if (visited.find(node) != visited.end()) {
        return;
    }

    visited.insert(node);

    for (const auto& n : node->inputs) {
        make_node_list(n.get(), order, visited);
    }

    order.push_back(node);
}

void backward(const Tensor& output) {
    if (output.node->cols!=1 || output.node->rows!=1) throw std::invalid_argument("backward: Output tensor must be 1x1");

    output.node->grad_at(0, 0) = 1;

    std::vector<TensorNode*> nodes_vec;
    std::unordered_set<TensorNode*> visited_nodes;

    make_node_list(output.node.get(), nodes_vec, visited_nodes);
    int num_nodes = nodes_vec.size();

    for (int i=(num_nodes-1); i>=0; i--) {
        backward_step(*(nodes_vec[i]));
    }
}

double max_grad_error(Tensor& param, const std::function<double()>& loss) {
    const double h = 1e-5;
    double worst = 0.0;

    for (std::size_t i = 0; i < param.node->data.size(); i++) {
        const double original = param.node->data[i];

        param.node->data[i] = original + h;
        const double loss_up = loss();

        param.node->data[i] = original - h;
        const double loss_down = loss();

        param.node->data[i] = original;

        const double measured = (loss_up - loss_down) / (2.0 * h);
        worst = std::max(worst, std::abs(measured - param.node->grads[i]));
    }

    return worst;
}

Tensor softmax(const Tensor& scores) {
    Tensor probs(scores.node->rows, scores.node->cols);

    for (std::size_t row=0; row<scores.node->rows; row++) {
        double total = 0;
        double row_max = scores.data_at(row, 0);

        for (std::size_t col=0; col<scores.node->cols; col++) {
            row_max = std::max(row_max, scores.data_at(row, col));
        }

        for (std::size_t col=0; col<scores.node->cols; col++) {
            const double exp_score = std::exp(scores.data_at(row, col)-row_max);
            probs.data_at(row, col) = exp_score;
            total += exp_score;
        }

        for (std::size_t col=0; col<scores.node->cols; col++) {
            probs.data_at(row, col) /= total;
        }
    }

    probs.node->op = Operator::SOFTMAX;
    probs.node->inputs = {scores.node};

    return probs;
}

Tensor cross_entropy(const Tensor& scores, const std::vector<std::size_t>& targets) {
    if (targets.size() != scores.node->rows) throw std::invalid_argument("cross_entropy: target size does not match num rows in scores");

    Tensor probs = softmax(scores);

    double sum_ln = 0;
    for (std::size_t row=0; row<scores.node->rows; row++) {
        if (targets[row] >= scores.node->cols) throw std::invalid_argument("cross_entropy: bad targets key given.");
        sum_ln += -std::log(probs.data_at(row, targets[row]));
    }

    Tensor T(1, 1);
    T.node->data = {sum_ln/targets.size()};
    T.node->op = Operator::CROSS_ENTROPY;
    T.node->inputs = {scores.node};
    T.node->probs = probs.node->data;
    T.node->targets = targets;
    return T;
}

std::string make_vocab(const std::string& text) {
    std::set<char> individual_letters(text.begin(), text.end());
    return std::string(individual_letters.begin(), individual_letters.end());
}

std::vector<std::size_t> encode(const std::string& text, const std::string& vocab) {
    std::vector<std::size_t> ids;
    ids.reserve(text.size());
    for (char c : text) {
        const std::size_t idx = vocab.find(c);
        if (idx==std::string::npos) throw std::invalid_argument(std::string("encode: not in vocab: ") + c);
        ids.push_back(idx);
    }
    return ids;
}

Tensor one_hot(const std::vector<std::size_t>& ids, const std::size_t size_vocab) {
    Tensor input(ids.size(), size_vocab);

    for (std::size_t row=0; row<ids.size(); row++) {
        if (ids[row]>=size_vocab) throw std::invalid_argument("one_hot: id not registered in vocab.");
        input.data_at(row, ids[row]) = 1;
    }
    return input;
}

std::string to_lowercase(std::string text) {
    for (char& c : text) {
        c = std::tolower(static_cast<unsigned char>(c));
    }
    return text;
}

std::size_t sample(const Tensor& probs, std::mt19937& rng) {
    if (probs.node->rows != 1) throw std::invalid_argument("sample: probability tensor must be of a single row.");

    std::discrete_distribution<std::size_t> dice(probs.node->data.begin(), probs.node->data.end());

    return dice(rng);
}

Tensor embedding(const Tensor& table, const std::vector<std::size_t>& ids) {
    Tensor t(ids.size(), table.node->cols);

    for (std::size_t row=0; row<ids.size(); row++) {
        if (ids[row] >= table.node->rows) throw std::invalid_argument("embeddings: embeddings table rows must match character id.");
        for (std::size_t col=0; col<table.node->cols; col++) {
            t.data_at(row, col) = table.data_at(ids[row], col);
        }
    }
    t.node->op = Operator::EMBEDDING;
    t.node->inputs = {table.node};
    t.node->ids = ids;

    return t;
}

Tensor relu(const Tensor& x) {
    Tensor t(x.node->rows, x.node->cols);

    for (std::size_t row=0; row<x.node->rows; row++) {
        for (std::size_t col=0; col<x.node->cols; col++) {
            const double x_data = x.data_at(row, col);
            t.data_at(row, col) = (x_data>0) ? x_data : 0.0;
        }
    }

    t.node->op = Operator::RELU;
    t.node->inputs = {x.node};

    return t;
}

Tensor layer_norm (const Tensor& x) {
    std::size_t x_cols = x.node->cols;
    Tensor t(x.node->rows, x_cols);

    for (std::size_t row=0; row<x.node->rows; row++) {
        double average = 0;

        for (std::size_t col=0; col<x_cols; col++) {
            average += x.data_at(row, col);
        }

        average /= x_cols;
        double variance = 0;

        for (std::size_t col=0; col<x_cols; col++) {
            double val = x.data_at(row, col)-average;
            variance += (val*val);
        }

        variance /= x_cols;
        double spread = std::sqrt(variance + 1e-5);
        t.node->spreads.push_back(spread);

        for (std::size_t col=0; col<x_cols; col++) {
            t.data_at(row, col) = (x.data_at(row, col)-average)/spread;
        }
    }

    t.node->op = Operator::LAYER_NORM;
    t.node->inputs = {x.node};

    return t;
}

Tensor transpose(const Tensor& x) {
    Tensor t(x.node->cols, x.node->rows);

    for (std::size_t row=0; row<x.node->rows; row++) {
        for (std::size_t col=0; col<x.node->cols; col++) {
            t.data_at(col, row) = x.data_at(row, col);
        }
    }

    t.node->op = Operator::TRANSPOSE;
    t.node->inputs = {x.node};

    return t;
}

Tensor scale(const Tensor& x, double factor) {
    Tensor t(x.node->rows, x.node->cols);

    for (std::size_t row=0; row<x.node->rows; row++) {
        for (std::size_t col=0; col<x.node->cols; col++) {
            t.data_at(row, col) = (x.data_at(row, col)*factor);
        }
    }

    t.node->op = Operator::SCALE;
    t.node->inputs = {x.node};
    t.node->factor = factor;

    return t;
}

Tensor causal_mask(const Tensor& scores) {
    if (scores.node->rows != scores.node->cols) throw std::invalid_argument("causal_mask: matrix must be square for attention.");

    double len = scores.node->rows;
    Tensor t(len, len);
    t.node->data = scores.node->data;

    for (std::size_t row=0; row<len; row++) {
        for (std::size_t col=row+1; col<len; col++) {
            t.data_at(row, col) = NEGATIVE_INF;
        }
    }

    t.node->op = Operator::CAUSAL_MASK;
    t.node->inputs = {scores.node};

    return t;
}

Tensor attention(const Tensor& x, const Tensor& Wk, const Tensor& Wq, const Tensor& Wv) {
    Tensor keys = matmul(x, Wk);
    Tensor queries = matmul(x, Wq);
    Tensor values = matmul(x, Wv);
    const double factor = 1.0/std::sqrt(keys.node->cols);

    keys = transpose(keys);
    Tensor scores = matmul(queries, keys);
    scores = scale(scores, factor);
    scores = causal_mask(scores);
    scores = softmax(scores);

    scores = matmul(scores, values);

    return scores;
}

Tensor mlp(const Tensor& x, const Tensor& W1, const Tensor& W2) {
    const Tensor t = matmul(x, W1);
    const Tensor hidden = relu(t);
    Tensor result = matmul(hidden, W2);

    return result;
}

Tensor embed(const Tensor& letters, const Tensor& positions, const std::vector<std::size_t>& ids) {
    std::vector<std::size_t> pos(ids.size());
    std::iota(pos.begin(), pos.end(), 0);
    const Tensor e_letters = embedding(letters, ids);
    const Tensor e_positions = embedding(positions, pos);

    return  e_letters+e_positions;
}
