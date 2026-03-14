#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <expected>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace neural_network {

template<typename T>
concept Arithmetic = std::is_arithmetic_v<T>;

template<Arithmetic T>
using Matrix = std::vector<std::vector<T>>;

template<Arithmetic T>
using Vector = std::vector<T>;

enum class ErrorCode {
    Success,
    InvalidInput,
    DimensionMismatch,
    EmptyDataset,
    InvalidParameter,
    TrainingFailed,
    PredictionFailed,
    InvalidArchitecture
};

struct NeuralNetworkError {
    ErrorCode code;
    std::string message;

    NeuralNetworkError(ErrorCode c, std::string_view msg) : code(c), message(msg) {}
};

template<typename T>
using Result = std::expected<T, NeuralNetworkError>;

enum class ActivationType {
    ReLU,
    Sigmoid,
    Tanh,
    Softmax,
    Linear
};

enum class LossType {
    MSE,
    CrossEntropy,
    BinaryCrossEntropy
};

enum class OptimizerType {
    SGD,
    Adam,
    RMSprop
};

template<Arithmetic T = double>
class Activation {
public:
    static T apply(T x, ActivationType type) {
        switch (type) {
            case ActivationType::ReLU:
                return std::max(T{}, x);
            case ActivationType::Sigmoid:
                return static_cast<T>(1.0) / (static_cast<T>(1.0) + std::exp(-x));
            case ActivationType::Tanh:
                return std::tanh(x);
            case ActivationType::Linear:
                return x;
            default:
                return x;
        }
    }

    static T derivative(T x, ActivationType type) {
        switch (type) {
            case ActivationType::ReLU:
                return x > T{} ? static_cast<T>(1.0) : T{};
            case ActivationType::Sigmoid: {
                T s = apply(x, ActivationType::Sigmoid);
                return s * (static_cast<T>(1.0) - s);
            }
            case ActivationType::Tanh: {
                T t = std::tanh(x);
                return static_cast<T>(1.0) - t * t;
            }
            case ActivationType::Linear:
                return static_cast<T>(1.0);
            default:
                return static_cast<T>(1.0);
        }
    }

    static Vector<T> softmax(const Vector<T>& x) {
        T max_val = *std::ranges::max_element(x);
        Vector<T> exp_vals;
        exp_vals.reserve(x.size());
        T sum = T{};

        for (T val : x) {
            T exp_val = std::exp(val - max_val);
            exp_vals.push_back(exp_val);
            sum += exp_val;
        }

        for (T& val : exp_vals) {
            val /= sum;
        }

        return exp_vals;
    }
};

template<Arithmetic T = double>
class Loss {
public:
    static T compute(const Vector<T>& pred, const Vector<T>& target, LossType type) {
        switch (type) {
            case LossType::MSE: {
                T sum = T{};
                for (size_t i = 0; i < pred.size(); ++i) {
                    T diff = pred[i] - target[i];
                    sum += diff * diff;
                }
                return sum / static_cast<T>(pred.size());
            }
            case LossType::BinaryCrossEntropy: {
                T sum = T{};
                T epsilon = static_cast<T>(1e-7);
                for (size_t i = 0; i < pred.size(); ++i) {
                    T p = std::clamp(pred[i], epsilon, static_cast<T>(1.0) - epsilon);
                    sum -= target[i] * std::log(p) + (static_cast<T>(1.0) - target[i]) * std::log(static_cast<T>(1.0) - p);
                }
                return sum / static_cast<T>(pred.size());
            }
            default:
                return T{};
        }
    }

    static Vector<T> derivative(const Vector<T>& pred, const Vector<T>& target, LossType type) {
        Vector<T> grad;
        grad.reserve(pred.size());

        switch (type) {
            case LossType::MSE:
                for (size_t i = 0; i < pred.size(); ++i) {
                    grad.push_back(static_cast<T>(2.0) * (pred[i] - target[i]) / static_cast<T>(pred.size()));
                }
                break;
            case LossType::BinaryCrossEntropy: {
                T epsilon = static_cast<T>(1e-7);
                for (size_t i = 0; i < pred.size(); ++i) {
                    T p = std::clamp(pred[i], epsilon, static_cast<T>(1.0) - epsilon);
                    grad.push_back((p - target[i]) / (p * (static_cast<T>(1.0) - p)) / static_cast<T>(pred.size()));
                }
                break;
            }
            default:
                grad.assign(pred.size(), T{});
        }

        return grad;
    }
};

struct LayerConfig {
    size_t input_size;
    size_t output_size;
    ActivationType activation;

    LayerConfig(size_t in_size, size_t out_size, ActivationType act)
        : input_size(in_size), output_size(out_size), activation(act) {}
};

struct NetworkConfig {
    std::vector<LayerConfig> layers;
    LossType loss_type = LossType::MSE;
    OptimizerType optimizer = OptimizerType::SGD;
    double learning_rate = 0.01;
    size_t batch_size = 32;
    size_t epochs = 100;
    double l2_lambda = 0.0;

    [[nodiscard]] Result<bool> validate() const {
        if (layers.empty()) {
            return std::unexpected(NeuralNetworkError(ErrorCode::InvalidArchitecture,
                "Network must have at least one layer"));
        }
        if (learning_rate <= 0.0) {
            return std::unexpected(NeuralNetworkError(ErrorCode::InvalidParameter,
                "Learning rate must be positive"));
        }
        if (batch_size == 0) {
            return std::unexpected(NeuralNetworkError(ErrorCode::InvalidParameter,
                "Batch size must be positive"));
        }
        if (epochs == 0) {
            return std::unexpected(NeuralNetworkError(ErrorCode::InvalidParameter,
                "Epochs must be positive"));
        }

        for (size_t i = 1; i < layers.size(); ++i) {
            if (layers[i].input_size != layers[i-1].output_size) {
                return std::unexpected(NeuralNetworkError(ErrorCode::InvalidArchitecture,
                    "Layer dimensions do not match"));
            }
        }

        return true;
    }
};

template<Arithmetic T = double>
class NeuralNetwork {
private:
    NetworkConfig config_;
    std::vector<Matrix<T>> weights_;
    std::vector<Vector<T>> biases_;
    mutable std::mt19937 rng_{std::random_device{}()};

    T beta1_ = 0.9;
    T beta2_ = 0.999;
    T epsilon_ = static_cast<T>(1e-8);
    std::vector<Matrix<T>> m_weights_;
    std::vector<Matrix<T>> v_weights_;
    std::vector<Vector<T>> m_biases_;
    std::vector<Vector<T>> v_biases_;
    size_t t_ = 0;

    void initialize_weights() {
        weights_.clear();
        biases_.clear();

        std::normal_distribution<T> dist(0.0, 1.0);

        for (const auto& layer : config_.layers) {
            Matrix<T> w(layer.output_size, Vector<T>(layer.input_size));
            for (size_t i = 0; i < layer.output_size; ++i) {
                for (size_t j = 0; j < layer.input_size; ++j) {
                    w[i][j] = dist(rng_) * std::sqrt(static_cast<T>(2.0) / static_cast<T>(layer.input_size));
                }
            }
            weights_.push_back(std::move(w));

            Vector<T> b(layer.output_size);
            for (size_t i = 0; i < layer.output_size; ++i) {
                b[i] = T{};
            }
            biases_.push_back(std::move(b));
        }

        if (config_.optimizer == OptimizerType::Adam) {
            initialize_adam();
        }
    }

    void initialize_adam() {
        m_weights_.clear();
        v_weights_.clear();
        m_biases_.clear();
        v_biases_.clear();

        for (const auto& layer : config_.layers) {
            m_weights_.emplace_back(layer.output_size, Vector<T>(layer.input_size, T{}));
            v_weights_.emplace_back(layer.output_size, Vector<T>(layer.input_size, T{}));
            m_biases_.emplace_back(layer.output_size, T{});
            v_biases_.emplace_back(layer.output_size, T{});
        }
    }

    [[nodiscard]] Vector<T> forward_layer(const Vector<T>& input, const Matrix<T>& weights,
                                          const Vector<T>& biases, ActivationType activation) const {
        Vector<T> output(weights.size());

        for (size_t i = 0; i < weights.size(); ++i) {
            T sum = biases[i];
            for (size_t j = 0; j < input.size(); ++j) {
                sum += weights[i][j] * input[j];
            }
            output[i] = Activation<T>::apply(sum, activation);
        }

        return output;
    }

    struct ForwardResult {
        std::vector<Vector<T>> activations;
        std::vector<Vector<T>> z_values;
    };

    [[nodiscard]] ForwardResult forward_with_cache(const Vector<T>& input) const {
        ForwardResult result;
        result.activations.push_back(input);

        Vector<T> current = input;

        for (size_t i = 0; i < config_.layers.size(); ++i) {
            Vector<T> z(config_.layers[i].output_size);
            for (size_t j = 0; j < config_.layers[i].output_size; ++j) {
                z[j] = biases_[i][j];
                for (size_t k = 0; k < current.size(); ++k) {
                    z[j] += weights_[i][j][k] * current[k];
                }
            }
            result.z_values.push_back(z);

            if (config_.layers[i].activation == ActivationType::Softmax) {
                current = Activation<T>::softmax(z);
            } else {
                current.resize(z.size());
                for (size_t j = 0; j < z.size(); ++j) {
                    current[j] = Activation<T>::apply(z[j], config_.layers[i].activation);
                }
            }
            result.activations.push_back(current);
        }

        return result;
    }

    void backward(const Vector<T>& input, const Vector<T>& target,
                  std::vector<Matrix<T>>& weight_grads,
                  std::vector<Vector<T>>& bias_grads) {
        auto forward_result = forward_with_cache(input);
        const auto& activations = forward_result.activations;
        const auto& z_values = forward_result.z_values;

        weight_grads.resize(config_.layers.size());
        bias_grads.resize(config_.layers.size());

        for (size_t i = 0; i < config_.layers.size(); ++i) {
            weight_grads[i] = Matrix<T>(config_.layers[i].output_size,
                                        Vector<T>(config_.layers[i].input_size, T{}));
            bias_grads[i] = Vector<T>(config_.layers[i].output_size, T{});
        }

        Vector<T> delta = Loss<T>::derivative(activations.back(), target, config_.loss_type);

        for (size_t i = config_.layers.size(); i-- > 0;) {
            if (config_.layers[i].activation != ActivationType::Softmax) {
                for (size_t j = 0; j < delta.size(); ++j) {
                    delta[j] *= Activation<T>::derivative(z_values[i][j], config_.layers[i].activation);
                }
            }

            for (size_t j = 0; j < config_.layers[i].output_size; ++j) {
                bias_grads[i][j] = delta[j];
                for (size_t k = 0; k < config_.layers[i].input_size; ++k) {
                    weight_grads[i][j][k] = delta[j] * activations[i][k];
                }
            }

            if (i > 0) {
                Vector<T> new_delta(config_.layers[i].input_size, T{});
                for (size_t j = 0; j < config_.layers[i].input_size; ++j) {
                    for (size_t k = 0; k < config_.layers[i].output_size; ++k) {
                        new_delta[j] += weights_[i][k][j] * delta[k];
                    }
                }
                delta = std::move(new_delta);
            }
        }
    }

    void update_weights(const std::vector<Matrix<T>>& weight_grads,
                        const std::vector<Vector<T>>& bias_grads) {
        T lr = static_cast<T>(config_.learning_rate);

        if (config_.optimizer == OptimizerType::Adam) {
            t_++;
            for (size_t i = 0; i < config_.layers.size(); ++i) {
                for (size_t j = 0; j < config_.layers[i].output_size; ++j) {
                    for (size_t k = 0; k < config_.layers[i].input_size; ++k) {
                        T g = weight_grads[i][j][k];
                        m_weights_[i][j][k] = beta1_ * m_weights_[i][j][k] + (static_cast<T>(1.0) - beta1_) * g;
                        v_weights_[i][j][k] = beta2_ * v_weights_[i][j][k] + (static_cast<T>(1.0) - beta2_) * g * g;

                        T m_hat = m_weights_[i][j][k] / (static_cast<T>(1.0) - std::pow(beta1_, static_cast<T>(t_)));
                        T v_hat = v_weights_[i][j][k] / (static_cast<T>(1.0) - std::pow(beta2_, static_cast<T>(t_)));

                        weights_[i][j][k] -= lr * m_hat / (std::sqrt(v_hat) + epsilon_);
                    }

                    T g_b = bias_grads[i][j];
                    m_biases_[i][j] = beta1_ * m_biases_[i][j] + (static_cast<T>(1.0) - beta1_) * g_b;
                    v_biases_[i][j] = beta2_ * v_biases_[i][j] + (static_cast<T>(1.0) - beta2_) * g_b * g_b;

                    T m_hat_b = m_biases_[i][j] / (static_cast<T>(1.0) - std::pow(beta1_, static_cast<T>(t_)));
                    T v_hat_b = v_biases_[i][j] / (static_cast<T>(1.0) - std::pow(beta2_, static_cast<T>(t_)));

                    biases_[i][j] -= lr * m_hat_b / (std::sqrt(v_hat_b) + epsilon_);
                }
            }
        } else {
            for (size_t i = 0; i < config_.layers.size(); ++i) {
                for (size_t j = 0; j < config_.layers[i].output_size; ++j) {
                    for (size_t k = 0; k < config_.layers[i].input_size; ++k) {
                        T grad = weight_grads[i][j][k] + static_cast<T>(config_.l2_lambda) * weights_[i][j][k];
                        weights_[i][j][k] -= lr * grad;
                    }
                    biases_[i][j] -= lr * bias_grads[i][j];
                }
            }
        }
    }

public:
    explicit NeuralNetwork(const NetworkConfig& config) : config_(config) {}

    [[nodiscard]] Result<bool> fit(const Matrix<T>& X, const Matrix<T>& y) {
        if (auto valid = config_.validate(); !valid) {
            return std::unexpected(valid.error());
        }

        if (X.empty() || y.empty()) {
            return std::unexpected(NeuralNetworkError(ErrorCode::EmptyDataset,
                "Training data cannot be empty"));
        }

        if (X.size() != y.size()) {
            return std::unexpected(NeuralNetworkError(ErrorCode::DimensionMismatch,
                "X and y must have the same number of samples"));
        }

        if (X[0].size() != config_.layers[0].input_size) {
            return std::unexpected(NeuralNetworkError(ErrorCode::DimensionMismatch,
                "Input dimension does not match first layer"));
        }

        if (y[0].size() != config_.layers.back().output_size) {
            return std::unexpected(NeuralNetworkError(ErrorCode::DimensionMismatch,
                "Output dimension does not match last layer"));
        }

        initialize_weights();

        size_t n_samples = X.size();
        std::vector<size_t> indices(n_samples);
        std::iota(indices.begin(), indices.end(), 0);

        for (size_t epoch = 0; epoch < config_.epochs; ++epoch) {
            std::shuffle(indices.begin(), indices.end(), rng_);

            T epoch_loss = T{};
            size_t n_batches = 0;

            for (size_t i = 0; i < n_samples; i += config_.batch_size) {
                size_t end = std::min(i + config_.batch_size, n_samples);
                size_t batch_size = end - i;

                std::vector<Matrix<T>> batch_weight_grads(config_.layers.size());
                std::vector<Vector<T>> batch_bias_grads(config_.layers.size());

                for (size_t l = 0; l < config_.layers.size(); ++l) {
                    batch_weight_grads[l] = Matrix<T>(config_.layers[l].output_size,
                                                      Vector<T>(config_.layers[l].input_size, T{}));
                    batch_bias_grads[l] = Vector<T>(config_.layers[l].output_size, T{});
                }

                for (size_t j = i; j < end; ++j) {
                    size_t idx = indices[j];
                    std::vector<Matrix<T>> sample_grads;
                    std::vector<Vector<T>> sample_bias_grads;

                    backward(X[idx], y[idx], sample_grads, sample_bias_grads);

                    for (size_t l = 0; l < config_.layers.size(); ++l) {
                        for (size_t o = 0; o < config_.layers[l].output_size; ++o) {
                            batch_bias_grads[l][o] += sample_bias_grads[l][o] / static_cast<T>(batch_size);
                            for (size_t inp = 0; inp < config_.layers[l].input_size; ++inp) {
                                batch_weight_grads[l][o][inp] += sample_grads[l][o][inp] / static_cast<T>(batch_size);
                            }
                        }
                    }

                    auto pred = predict_single(X[idx]);
                    epoch_loss += Loss<T>::compute(pred, y[idx], config_.loss_type);
                }

                update_weights(batch_weight_grads, batch_bias_grads);
                n_batches++;
            }

            if (epoch % 10 == 0 || epoch == config_.epochs - 1) {
                std::cout << "Epoch " << epoch << "/" << config_.epochs
                          << " - Loss: " << epoch_loss / static_cast<T>(n_samples) << std::endl;
            }
        }

        return true;
    }

    [[nodiscard]] Vector<T> predict_single(const Vector<T>& input) const {
        Vector<T> current = input;

        for (size_t i = 0; i < config_.layers.size(); ++i) {
            current = forward_layer(current, weights_[i], biases_[i], config_.layers[i].activation);
        }

        return current;
    }

    [[nodiscard]] Result<Matrix<T>> predict(const Matrix<T>& X) const {
        if (weights_.empty()) {
            return std::unexpected(NeuralNetworkError(ErrorCode::PredictionFailed,
                "Model has not been trained yet"));
        }

        Matrix<T> predictions;
        predictions.reserve(X.size());

        for (const auto& x : X) {
            predictions.push_back(predict_single(x));
        }

        return predictions;
    }

    [[nodiscard]] Result<T> evaluate(const Matrix<T>& X, const Matrix<T>& y) const {
        auto pred_result = predict(X);
        if (!pred_result) {
            return std::unexpected(pred_result.error());
        }

        const auto& predictions = pred_result.value();
        T total_loss = T{};

        for (size_t i = 0; i < y.size(); ++i) {
            total_loss += Loss<T>::compute(predictions[i], y[i], config_.loss_type);
        }

        return total_loss / static_cast<T>(y.size());
    }

    [[nodiscard]] Result<T> accuracy(const Matrix<T>& X, const Matrix<T>& y) const {
        auto pred_result = predict(X);
        if (!pred_result) {
            return std::unexpected(pred_result.error());
        }

        const auto& predictions = pred_result.value();
        size_t correct = 0;

        for (size_t i = 0; i < y.size(); ++i) {
            size_t pred_class = std::ranges::max_element(predictions[i]) - predictions[i].begin();
            size_t true_class = std::ranges::max_element(y[i]) - y[i].begin();
            if (pred_class == true_class) {
                correct++;
            }
        }

        return static_cast<T>(correct) / static_cast<T>(y.size());
    }
};

}
