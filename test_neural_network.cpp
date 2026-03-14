#include "neural_network.hpp"
#include <cmath>
#include <iostream>

using namespace neural_network;

class TestRunner {
public:
    int total_tests = 0;
    int passed_tests = 0;
    int failed_tests = 0;

    void run_test(const std::string& test_name, std::function<bool()> test_func) {
        total_tests++;
        std::cout << "Running: " << test_name << " ... ";
        try {
            if (test_func()) {
                passed_tests++;
                std::cout << "PASSED" << std::endl;
            } else {
                failed_tests++;
                std::cout << "FAILED" << std::endl;
            }
        } catch (const std::exception& e) {
            failed_tests++;
            std::cout << "EXCEPTION: " << e.what() << std::endl;
        }
    }

    void print_summary() const {
        std::cout << "\n========================================" << std::endl;
        std::cout << "Test Summary:" << std::endl;
        std::cout << "  Total:  " << total_tests << std::endl;
        std::cout << "  Passed: " << passed_tests << std::endl;
        std::cout << "  Failed: " << failed_tests << std::endl;
        std::cout << "========================================" << std::endl;
    }

    [[nodiscard]] bool all_passed() const { return failed_tests == 0; }
};

bool test_activation_functions() {
    using T = double;

    T relu_pos = Activation<T>::apply(5.0, ActivationType::ReLU);
    T relu_neg = Activation<T>::apply(-3.0, ActivationType::ReLU);
    if (relu_pos != 5.0 || relu_neg != 0.0) return false;

    T sigmoid_zero = Activation<T>::apply(0.0, ActivationType::Sigmoid);
    if (std::abs(sigmoid_zero - 0.5) > 0.001) return false;

    T tanh_zero = Activation<T>::apply(0.0, ActivationType::Tanh);
    if (std::abs(tanh_zero) > 0.001) return false;

    T linear = Activation<T>::apply(3.0, ActivationType::Linear);
    if (linear != 3.0) return false;

    Vector<T> softmax_input = {1.0, 2.0, 3.0};
    Vector<T> softmax_output = Activation<T>::softmax(softmax_input);
    T sum = 0.0;
    for (T val : softmax_output) sum += val;
    if (std::abs(sum - 1.0) > 0.001) return false;

    return true;
}

bool test_loss_functions() {
    using T = double;

    Vector<T> pred1 = {0.5, 0.5};
    Vector<T> target1 = {1.0, 0.0};
    T mse = Loss<T>::compute(pred1, target1, LossType::MSE);
    if (std::abs(mse - 0.25) > 0.001) return false;

    Vector<T> pred2 = {0.9};
    Vector<T> target2 = {1.0};
    T bce = Loss<T>::compute(pred2, target2, LossType::BinaryCrossEntropy);
    if (bce < 0) return false;

    return true;
}

bool test_network_validation() {
    NetworkConfig config;
    auto result = config.validate();
    if (result) return false;

    config.layers.push_back(LayerConfig(2, 3, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(3, 1, ActivationType::Sigmoid));
    result = config.validate();
    if (!result) return false;

    config.learning_rate = -0.01;
    result = config.validate();
    if (result) return false;

    return true;
}

bool test_xor_problem() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 4, ActivationType::Sigmoid));
    config.layers.push_back(LayerConfig(4, 1, ActivationType::Sigmoid));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::SGD;
    config.learning_rate = 0.5;
    config.batch_size = 4;
    config.epochs = 2000;

    NeuralNetwork<double> nn(config);

    Matrix<double> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    Matrix<double> y = {{0}, {1}, {1}, {0}};

    auto fit_result = nn.fit(X, y);
    if (!fit_result) return false;

    auto pred_result = nn.predict(X);
    if (!pred_result) return false;

    const auto& predictions = pred_result.value();

    for (size_t i = 0; i < X.size(); ++i) {
        double expected = y[i][0];
        double pred = predictions[i][0];
        if (std::abs(pred - expected) > 0.3) return false;
    }

    return true;
}

bool test_linear_regression() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(1, 10, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(10, 1, ActivationType::Linear));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.01;
    config.batch_size = 16;
    config.epochs = 100;

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    std::normal_distribution<double> noise(0.0, 0.5);

    for (int i = 0; i < 200; ++i) {
        double x = dist(rng);
        X.push_back({x});
        y.push_back({2.0 * x + 1.0 + noise(rng)});
    }

    auto fit_result = nn.fit(X, y);
    if (!fit_result) return false;

    Matrix<double> X_test = {{1.0}, {5.0}, {9.0}};
    auto pred_result = nn.predict(X_test);
    if (!pred_result) return false;

    const auto& predictions = pred_result.value();

    for (size_t i = 0; i < X_test.size(); ++i) {
        double expected = 2.0 * X_test[i][0] + 1.0;
        if (std::abs(predictions[i][0] - expected) > 2.0) return false;
    }

    return true;
}

bool test_classification() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 8, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(8, 2, ActivationType::Softmax));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.01;
    config.batch_size = 16;
    config.epochs = 100;

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    for (int i = 0; i < 100; ++i) {
        double x1 = 0.0 + noise(rng);
        double x2 = 0.0 + noise(rng);
        X.push_back({x1, x2});
        y.push_back({1.0, 0.0});
    }

    for (int i = 0; i < 100; ++i) {
        double x1 = 2.0 + noise(rng);
        double x2 = 2.0 + noise(rng);
        X.push_back({x1, x2});
        y.push_back({0.0, 1.0});
    }

    auto fit_result = nn.fit(X, y);
    if (!fit_result) return false;

    Matrix<double> X_test = {{0.0, 0.0}, {2.0, 2.0}};
    auto pred_result = nn.predict(X_test);
    if (!pred_result) return false;

    const auto& predictions = pred_result.value();

    if (predictions[0][0] <= predictions[0][1]) return false;
    if (predictions[1][0] >= predictions[1][1]) return false;

    return true;
}

bool test_empty_dataset() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 3, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(3, 1, ActivationType::Sigmoid));

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    auto result = nn.fit(X, y);
    return !result;
}

bool test_dimension_mismatch() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 3, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(3, 1, ActivationType::Sigmoid));

    NeuralNetwork<double> nn(config);

    Matrix<double> X = {{1.0, 2.0, 3.0}};
    Matrix<double> y = {{1.0}};

    auto result = nn.fit(X, y);
    return !result;
}

bool test_prediction_without_training() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 3, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(3, 1, ActivationType::Sigmoid));

    NeuralNetwork<double> nn(config);

    Matrix<double> X = {{1.0, 2.0}};
    auto result = nn.predict(X);
    return !result;
}

bool test_multilayer_network() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(3, 10, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(10, 8, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(8, 5, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(5, 1, ActivationType::Linear));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.01;
    config.batch_size = 16;
    config.epochs = 50;

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < 100; ++i) {
        double x1 = dist(rng);
        double x2 = dist(rng);
        double x3 = dist(rng);
        X.push_back({x1, x2, x3});
        y.push_back({x1 + 2.0 * x2 - 0.5 * x3});
    }

    auto fit_result = nn.fit(X, y);
    if (!fit_result) return false;

    auto eval_result = nn.evaluate(X, y);
    if (!eval_result) return false;

    return eval_result.value() < 1.0;
}

bool test_l2_regularization() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 5, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(5, 1, ActivationType::Linear));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::SGD;
    config.learning_rate = 0.01;
    config.l2_lambda = 0.01;
    config.batch_size = 16;
    config.epochs = 50;

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < 100; ++i) {
        double x1 = dist(rng);
        double x2 = dist(rng);
        X.push_back({x1, x2});
        y.push_back({x1 + x2});
    }

    auto fit_result = nn.fit(X, y);
    return fit_result.has_value();
}

bool test_adam_optimizer() {
    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 4, ActivationType::Sigmoid));
    config.layers.push_back(LayerConfig(4, 1, ActivationType::Sigmoid));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.1;
    config.batch_size = 4;
    config.epochs = 500;

    NeuralNetwork<double> nn(config);

    Matrix<double> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    Matrix<double> y = {{0}, {1}, {1}, {0}};

    auto fit_result = nn.fit(X, y);
    if (!fit_result) return false;

    auto pred_result = nn.predict(X);
    if (!pred_result) return false;

    const auto& predictions = pred_result.value();

    for (size_t i = 0; i < X.size(); ++i) {
        double expected = y[i][0];
        double pred = predictions[i][0];
        if (std::abs(pred - expected) > 0.4) return false;
    }

    return true;
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "Neural Network Unit Tests" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    TestRunner runner;

    runner.run_test("Activation Functions", test_activation_functions);
    runner.run_test("Loss Functions", test_loss_functions);
    runner.run_test("Network Validation", test_network_validation);
    runner.run_test("XOR Problem", test_xor_problem);
    runner.run_test("Linear Regression", test_linear_regression);
    runner.run_test("Classification", test_classification);
    runner.run_test("Empty Dataset Handling", test_empty_dataset);
    runner.run_test("Dimension Mismatch Handling", test_dimension_mismatch);
    runner.run_test("Prediction Without Training", test_prediction_without_training);
    runner.run_test("Multilayer Network", test_multilayer_network);
    runner.run_test("L2 Regularization", test_l2_regularization);
    runner.run_test("Adam Optimizer", test_adam_optimizer);

    runner.print_summary();

    return runner.all_passed() ? 0 : 1;
}
