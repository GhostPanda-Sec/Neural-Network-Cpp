#include "neural_network.hpp"
#include <chrono>
#include <iostream>
#include <random>

using namespace neural_network;

void print_usage() {
    std::cout << "Usage: neural_network_demo [command]\n\n";
    std::cout << "Commands:\n";
    std::cout << "  xor        Solve XOR problem\n";
    std::cout << "  regression Linear regression demo\n";
    std::cout << "  classify   Classification demo\n";
    std::cout << "  mnist      MNIST-like digit classification\n";
    std::cout << "  help       Show this help message\n";
}

void demo_xor() {
    std::cout << "========================================\n";
    std::cout << "XOR Problem Demo\n";
    std::cout << "========================================\n\n";

    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 4, ActivationType::Sigmoid));
    config.layers.push_back(LayerConfig(4, 1, ActivationType::Sigmoid));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.1;
    config.batch_size = 4;
    config.epochs = 1000;

    NeuralNetwork<double> nn(config);

    Matrix<double> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    Matrix<double> y = {{0}, {1}, {1}, {0}};

    std::cout << "Training XOR classifier...\n";

    auto start = std::chrono::high_resolution_clock::now();
    auto fit_result = nn.fit(X, y);
    auto end = std::chrono::high_resolution_clock::now();

    if (!fit_result) {
        std::cerr << "Training failed: " << fit_result.error().message << "\n";
        return;
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "\nTraining completed in " << duration.count() << " ms\n\n";

    auto pred_result = nn.predict(X);
    if (!pred_result) {
        std::cerr << "Prediction failed\n";
        return;
    }

    const auto& predictions = pred_result.value();

    std::cout << "Results:\n";
    std::cout << "Input\t\tTarget\t\tPrediction\n";
    std::cout << "----------------------------------------\n";
    for (size_t i = 0; i < X.size(); ++i) {
        std::cout << "[" << X[i][0] << ", " << X[i][1] << "]\t\t"
                  << y[i][0] << "\t\t" << predictions[i][0] << "\n";
    }
}

void demo_regression() {
    std::cout << "========================================\n";
    std::cout << "Linear Regression Demo\n";
    std::cout << "========================================\n\n";

    NetworkConfig config;
    config.layers.push_back(LayerConfig(1, 16, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(16, 8, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(8, 1, ActivationType::Linear));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.01;
    config.batch_size = 16;
    config.epochs = 100;

    NeuralNetwork<double> nn(config);

    Matrix<double> X_train;
    Matrix<double> y_train;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    std::normal_distribution<double> noise(0.0, 0.5);

    for (int i = 0; i < 500; ++i) {
        double x = dist(rng);
        X_train.push_back({x});
        y_train.push_back({2.0 * x + 1.0 + noise(rng)});
    }

    std::cout << "Training regression model (y = 2x + 1 + noise)...\n";

    auto start = std::chrono::high_resolution_clock::now();
    auto fit_result = nn.fit(X_train, y_train);
    auto end = std::chrono::high_resolution_clock::now();

    if (!fit_result) {
        std::cerr << "Training failed\n";
        return;
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "\nTraining completed in " << duration.count() << " ms\n";

    auto eval_result = nn.evaluate(X_train, y_train);
    if (eval_result) {
        std::cout << "Final MSE: " << eval_result.value() << "\n\n";
    }

    Matrix<double> X_test = {{1.0}, {3.0}, {5.0}, {7.0}, {9.0}};
    auto pred_result = nn.predict(X_test);

    if (pred_result) {
        std::cout << "Test Predictions:\n";
        std::cout << "X\t\tPredicted\tExpected\n";
        std::cout << "----------------------------------------\n";
        for (size_t i = 0; i < X_test.size(); ++i) {
            double expected = 2.0 * X_test[i][0] + 1.0;
            std::cout << X_test[i][0] << "\t\t" << pred_result.value()[i][0]
                      << "\t\t" << expected << "\n";
        }
    }
}

void demo_classification() {
    std::cout << "========================================\n";
    std::cout << "Classification Demo\n";
    std::cout << "========================================\n\n";

    NetworkConfig config;
    config.layers.push_back(LayerConfig(2, 16, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(16, 8, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(8, 2, ActivationType::Softmax));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.01;
    config.batch_size = 16;
    config.epochs = 50;

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    for (int i = 0; i < 200; ++i) {
        double x1 = 0.0 + noise(rng);
        double x2 = 0.0 + noise(rng);
        X.push_back({x1, x2});
        y.push_back({1.0, 0.0});
    }

    for (int i = 0; i < 200; ++i) {
        double x1 = 3.0 + noise(rng);
        double x2 = 3.0 + noise(rng);
        X.push_back({x1, x2});
        y.push_back({0.0, 1.0});
    }

    std::cout << "Training binary classifier...\n";

    auto start = std::chrono::high_resolution_clock::now();
    auto fit_result = nn.fit(X, y);
    auto end = std::chrono::high_resolution_clock::now();

    if (!fit_result) {
        std::cerr << "Training failed\n";
        return;
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "\nTraining completed in " << duration.count() << " ms\n";

    auto acc_result = nn.accuracy(X, y);
    if (acc_result) {
        std::cout << "Training Accuracy: " << acc_result.value() * 100 << "%\n\n";
    }

    Matrix<double> X_test = {{0.0, 0.0}, {1.0, 1.0}, {3.0, 3.0}};
    auto pred_result = nn.predict(X_test);

    if (pred_result) {
        std::cout << "Test Predictions:\n";
        std::cout << "Input\t\t\tClass 0\t\tClass 1\n";
        std::cout << "----------------------------------------\n";
        for (size_t i = 0; i < X_test.size(); ++i) {
            std::cout << "[" << X_test[i][0] << ", " << X_test[i][1] << "]\t\t"
                      << pred_result.value()[i][0] << "\t\t"
                      << pred_result.value()[i][1] << "\n";
        }
    }
}

void demo_mnist_like() {
    std::cout << "========================================\n";
    std::cout << "MNIST-like Digit Classification Demo\n";
    std::cout << "========================================\n\n";

    NetworkConfig config;
    config.layers.push_back(LayerConfig(64, 128, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(128, 64, ActivationType::ReLU));
    config.layers.push_back(LayerConfig(64, 10, ActivationType::Softmax));
    config.loss_type = LossType::MSE;
    config.optimizer = OptimizerType::Adam;
    config.learning_rate = 0.001;
    config.batch_size = 32;
    config.epochs = 30;

    NeuralNetwork<double> nn(config);

    Matrix<double> X;
    Matrix<double> y;

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.1);

    for (int digit = 0; digit < 10; ++digit) {
        for (int sample = 0; sample < 50; ++sample) {
            Vector<double> features(64);
            for (size_t i = 0; i < 64; ++i) {
                features[i] = (i / 8 == digit % 8) ? 0.8 + noise(rng) : noise(rng);
            }
            X.push_back(features);

            Vector<double> label(10, 0.0);
            label[digit] = 1.0;
            y.push_back(label);
        }
    }

    std::cout << "Training digit classifier (8x8 patterns)...\n";

    auto start = std::chrono::high_resolution_clock::now();
    auto fit_result = nn.fit(X, y);
    auto end = std::chrono::high_resolution_clock::now();

    if (!fit_result) {
        std::cerr << "Training failed\n";
        return;
    }

    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "\nTraining completed in " << duration.count() << " ms\n";

    auto acc_result = nn.accuracy(X, y);
    if (acc_result) {
        std::cout << "Training Accuracy: " << acc_result.value() * 100 << "%\n\n";
    }

    std::cout << "Testing on sample digits...\n";
    for (int digit = 0; digit < 5; ++digit) {
        Vector<double> features(64);
        for (size_t i = 0; i < 64; ++i) {
            features[i] = (i / 8 == digit % 8) ? 0.8 : 0.0;
        }

        auto pred = nn.predict_single(features);
        auto max_it = std::ranges::max_element(pred);
        int predicted_digit = static_cast<int>(max_it - pred.begin());

        std::cout << "Digit " << digit << " -> Predicted: " << predicted_digit;
        if (predicted_digit == digit) {
            std::cout << " (Correct)";
        }
        std::cout << "\n";
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage();
        std::cout << "\nRunning default demo (XOR)...\n\n";
        demo_xor();
        return 0;
    }

    std::string command = argv[1];

    if (command == "xor") {
        demo_xor();
    } else if (command == "regression") {
        demo_regression();
    } else if (command == "classify") {
        demo_classification();
    } else if (command == "mnist") {
        demo_mnist_like();
    } else if (command == "help" || command == "--help" || command == "-h") {
        print_usage();
    } else {
        std::cerr << "Unknown command: " << command << "\n";
        print_usage();
        return 1;
    }

    return 0;
}
