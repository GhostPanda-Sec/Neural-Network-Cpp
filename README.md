# Neural Network / 神经网络

[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 简介 / Introduction

这是一个纯C++23实现的多层前馈神经网络，支持反向传播训练和多种优化算法。实现包括完整的矩阵运算、激活函数、损失函数，不依赖任何第三方库。

This is a pure C++23 implementation of a multi-layer feedforward neural network with backpropagation training and multiple optimization algorithms. It includes complete matrix operations, activation functions, and loss functions without any third-party dependencies.

## 算法原理 / Algorithm Principles

### 前向传播 / Forward Propagation

对于每一层 $l$：

```
z[l] = W[l] · a[l-1] + b[l]
a[l] = activation(z[l])
```

### 反向传播 / Backpropagation

计算输出层误差：

```
δ[L] = ∇aC ⊙ σ'(z[L])
```

反向传播到隐藏层：

```
δ[l] = ((W[l+1])^T · δ[l+1]) ⊙ σ'(z[l])
```

权重和偏置梯度：

```
∂C/∂W[l] = δ[l] · (a[l-1])^T
∂C/∂b[l] = δ[l]
```

### Adam优化器 / Adam Optimizer

```
m_t = β₁·m_{t-1} + (1-β₁)·g_t
v_t = β₂·v_{t-1} + (1-β₂)·g_t²
m̂_t = m_t / (1-β₁^t)
v̂_t = v_t / (1-β₂^t)
θ_t = θ_{t-1} - α·m̂_t / (√v̂_t + ε)
```

## 特性 / Features

- **纯C++23实现**：使用`std::expected`进行错误处理
- **多种激活函数**：ReLU, Sigmoid, Tanh, Softmax, Linear
- **多种损失函数**：MSE, Binary Cross-Entropy
- **多种优化器**：SGD, Adam
- **L2正则化**：防止过拟合
- **批量训练**：支持小批量梯度下降

## 编译 / Compilation

```bash
# 编译主程序
 g++ -std=c++23 -Wall -Wextra -pedantic -O3 -o neural_network_demo main.cpp

# 编译测试
 g++ -std=c++23 -Wall -Wextra -pedantic -O3 -o test_neural_network test_neural_network.cpp

# Windows MSVC
cl /std:c++23 /W4 /O2 /EHsc main.cpp /Fe:neural_network_demo.exe
```

## 使用示例 / Usage Examples

### 基本用法 / Basic Usage

```cpp
#include "neural_network.hpp"
using namespace neural_network;

// 配置网络结构
NetworkConfig config;
config.layers.push_back(LayerConfig(2, 4, ActivationType::Sigmoid));
config.layers.push_back(LayerConfig(4, 1, ActivationType::Sigmoid));
config.loss_type = LossType::MSE;
config.optimizer = OptimizerType::Adam;
config.learning_rate = 0.1;
config.batch_size = 4;
config.epochs = 1000;

// 创建网络
NeuralNetwork<double> nn(config);

// 训练数据 (XOR问题)
Matrix<double> X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
Matrix<double> y = {{0}, {1}, {1}, {0}};

// 训练
auto result = nn.fit(X, y);

// 预测
auto predictions = nn.predict(X);
```

### 运行演示 / Run Demo

```bash
# XOR问题演示
./neural_network_demo xor

# 线性回归演示
./neural_network_demo regression

# 分类演示
./neural_network_demo classify

# MNIST-like数字分类
./neural_network_demo mnist
```

## API参考 / API Reference

### LayerConfig

| 参数 | 类型 | 描述 |
|------|------|------|
| input_size | size_t | 输入维度 |
| output_size | size_t | 输出维度 |
| activation | ActivationType | 激活函数类型 |

### NetworkConfig

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| loss_type | LossType | MSE | 损失函数类型 |
| optimizer | OptimizerType | SGD | 优化器类型 |
| learning_rate | double | 0.01 | 学习率 |
| batch_size | size_t | 32 | 批量大小 |
| epochs | size_t | 100 | 训练轮数 |
| l2_lambda | double | 0.0 | L2正则化系数 |

### ActivationType

- `ReLU`: Rectified Linear Unit
- `Sigmoid`: Sigmoid函数
- `Tanh`: 双曲正切函数
- `Softmax`: Softmax函数（用于多分类输出层）
- `Linear`: 线性激活

### NeuralNetwork

- `fit(X, y)`: 训练网络
- `predict(X)`: 批量预测
- `predict_single(x)`: 单样本预测
- `evaluate(X, y)`: 计算损失
- `accuracy(X, y)`: 计算分类准确率

## 测试 / Testing

```bash
./test_neural_network
```

包含12个单元测试，覆盖激活函数、损失函数、XOR问题、线性回归、分类、多层网络等场景。

## 实现细节 / Implementation Details

### 权重初始化 / Weight Initialization

使用He初始化（适用于ReLU）：

```cpp
W[i][j] = N(0, 1) * sqrt(2.0 / input_size)
```

### 数值稳定性 / Numerical Stability

- Softmax使用数值稳定的实现（减去最大值）
- 交叉熵损失使用epsilon裁剪防止log(0)

## 致谢 / Acknowledgments

- **反向传播算法**: Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533-536.
- **Adam优化器**: Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980*.

## 许可证 / License

MIT License - 详见 [LICENSE](LICENSE) 文件
