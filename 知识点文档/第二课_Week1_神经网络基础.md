# 第二课 Week 1：神经网络基础

## 目录
1. [神经网络直觉](#1-神经网络直觉)
2. [神经元模型](#2-神经元模型)
3. [神经网络结构](#3-神经网络结构)
4. [TensorFlow实现](#4-tensorflow实现)
5. [前向传播](#5-前向传播)

---

## 1. 神经网络直觉

### 知识点：为什么需要神经网络

**是什么？**
神经网络是一种模拟人脑神经元连接方式的机器学习模型。

**为什么？**
- 线性模型和逻辑回归能力有限
- 很多复杂问题需要非线性模型
- 神经网络可以学习非常复杂的模式

**追问**：为什么神经网络能学习复杂模式？
- 多层结构：每层学习不同层次的特征
- 非线性激活：引入非线性变换
- 大量参数：有足够的表达能力

### 神经网络类比

| 人脑 | 神经网络 |
|-----|---------|
| 神经元 | 节点/单元 |
| 突触连接 | 权重 |
| 神经信号 | 数值传递 |
| 学习过程 | 参数更新 |

**编程思维类比**：
```
神经网络就像一个复杂的函数组合：
输入 → [函数1] → [函数2] → [函数3] → 输出

每个"函数"就是一个神经元，做的事情是：
output = activation(weight * input + bias)
```

---

## 2. 神经元模型

### 知识点：单个神经元

**是什么？**
神经元是神经网络的基本计算单元，接收输入，产生输出。

**为什么？**
- 神经元是网络的"积木"
- 理解单个神经元是理解网络的基础

**追问**：神经元和逻辑回归有什么关系？
- 单个神经元本质上就是逻辑回归
- 输入 → 线性组合 → 激活函数 → 输出
- 神经网络就是多个逻辑回归的组合

### 神经元数学模型

$$a = \sigma(\vec{w} \cdot \vec{x} + b) = \sigma(w_1x_1 + w_2x_2 + ... + w_nx_n + b)$$

**符号定义**：
- $\vec{x}$：输入向量
- $\vec{w}$：权重向量
- $b$：偏置
- $\sigma$：激活函数（如Sigmoid）
- $a$：神经元的输出（激活值）

### 神经元的工作流程

```
输入层          神经元           输出
  x1 ──┐
       ├──→ [w·x + b] ──→ [σ] ──→ a
  x2 ──┤
       │
  xn ──┘

步骤：
1. 加权求和：z = w·x + b
2. 激活函数：a = σ(z)
```

**编程实现**：
```python
import numpy as np

def neuron(x, w, b, activation='sigmoid'):
    """
    单个神经元的计算
    
    参数:
        x: 输入向量
        w: 权重向量
        b: 偏置
        activation: 激活函数类型
    
    返回:
        神经元的输出（激活值）
    """
    z = np.dot(w, x) + b  # 线性组合
    
    if activation == 'sigmoid':
        a = 1 / (1 + np.exp(-z))
    elif activation == 'relu':
        a = max(0, z)
    else:
        a = z  # 线性激活
    
    return a
```

---

## 3. 神经网络结构

### 知识点：神经网络层次

**是什么？**
神经网络由多个层组成，每层包含多个神经元。

**为什么？**
- 多层结构可以学习层次化特征
- 深层网络可以表示更复杂的函数
- 类似大脑的分层处理机制

**追问**：为什么叫"深度"学习？
- "深度"指的是网络的层数多
- 深层网络能学习更抽象的特征
- 深度学习 = 使用深层神经网络的学习方法

### 网络层次结构

```
输入层        隐藏层         输出层
  x1 ──────┬──→ a1 ──┬──→
           │         │
  x2 ──────┼──→ a2 ──┼──→ a_out → 预测
           │         │
  x3 ──────┴──→ a3 ──┴──→
```

**各层作用**：
| 层 | 作用 | 说明 |
|---|------|------|
| 输入层 | 接收原始数据 | 神经元数 = 特征数 |
| 隐藏层 | 提取特征 | 可以有多层 |
| 输出层 | 产生预测 | 神经元数 = 类别数或1 |

### 数学符号定义

| 符号 | 含义 |
|-----|------|
| $a^{[l]}$ | 第 $l$ 层的激活值 |
| $W^{[l]}$ | 第 $l$ 层的权重矩阵 |
| $b^{[l]}$ | 第 $l$ 层的偏置向量 |
| $g^{[l]}$ | 第 $l$ 层的激活函数 |
| $n^{[l]}$ | 第 $l$ 层的神经元数量 |

**注意区分**：
- 上标 $[l]$ 表示第 $l$ 层
- 上标 $(i)$ 表示第 $i$ 个样本

### 层的前向传播

对于第 $l$ 层：
$$z^{[l]} = W^{[l]} a^{[l-1]} + b^{[l]}$$
$$a^{[l]} = g^{[l]}(z^{[l]})$$

**矩阵维度**：
- $W^{[l]}$：$(n^{[l]}, n^{[l-1]})$
- $b^{[l]}$：$(n^{[l]}, 1)$
- $z^{[l]}, a^{[l]}$：$(n^{[l]}, 1)$

---

## 4. TensorFlow实现

### 知识点：深度学习框架

**是什么？**
TensorFlow是Google开发的深度学习框架，提供了构建和训练神经网络的高级API。

**为什么？**
- 手动实现神经网络很复杂
- TensorFlow提供了自动求导、GPU加速等功能
- 让开发者专注于模型设计

**追问**：为什么选择TensorFlow？
- 工业界广泛使用
- 文档完善，社区活跃
- 支持生产部署

### TensorFlow基础

```python
import tensorflow as tf
from tensorflow.keras import layers, models

# 创建一个简单的神经网络
model = models.Sequential([
    layers.Dense(3, activation='sigmoid', input_shape=(2,)),  # 隐藏层：3个神经元
    layers.Dense(1, activation='sigmoid')                      # 输出层：1个神经元
])

# 编译模型
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 训练模型
model.fit(X_train, y_train, epochs=100, batch_size=32)
```

### TensorFlow中的数据

```python
import numpy as np

# TensorFlow使用张量(Tensor)作为数据容器
x = tf.constant([[1, 2], [3, 4]], dtype=tf.float32)

# 常用操作
x_squared = tf.square(x)           # 平方
x_sum = tf.reduce_sum(x)           # 求和
x_mean = tf.reduce_mean(x)         # 平均值
x_reshape = tf.reshape(x, (4, 1))  # 改变形状
```

### 构建神经网络

**方法1：Sequential API**
```python
model = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(784,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(10, activation='softmax')
])
```

**方法2：Functional API**
```python
inputs = layers.Input(shape=(784,))
x = layers.Dense(64, activation='relu')(inputs)
x = layers.Dense(32, activation='relu')(x)
outputs = layers.Dense(10, activation='softmax')(x)
model = models.Model(inputs=inputs, outputs=outputs)
```

---

## 5. 前向传播

### 知识点：前向传播

**是什么？**
数据从输入层经过各层计算，最终到达输出层的过程。

**为什么？**
- 前向传播是预测的核心步骤
- 理解前向传播是理解神经网络的基础

**追问**：为什么叫"前向"？
- 数据从输入向输出方向流动
- 与"反向传播"对应（反向传播用于训练）

### 前向传播计算

**单样本前向传播**：
```python
def forward_propagation(x, parameters):
    """
    单样本前向传播
    
    参数:
        x: 输入向量 (n[0], 1)
        parameters: 包含所有权重和偏置的字典
    
    返回:
        输出层的激活值
    """
    W1, b1 = parameters['W1'], parameters['b1']
    W2, b2 = parameters['W2'], parameters['b2']
    
    # 第一层
    z1 = np.dot(W1, x) + b1
    a1 = sigmoid(z1)
    
    # 第二层（输出层）
    z2 = np.dot(W2, a1) + b2
    a2 = sigmoid(z2)
    
    return a2
```

**多样本向量化**：
```python
def forward_propagation_vectorized(X, parameters):
    """
    多样本前向传播（向量化）
    
    参数:
        X: 输入矩阵 (n[0], m)，m是样本数
        parameters: 包含所有权重和偏置的字典
    
    返回:
        输出层的激活值
    """
    W1, b1 = parameters['W1'], parameters['b1']
    W2, b2 = parameters['W2'], parameters['b2']
    
    # 第一层
    z1 = np.dot(W1, X) + b1  # (n[1], m)
    a1 = sigmoid(z1)
    
    # 第二层
    z2 = np.dot(W2, a1) + b2  # (n[2], m)
    a2 = sigmoid(z2)
    
    return a2
```

### 前向传播流程图

```
输入 X
  │
  ▼
┌─────────────────┐
│ 隐藏层 1        │
│ z1 = W1·X + b1  │
│ a1 = g1(z1)     │
└─────────────────┘
  │
  ▼
┌─────────────────┐
│ 隐藏层 2        │
│ z2 = W2·a1 + b2 │
│ a2 = g2(z2)     │
└─────────────────┘
  │
  ▼
┌─────────────────┐
│ 输出层          │
│ z_out = W_out·a2 + b_out │
│ a_out = g_out(z_out)     │
└─────────────────┘
  │
  ▼
输出（预测）
```

---

## 总结

### 本周核心概念

| 概念 | 定义 | 作用 |
|-----|------|------|
| 神经网络 | 模拟人脑的计算模型 | 学习复杂模式 |
| 神经元 | 网络的基本单元 | 执行计算 |
| 层 | 神经元的集合 | 提取特征 |
| 前向传播 | 数据从输入到输出的过程 | 进行预测 |
| TensorFlow | 深度学习框架 | 简化实现 |

### 神经网络 vs 传统机器学习

| 对比项 | 传统ML | 神经网络 |
|-------|-------|---------|
| 特征工程 | 需要手动设计 | 自动学习 |
| 数据需求 | 较少 | 较多 |
| 计算资源 | 较少 | 较多 |
| 可解释性 | 较强 | 较弱 |
| 复杂问题能力 | 有限 | 强大 |

### 下一步

Week 2 将学习：
- 神经网络训练
- 激活函数选择
- 多分类问题
- Softmax函数
