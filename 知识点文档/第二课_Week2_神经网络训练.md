# 第二课 Week 2：神经网络训练

## 目录
1. [神经网络训练流程](#1-神经网络训练流程)
2. [激活函数](#2-激活函数)
3. [多分类与Softmax](#3-多分类与softmax)
4. [优化算法](#4-优化算法)

---

## 1. 神经网络训练流程

### 知识点：训练的三个步骤

**是什么？**
神经网络训练包括：前向传播、计算损失、反向传播更新参数。

**为什么？**
- 训练就是找到最优参数的过程
- 需要系统化的流程来保证收敛

**追问**：为什么需要反向传播？
- 参数太多，无法手动计算梯度
- 反向传播利用链式法则高效计算梯度
- 是训练神经网络的核心算法

### 训练流程图

```
┌─────────────────────────────────────────────┐
│                  训练循环                    │
│                                             │
│  1. 前向传播                                │
│     输入 → 隐藏层 → 输出 → 预测值           │
│              ↓                              │
│  2. 计算损失                                │
│     比较预测值和真实值                      │
│              ↓                              │
│  3. 反向传播                                │
│     计算梯度（每个参数对损失的影响）        │
│              ↓                              │
│  4. 更新参数                                │
│     参数 = 参数 - 学习率 × 梯度             │
│              ↓                              │
│     重复直到收敛                            │
└─────────────────────────────────────────────┘
```

### TensorFlow训练代码

```python
import tensorflow as tf

# 1. 定义模型
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 2. 编译模型（指定损失函数和优化器）
model.compile(
    optimizer='adam',           # 优化器
    loss='categorical_crossentropy',  # 损失函数
    metrics=['accuracy']        # 评估指标
)

# 3. 训练模型
history = model.fit(
    X_train, y_train,
    epochs=50,          # 训练轮数
    batch_size=32,      # 每批样本数
    validation_split=0.2  # 验证集比例
)
```

---

## 2. 激活函数

### 知识点：激活函数的作用

**是什么？**
激活函数给神经网络引入非线性。

**为什么？**
- 没有激活函数，多层网络等价于单层
- 非线性使网络能学习复杂模式
- 不同激活函数有不同的特性

**追问**：为什么没有激活函数就等价于单层？
- 线性变换的组合仍然是线性变换
- $W_2(W_1x + b_1) + b_2 = W_2W_1x + W_2b_1 + b_2$
- 相当于一个新的线性变换 $W'x + b'$

### 常用激活函数

#### 1. Sigmoid

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**特点**：
- 输出范围：(0, 1)
- 适合二分类输出层
- 缺点：梯度消失（两端梯度接近0）

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
```

#### 2. ReLU (Rectified Linear Unit)

$$ReLU(z) = max(0, z)$$

**特点**：
- 计算简单，速度快
- 缓解梯度消失问题
- 隐藏层最常用的激活函数

```python
def relu(z):
    return np.maximum(0, z)
```

#### 3. tanh (双曲正切)

$$tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$$

**特点**：
- 输出范围：(-1, 1)
- 输出以0为中心
- 适合隐藏层

```python
def tanh(z):
    return np.tanh(z)
```

#### 4. Linear (线性)

$$linear(z) = z$$

**特点**：
- 不做任何变换
- 适合回归问题的输出层

```python
def linear(z):
    return z
```

### 激活函数对比

| 激活函数 | 公式 | 输出范围 | 适用场景 |
|---------|------|---------|---------|
| Sigmoid | $\frac{1}{1+e^{-z}}$ | (0, 1) | 二分类输出层 |
| ReLU | $max(0, z)$ | [0, +∞) | 隐藏层（首选） |
| tanh | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | (-1, 1) | 隐藏层 |
| Linear | $z$ | (-∞, +∞) | 回归输出层 |

### 激活函数选择建议

```
隐藏层：
  - 首选：ReLU
  - 备选：tanh、Leaky ReLU

输出层：
  - 二分类：Sigmoid
  - 多分类：Softmax
  - 回归：Linear
```

---

## 3. 多分类与Softmax

### 知识点：多分类问题

**是什么？**
预测结果属于多个类别之一的问题。

**为什么？**
- 现实中很多问题有多个类别
- 如：图像识别（猫、狗、鸟、...）
- 需要专门的模型和损失函数

**追问**：为什么不能用多个二分类？
- 可以用"一对多"策略
- 但Softmax更直接、更高效
- 输出是概率分布，更合理

### Softmax函数

**定义**：
$$a_j = \frac{e^{z_j}}{\sum_{k=1}^{K} e^{z_k}}$$

**特点**：
- 输出是概率分布（所有类别概率和为1）
- 最大值被放大，最小值被抑制
- 适合多分类输出层

**示例**：
```python
def softmax(z):
    """
    Softmax函数
    
    参数:
        z: 输入向量 (K,)，K是类别数
    
    返回:
        概率分布向量，和为1
    """
    exp_z = np.exp(z - np.max(z))  # 减去最大值防止溢出
    return exp_z / np.sum(exp_z)

# 示例
z = np.array([2.0, 1.0, 0.1])
probs = softmax(z)
print(probs)  # [0.659, 0.242, 0.099]
```

### Softmax的数学推导

**为什么Softmax输出是概率？**

1. $e^{z_j} > 0$ 对所有 $j$ 成立
2. $\sum_{j=1}^{K} a_j = \sum_{j=1}^{K} \frac{e^{z_j}}{\sum_{k} e^{z_k}} = \frac{\sum_{j} e^{z_j}}{\sum_{k} e^{z_k}} = 1$

所以 $a_j$ 可以解释为"属于类别 $j$ 的概率"。

### 交叉熵损失（多分类）

$$L = -\sum_{j=1}^{K} y_j \log(a_j)$$

其中 $y_j$ 是one-hot编码的真实标签。

**示例**：
- 真实标签：类别2 → $y = [0, 1, 0]$
- 预测概率：$a = [0.1, 0.7, 0.2]$
- 损失：$L = -\log(0.7) \approx 0.357$

### TensorFlow实现多分类

```python
import tensorflow as tf

# 定义模型（多分类）
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(784,)),
    tf.keras.layers.Dense(10, activation='softmax')  # 10个类别
])

# 编译模型
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',  # 多分类交叉熵
    metrics=['accuracy']
)

# 如果标签是整数（不是one-hot），使用：
# loss='sparse_categorical_crossentropy'
```

---

## 4. 优化算法

### 知识点：优化算法的作用

**是什么？**
优化算法决定如何更新模型参数。

**为什么？**
- 不同的优化算法有不同的收敛特性
- 好的优化算法可以更快、更稳定地收敛

**追问**：为什么不用简单的梯度下降？
- 学习率难以选择
- 可能陷入局部最优或鞍点
- 不同参数可能需要不同的学习率

### 常用优化算法

#### 1. SGD (随机梯度下降)

$$\theta = \theta - \alpha \nabla J(\theta)$$

**特点**：
- 最基础的优化算法
- 简单但收敛慢
- 可能震荡

#### 2. Momentum

$$v = \beta v + (1-\beta)\nabla J(\theta)$$
$$\theta = \theta - \alpha v$$

**特点**：
- 加入动量，减少震荡
- 加速收敛
- $\beta$ 通常取0.9

#### 3. Adam (Adaptive Moment Estimation)

**特点**：
- 结合Momentum和RMSprop
- 自适应学习率
- 最常用的优化算法

```python
# TensorFlow中使用Adam
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
```

### 优化算法对比

| 算法 | 特点 | 适用场景 |
|-----|------|---------|
| SGD | 简单、基础 | 小数据集 |
| Momentum | 加速收敛 | 大多数场景 |
| Adam | 自适应学习率 | 首选算法 |

---

## 总结

### 本周核心概念

| 概念 | 定义 | 作用 |
|-----|------|------|
| 训练流程 | 前向→损失→反向→更新 | 系统化训练网络 |
| 激活函数 | 引入非线性 | 使网络能学习复杂模式 |
| Softmax | 多分类输出函数 | 输出概率分布 |
| 交叉熵 | 多分类损失函数 | 衡量预测误差 |
| Adam | 自适应优化算法 | 高效更新参数 |

### 激活函数选择指南

```
┌─────────────────────────────────────┐
│           激活函数选择              │
├─────────────────────────────────────┤
│ 隐藏层：                            │
│   首选 → ReLU                       │
│   备选 → tanh, Leaky ReLU           │
├─────────────────────────────────────┤
│ 输出层：                            │
│   二分类 → Sigmoid                  │
│   多分类 → Softmax                  │
│   回归   → Linear                   │
└─────────────────────────────────────┘
```

### 下一步

Week 3 将学习：
- 模型评估方法
- 偏差与方差
- 学习曲线
- 机器学习开发流程
