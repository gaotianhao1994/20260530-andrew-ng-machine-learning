# 第一课 Week 2：多变量线性回归

## 目录
1. [多变量线性回归](#1-多变量线性回归)
2. [向量化](#2-向量化)
3. [特征缩放](#3-特征缩放)
4. [学习率选择](#4-学习率选择)
5. [特征工程与多项式回归](#5-特征工程与多项式回归)

---

## 1. 多变量线性回归

### 知识点：多特征问题

**是什么？**
用多个输入特征来预测输出的问题。

**为什么？**
- 现实问题通常有多个影响因素
- 例如：房价不仅取决于面积，还取决于房间数、楼层、位置等

**追问**：为什么不能只用一个特征？
- 单特征信息量有限
- 多特征能更准确地描述问题
- 但特征太多也可能带来问题（过拟合）

### 数学符号定义

| 符号 | 含义 | 例子 |
|-----|------|------|
| $n$ | 特征数量 | 4个特征（面积、房间数、楼层、房龄） |
| $x_j$ | 第j个特征 | $x_1$=面积, $x_2$=房间数 |
| $x_j^{(i)}$ | 第i个样本的第j个特征 | 第3套房子的面积 |
| $\vec{x}^{(i)}$ | 第i个样本的特征向量 | $[x_1^{(i)}, x_2^{(i)}, ..., x_n^{(i)}]$ |
| $\vec{w}$ | 权重向量 | $[w_1, w_2, ..., w_n]$ |
| $b$ | 偏置 | 基础价格 |

### 多变量线性回归模型

$$f_{\vec{w},b}(\vec{x}) = w_1x_1 + w_2x_2 + ... + w_nx_n + b$$

向量形式：
$$f_{\vec{w},b}(\vec{x}) = \vec{w} \cdot \vec{x} + b$$

**公式解读**：
- 每个特征 $x_j$ 有对应的权重 $w_j$
- 权重表示该特征对输出的影响程度
- $b$ 是基础值，与特征无关

**编程思维类比**：
```python
def predict_multiple(x_vector, w_vector, b):
    """
    多变量线性回归预测
    
    参数:
        x_vector: 特征向量 [x1, x2, ..., xn]
        w_vector: 权重向量 [w1, w2, ..., wn]
        b: 偏置
    
    返回:
        预测值
    """
    # 方法1：循环计算
    prediction = b
    for j in range(len(x_vector)):
        prediction += w_vector[j] * x_vector[j]
    
    return prediction
    
    # 方法2：向量点积（更高效）
    # return np.dot(w_vector, x_vector) + b
```

### 多变量代价函数

$$J(\vec{w},b) = \frac{1}{2m}\sum_{i=1}^{m}(f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)})^2$$

### 多变量梯度下降

$$w_j = w_j - \alpha \frac{\partial J}{\partial w_j}$$
$$b = b - \alpha \frac{\partial J}{\partial b}$$

其中：
$$\frac{\partial J}{\partial w_j} = \frac{1}{m}\sum_{i=1}^{m}(f_{\vec{w},b}(\vec{x}^{(i)}) - y^{(i)}) \cdot x_j^{(i)}$$

---

## 2. 向量化

### 知识点：向量化的意义

**是什么？**
用向量/矩阵运算代替循环，利用硬件加速提高计算效率。

**为什么？**
- Python循环很慢
- NumPy的向量运算使用C语言实现，速度快很多
- 代码更简洁、更易读

**追问**：为什么向量运算更快？
- CPU/GPU有专门的向量计算指令（SIMD）
- 一次计算多个数据，减少循环开销
- 内存访问更高效

### 向量化示例

**非向量化代码**：
```python
def predict_loop(x, w, b):
    """使用循环计算"""
    m = len(x)
    f = np.zeros(m)
    for i in range(m):
        f[i] = b
        for j in range(len(w)):
            f[i] += w[j] * x[i][j]
    return f
```

**向量化代码**：
```python
import numpy as np

def predict_vectorized(x, w, b):
    """使用向量运算计算"""
    return np.dot(x, w) + b
```

### 向量运算规则

| 运算 | 公式 | NumPy代码 |
|-----|------|----------|
| 点积 | $\vec{a} \cdot \vec{b} = \sum_j a_j b_j$ | `np.dot(a, b)` |
| 矩阵乘向量 | $A\vec{x}$ | `np.dot(A, x)` |
| 向量加标量 | $\vec{a} + b$ | `a + b` |
| 向量乘标量 | $\alpha \vec{a}$ | `alpha * a` |

### 矩阵乘法详解

**矩阵乘法规则**：
$$C = A \times B$$

其中 $C_{ij} = \sum_k A_{ik} B_{kj}$

**示例**：
$$\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \times \begin{bmatrix} 5 \\ 6 \end{bmatrix} = \begin{bmatrix} 1 \times 5 + 2 \times 6 \\ 3 \times 5 + 4 \times 6 \end{bmatrix} = \begin{bmatrix} 17 \\ 39 \end{bmatrix}$$

**编程实现**：
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5], [6]])
C = np.dot(A, B)  # 或 A @ B
# 结果: [[17], [39]]
```

---

## 3. 特征缩放

### 知识点：特征缩放的必要性

**是什么？**
将不同量级的特征缩放到相近的范围。

**为什么？**
- 不同特征的数值范围可能差异很大
- 例如：面积(50-200)，房间数(1-5)，房龄(0-50)
- 数值范围大的特征会主导梯度下降

**追问**：为什么数值范围大会影响梯度下降？
- 梯度与特征值成正比
- 特征值大 → 梯度大 → 参数更新幅度大
- 导致不同参数收敛速度不同，整体收敛变慢

### 特征缩放方法

#### 1. 最大最小归一化 (Min-Max Normalization)

$$x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

结果范围：[0, 1]

#### 2. 均值归一化 (Mean Normalization)

$$x_{scaled} = \frac{x - \mu}{x_{max} - x_{min}}$$

结果范围：约[-0.5, 0.5]

#### 3. Z-score标准化 (Standardization)

$$x_{scaled} = \frac{x - \mu}{\sigma}$$

结果范围：均值0，标准差1

**符号定义**：
- $\mu$（mu）：均值
- $\sigma$（sigma）：标准差

### 特征缩放示例

```python
import numpy as np

def feature_scaling(x):
    """
    Z-score标准化
    
    参数:
        x: 特征数组
    
    返回:
        缩放后的特征, 均值, 标准差
    """
    mu = np.mean(x)      # 均值
    sigma = np.std(x)    # 标准差
    x_scaled = (x - mu) / sigma
    return x_scaled, mu, sigma

# 示例
areas = np.array([50, 100, 150, 200])  # 面积
scaled, mu, sigma = feature_scaling(areas)
print(f"原始: {areas}")
print(f"均值: {mu}, 标准差: {sigma}")
print(f"缩放后: {scaled}")
```

### 缩放后的效果

**缩放前**：
```
代价函数等高线图呈现狭长的椭圆
梯度下降走"之"字形，收敛慢
```

**缩放后**：
```
代价函数等高线图接近圆形
梯度下降直奔最低点，收敛快
```

---

## 4. 学习率选择

### 知识点：学习率的影响

**是什么？**
学习率 $\alpha$ 控制每次参数更新的步长。

**为什么？**
- 学习率太小：收敛太慢
- 学习率太大：可能发散，无法收敛

**追问**：为什么学习率太大会发散？
- 步长太大，可能直接"跨过"最低点
- 甚至越走越远，代价越来越大

### 学习率选择策略

#### 方法1：绘制学习曲线

```python
def plot_learning_curve(cost_history):
    """绘制学习曲线"""
    import matplotlib.pyplot as plt
    plt.plot(cost_history)
    plt.xlabel('Iterations')
    plt.ylabel('Cost')
    plt.title('Learning Curve')
    plt.show()
```

**判断标准**：
- 曲线持续下降 → 学习率合适
- 曲线震荡或上升 → 学习率太大
- 曲线下降太慢 → 学习率太小

#### 方法2：尝试不同学习率

```python
learning_rates = [0.001, 0.01, 0.1, 1.0]

for alpha in learning_rates:
    w, b, cost_history = gradient_descent(x, y, w_init, b_init, alpha, iterations)
    plot_learning_curve(cost_history, label=f'α={alpha}')
```

### 学习率选择建议

| 现象 | 建议 |
|-----|------|
| 代价持续下降但很慢 | 增大学习率 |
| 代价震荡或上升 | 减小学习率 |
| 代价稳定下降 | 学习率合适 |

**常见学习率范围**：0.001 ~ 1.0

---

## 5. 特征工程与多项式回归

### 知识点：特征工程

**是什么？**
通过组合、变换原始特征，创建新特征。

**为什么？**
- 原始特征可能无法很好地描述问题
- 新特征可能更好地捕捉数据规律
- 例如：用面积²来预测房价（考虑面积增大的边际效应）

**追问**：如何知道需要什么新特征？
- 领域知识（专家经验）
- 数据可视化（观察数据分布）
- 尝试和实验

### 特征工程示例

**原始特征**：房子长 $x_1$，宽 $x_2$

**新特征**：面积 $x_3 = x_1 \times x_2$

```python
# 原始特征
x1 = np.array([10, 15, 20])  # 长
x2 = np.array([8, 10, 12])   # 宽

# 特征工程：创建面积特征
x3 = x1 * x2  # [80, 150, 240]

# 新的特征矩阵
X = np.column_stack([x1, x2, x3])
```

### 知识点：多项式回归

**是什么？**
使用特征的高次幂来拟合非线性关系。

**为什么？**
- 数据关系不一定是线性的
- 多项式可以拟合更复杂的曲线

**追问**：多项式回归还是线性回归吗？
- 对参数而言，仍然是线性的
- 只是对特征进行了非线性变换
- 所以仍可用线性回归的方法求解

### 多项式回归模型

$$f(x) = w_1x + w_2x^2 + w_3x^3 + b$$

**特征变换**：
- $x_1 = x$
- $x_2 = x^2$
- $x_3 = x^3$

然后使用多变量线性回归：
$$f(x) = w_1x_1 + w_2x_2 + w_3x_3 + b$$

### 多项式回归示例

```python
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# 原始数据
x = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)

# 创建多项式特征
poly = PolynomialFeatures(degree=3)
x_poly = poly.fit_transform(x)
# x_poly = [[1, 1, 1, 1], [1, 2, 4, 8], [1, 3, 9, 27], ...]
#           [常数项, x, x², x³]
```

### 多项式次数选择

| 次数 | 效果 |
|-----|------|
| 太低 | 欠拟合，无法捕捉数据规律 |
| 太高 | 过拟合，对噪声敏感 |
| 合适 | 既能拟合数据，又不过度 |

---

## 总结

### 本周核心概念

| 概念 | 定义 | 作用 |
|-----|------|------|
| 多变量回归 | 用多个特征预测 | 处理复杂问题 |
| 向量化 | 用矩阵运算代替循环 | 提高计算效率 |
| 特征缩放 | 统一特征范围 | 加速收敛 |
| 学习率 | 参数更新步长 | 控制收敛速度 |
| 特征工程 | 创建新特征 | 提高模型能力 |
| 多项式回归 | 使用特征高次幂 | 拟合非线性关系 |

### 实践建议

1. **数据预处理**：先进行特征缩放
2. **向量化**：使用NumPy提高效率
3. **学习率**：从小的值开始尝试
4. **特征工程**：结合领域知识创建特征
5. **模型选择**：根据数据特点选择线性或多项式模型

### 下一步

Week 3 将学习：
- 逻辑回归（分类问题）
- 决策边界
- 过拟合与正则化
