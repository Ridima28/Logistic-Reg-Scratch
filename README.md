# Logistic Regression from Scratch

A NumPy implementation of **Logistic Regression** built completely from scratch. This project demonstrates three different implementations of gradient computation with increasing levels of vectorization:

1. **3-Loop Implementation** (Fully Naive)
2. **2-Loop Implementation** (Partially Vectorized)
3. **1-Loop Implementation** (Highly Vectorized)

The goal is to understand how vectorization improves both readability and computational efficiency.


## 📖 Overview

Logistic Regression is a supervised learning algorithm used for **binary classification**. Instead of predicting continuous values, it estimates the probability that an input belongs to a particular class.

The prediction is computed using the sigmoid function:

```math
\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}
```

where

\[z = XW + b\]


$$w = (X^T X)^{-1} X^T y$$


The model is trained by minimizing the Binary Cross-Entropy (Log Loss).

---

## 🚀 Implementations

### 1️⃣ Three-Loop Implementation

The most basic implementation.

### Loops

- Loop over epochs
- Loop over training samples
- Loop over features

### Characteristics

- Easy to understand
- Closely follows mathematical equations
- Slowest implementation
- Best for learning purposes

**Time Complexity**

```
O(E × N × D)
```

where

- E = Number of epochs
- N = Number of samples
- D = Number of features

---

### 2️⃣ Two-Loop Implementation

This version removes the feature loop using NumPy operations while still iterating through each sample.

### Loops

- Loop over epochs
- Loop over training samples

### Characteristics

- Faster than 3-loop
- Cleaner implementation
- Uses vectorized dot products

**Time Complexity**

```
O(E × N × D)
```

Although the asymptotic complexity remains the same, NumPy performs feature computations in optimized C code, making it significantly faster.

---

### 3️⃣ One-Loop Implementation

The fully vectorized implementation.

### Loops

- Loop over epochs only

All predictions, gradients, and parameter updates are computed simultaneously for the entire dataset.

### Characteristics

- Fastest implementation
- Most efficient
- Preferred in real-world machine learning libraries
- Matches implementations used in frameworks like Scikit-Learn and TensorFlow

---

## ⚙️ Gradient Descent

For every epoch:

1. Compute predictions
2. Compute loss
3. Compute gradients
4. Update weights
5. Repeat until convergence

---

## 📊 Comparison

| Method | Epoch Loop | Sample Loop | Feature Loop | Speed         | Learning Value |
|--------|------------|-------------|--------------|---------------|----------------|
| 3 Loop |     ✅     |     ✅     |     ✅       | ⭐           | ⭐⭐⭐⭐⭐   |
| 2 Loop |     ✅     |     ✅     |     ❌       | ⭐⭐⭐      | ⭐⭐⭐⭐     |
| 1 Loop |     ✅     |     ❌     |     ❌       | ⭐⭐⭐⭐⭐ | ⭐⭐⭐        |     

---

## 🧠 Advantages of Vectorization

- Faster execution
- Less code
- Better readability
- Optimized NumPy operations
- Reduced Python overhead

---

## 📈 Training Pipeline

```
Input Data
      │
      ▼
Initialize Weights
      │
      ▼
Forward Pass
      │
      ▼
Sigmoid Function
      │
      ▼
Compute Loss
      │
      ▼
Compute Gradients
      │
      ▼
Update Weights
      │
      ▼
Repeat for Epochs
      │
      ▼
Final Model
```

---

## 🛠 Requirements

Install the required packages:

```

numpy

```

---

## ▶️ Usage

Run any implementation independently:

```bash
python main.py
```

---

## 📚 Learning Objectives

This project helps understand:

- Logistic Regression from scratch
- Binary Cross-Entropy Loss
- Gradient Descent
- Sigmoid Function
- Vectorization with NumPy
- Performance optimization
- Efficient matrix operations

---

## 📌 Key Takeaways

- The **3-loop** version is ideal for understanding every mathematical step.
- The **2-loop** version introduces partial vectorization for better performance.
- The **1-loop** version demonstrates how modern machine learning libraries efficiently implement Logistic Regression using vectorized NumPy operations.

---

## ⭐ Future Improvements

- L2 Regularization
- Mini-batch Gradient Descent
- Stochastic Gradient Descent (SGD)
- Early Stopping
- Multiclass Logistic Regression (Softmax)
- Performance benchmarking
- GPU implementation

---

## 📄 License

This project is open-source and available under the **MIT License**.