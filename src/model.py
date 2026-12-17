"""Small MLP pixel classifier implemented from scratch in NumPy.

Manual forward/backward passes, Adam optimiser, He initialisation,
mini-batch training with class-weighted binary cross-entropy.  No
autograd framework is used anywhere.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class MLPClassifier:
    def __init__(self, n_features: int, hidden=(64, 32), seed: int = 0,
                 lr: float = 3e-3, weight_decay: float = 1e-4):
        rng = np.random.default_rng(seed)
        sizes = [n_features, *hidden, 1]
        self.weights, self.biases = [], []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.standard_normal((fan_in, fan_out)) * scale)
            self.biases.append(np.zeros(fan_out))
        self.lr = lr
        self.weight_decay = weight_decay
        self.mean = np.zeros(n_features)
        self.std = np.ones(n_features)
        self.history: list[dict] = []

    # ------------------------------------------------------------------ util
    def _forward(self, x):
        activations = [x]
        pre = []
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ w + b
            pre.append(z)
            h = np.maximum(z, 0.0)          # ReLU
            activations.append(h)
        logit = (h @ self.weights[-1] + self.biases[-1]).reshape(-1)
        return logit, activations, pre

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        logit, _, _ = self._forward(x)
        return sigmoid(logit)

    def predict_image(self, features: np.ndarray) -> np.ndarray:
        h, w, f = features.shape
        return self.predict_proba(features.reshape(-1, f)).reshape(h, w)

    # ----------------------------------------------------------------- train
    def fit(self, x: np.ndarray, y: np.ndarray, epochs: int = 60,
            batch_size: int = 512, pos_weight: float = 1.0, seed: int = 0):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + 1e-9
        xs = (x - self.mean) / self.std
        rng = np.random.default_rng(seed)
        n = len(xs)

        # Adam state
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        for epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb, yb = xs[idx], y[idx]
                logit, activations, pre = self._forward(xb)
                p = sigmoid(logit)
                w_sample = np.where(yb > 0.5, pos_weight, 1.0)
                loss = -np.sum(w_sample * (yb * np.log(p + 1e-12)
                                           + (1 - yb) * np.log(1 - p + 1e-12)))
                epoch_loss += float(loss)
                seen += len(idx)

                # d loss / d logit for weighted BCE
                dlogit = w_sample * (p - yb) / np.sum(w_sample)
                grads_w = [None] * len(self.weights)
                grads_b = [None] * len(self.biases)
                dh = dlogit.reshape(-1, 1)
                for layer in reversed(range(len(self.weights))):
                    grads_w[layer] = activations[layer].T @ dh \
                        + self.weight_decay * self.weights[layer]
                    grads_b[layer] = dh.sum(axis=0)
                    if layer > 0:
                        dh = (dh @ self.weights[layer].T) * (pre[layer - 1] > 0)

                step += 1
                for i in range(len(self.weights)):
                    m_w[i] = beta1 * m_w[i] + (1 - beta1) * grads_w[i]
                    v_w[i] = beta2 * v_w[i] + (1 - beta2) * grads_w[i] ** 2
                    m_b[i] = beta1 * m_b[i] + (1 - beta1) * grads_b[i]
                    v_b[i] = beta2 * v_b[i] + (1 - beta2) * grads_b[i] ** 2
                    bc1 = 1 - beta1 ** step
                    bc2 = 1 - beta2 ** step
                    self.weights[i] -= self.lr * (m_w[i] / bc1) / (np.sqrt(v_w[i] / bc2) + eps)
                    self.biases[i] -= self.lr * (m_b[i] / bc1) / (np.sqrt(v_b[i] / bc2) + eps)
            self.history.append({"epoch": epoch, "loss": epoch_loss / max(seen, 1)})
        return self
