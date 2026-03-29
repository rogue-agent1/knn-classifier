#!/usr/bin/env python3
"""K-Nearest Neighbors classifier. Zero dependencies."""
import math
from collections import Counter

class KNN:
    def __init__(self, k=3):
        self.k = k; self.X = []; self.y = []

    def fit(self, X, y):
        self.X = X; self.y = y; return self

    def _distance(self, a, b):
        return math.sqrt(sum((ai-bi)**2 for ai, bi in zip(a, b)))

    def predict_one(self, x):
        dists = [(self._distance(x, xi), yi) for xi, yi in zip(self.X, self.y)]
        dists.sort(key=lambda d: d[0])
        neighbors = [d[1] for d in dists[:self.k]]
        return Counter(neighbors).most_common(1)[0][0]

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def score(self, X, y):
        preds = self.predict(X)
        return sum(1 for p, t in zip(preds, y) if p == t) / len(y)

if __name__ == "__main__":
    X = [[0,0],[1,1],[2,2],[10,10],[11,11],[12,12]]
    y = [0,0,0,1,1,1]
    knn = KNN(3).fit(X, y)
    print(f"Predict [5,5]: {knn.predict_one([5,5])}")
