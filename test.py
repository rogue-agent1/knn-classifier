from knn_classifier import KNN
X = [[0,0],[1,0],[0,1],[10,10],[11,10],[10,11]]
y = ["A","A","A","B","B","B"]
knn = KNN(3).fit(X, y)
assert knn.predict_one([0.5, 0.5]) == "A"
assert knn.predict_one([10.5, 10.5]) == "B"
preds = knn.predict([[0,0],[10,10]])
assert preds == ["A", "B"]
assert knn.score(X, y) == 1.0
print("knn_classifier tests passed")
