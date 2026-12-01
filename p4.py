import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/glass/glass.data'
columns = ['id', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'type']
df = pd.read_csv(url, names=columns)
df = df.drop('id', axis=1)
X = df.drop('type', axis=1)
y = df['type']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

k_values = range(1, 21)
accuracies = []
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    acc = accuracy_score(y_test, knn.predict(X_test))
    accuracies.append(acc)
    print(f"K={k:2d} Accuracy={acc:.4f}")

best_k = k_values[np.argmax(accuracies)]
print(f"\nBest K: {best_k} with accuracy {max(accuracies):.4f}")

final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train, y_train)
print(f"\nClassification Report:\n{classification_report(y_test, final_knn.predict(X_test))}")

plt.figure(figsize=(10, 6))
plt.plot(k_values, accuracies, 'bo-', linewidth=2, markersize=8)
plt.axvline(x=best_k, color='r', linestyle='--', alpha=0.5)
plt.xlabel('K Value'); plt.ylabel('Accuracy')
plt.title('Glass Classification: Accuracy vs K')
plt.grid(True); plt.show()
