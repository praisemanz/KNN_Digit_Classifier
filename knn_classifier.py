"""
Optical Digit Classifier — From-Scratch Implementation
Uses K-Nearest Neighbors (KNN) with no scikit-learn.
Only numpy is used for math efficiency.
"""

import os
import sys
import json
import numpy as np
from collections import Counter


# ─────────────────────────────────────────────
#  KNN Classifier (implemented from scratch)
# ─────────────────────────────────────────────

class KNNClassifier:
    """
    K-Nearest Neighbors classifier built from scratch.
    
    Algorithm:
      - Store all training samples and their labels.
      - To classify a new point, compute the Euclidean distance
        from that point to every training point.
      - Return the majority label among the K closest points.
    """

    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        """'Training' for KNN just stores the data."""
        self.X_train = np.array(X, dtype=float)
        self.y_train = np.array(y, dtype=int)
        print(f"KNN model fitted with {len(self.X_train)} samples (k={self.k}).")

    def _euclidean_distances(self, x):
        """Compute Euclidean distance from x to every training point (vectorized)."""
        # ||a - b||^2 = sum((a - b)^2)
        diffs = self.X_train - x          # shape: (n_train, n_features)
        sq_dists = np.sum(diffs ** 2, axis=1)
        return np.sqrt(sq_dists)

    def predict_one(self, x):
        """Predict the class of a single sample."""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model has not been fitted or loaded. Please train or load a model first.")
        distances = self._euclidean_distances(x)
        # Get indices of K smallest distances
        k_indices = np.argpartition(distances, self.k)[:self.k]
        k_labels = self.y_train[k_indices]
        # Majority vote
        vote = Counter(k_labels.tolist())
        return vote.most_common(1)[0][0]

    def predict(self, X):
        """Predict classes for an array of samples."""
        X = np.array(X, dtype=float)
        return np.array([self.predict_one(x) for x in X])

    def save(self, path):
        """Save model to a JSON file (human-readable, no pickle)."""
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model has not been fitted. Please train the model before saving.")
        model_data = {
            "k": self.k,
            "X_train": self.X_train.tolist(),
            "y_train": self.y_train.tolist()
        }
        with open(path, 'w') as f:
            json.dump(model_data, f)
        print(f"Model saved to '{path}'.")

    @classmethod
    def load(cls, path):
        """Load model from a JSON file."""
        with open(path, 'r') as f:
            model_data = json.load(f)
        model = cls(k=model_data["k"])
        model.X_train = np.array(model_data["X_train"], dtype=float)
        model.y_train = np.array(model_data["y_train"], dtype=int)
        print(f"Model loaded from '{path}' (k={model.k}, "
              f"{len(model.X_train)} training samples).")
        return model


# ─────────────────────────────────────────────
#  Data Loading
# ─────────────────────────────────────────────

def load_data(filepath):
    """
    Load comma-separated data file.
    Each row: feature1, feature2, ..., featureN, label
    Returns X (features) and y (labels) as numpy arrays.
    """
    X, y = [], []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) < 2:
                continue
            try:
                features = [float(v) for v in parts[:-1]]
                label = int(parts[-1])
                X.append(features)
                y.append(label)
            except ValueError:
                continue  # skip malformed or header lines
    return np.array(X, dtype=float), np.array(y, dtype=int)


# ─────────────────────────────────────────────
#  Main Program
# ─────────────────────────────────────────────

def get_input(prompt, default=None):
    if default:
        response = input(f"{prompt} [{default}]: ").strip()
        return response if response else default
    return input(f"{prompt}: ").strip()


def classify_and_output(model, test_file):
    print(f"\nLoading test data from '{test_file}'...")
    X_test, y_true = load_data(test_file)
    print(f"Loaded {len(X_test)} test samples.")
    print(f"\nClassifying... (this may take ~30 seconds for large test sets)\n")

    predictions = model.predict(X_test)

    correct = 0
    for features, pred, actual in zip(X_test, predictions, y_true):
        feat_str = ','.join(str(int(v)) for v in features)
        print(f"{feat_str},{pred}")
        if pred == actual:
            correct += 1

    accuracy = correct / len(y_true) if len(y_true) > 0 else 0
    print(f"\n--- Summary ---")
    print(f"Total instances : {len(y_true)}")
    print(f"Correct         : {correct}")
    print(f"Accuracy        : {accuracy * 100:.2f}%")


def main():
    print("=" * 60)
    print("   Optical Digit Classifier (From-Scratch KNN)")
    print("=" * 60)

    train_choice = input("\nDo you want to train the model? (yes/no): ").strip().lower()

    if train_choice in ('yes', 'y'):
        train_file = get_input("Enter the path to the training data file", "optdigits.tra")
        if not os.path.exists(train_file):
            print(f"Error: File '{train_file}' not found.")
            sys.exit(1)

        # Choose K — k=5 is a solid default for optdigits
        k_input = get_input("Enter K (number of neighbors)", "5")
        try:
            k = int(k_input)
        except ValueError:
            print("Invalid K, defaulting to 5.")
            k = 5

        print(f"\nLoading training data from '{train_file}'...")
        X_train, y_train = load_data(train_file)
        print(f"Loaded {len(X_train)} training samples with {X_train.shape[1]} features.")

        model = KNNClassifier(k=k)
        model.fit(X_train, y_train)

        model_path = get_input("Enter the path to save the model", "digit_model.json")
        model.save(model_path)

    else:
        model_path = get_input("Enter the path to the model file", "digit_model.json")
        if not os.path.exists(model_path):
            print(f"Error: Model file '{model_path}' not found.")
            sys.exit(1)
        model = KNNClassifier.load(model_path)

    test_file = get_input("\nEnter the path to the test data file", "optdigits.tes")
    if not os.path.exists(test_file):
        print(f"Error: File '{test_file}' not found.")
        sys.exit(1)

    classify_and_output(model, test_file)


if __name__ == "__main__":
    main()