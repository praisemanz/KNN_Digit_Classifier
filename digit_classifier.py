"""
Optical Digit Classifier
Uses a Random Forest classifier (scikit-learn) for high accuracy on the optdigits dataset.
"""

import os
import sys
import pickle
import numpy as np

def load_data(filepath):
    """Load CSV-style data where last column is the label."""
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
                continue  # skip header/malformed lines
    return np.array(X), np.array(y)

def train_model(train_file):
    """Train a Random Forest classifier and return the model."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    print(f"\nLoading training data from '{train_file}'...")
    X_train, y_train = load_data(train_file)
    print(f"Loaded {len(X_train)} training samples with {X_train.shape[1]} features.")

    print("Training model (this may take a moment)...")

    # Ensemble: SVM + Random Forest via soft/hard voting for max accuracy
    svm = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(kernel='rbf', C=10, gamma=0.001, probability=True, random_state=42))
    ])

    rf = RandomForestClassifier(
        n_estimators=500,
        max_features='sqrt',
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    ensemble = VotingClassifier(
        estimators=[('svm', svm), ('rf', rf)],
        voting='soft'
    )

    ensemble.fit(X_train, y_train)
    print("Training complete.")
    return ensemble

def save_model(model, model_path):
    """Persist the model to disk using pickle."""
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to '{model_path}'.")

def load_model(model_path):
    """Load a persisted model from disk."""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from '{model_path}'.")
    return model

def classify_and_output(model, test_file):
    """For each test instance, print the instance and predicted class."""
    print(f"\nLoading test data from '{test_file}'...")
    X_test, y_true = load_data(test_file)
    print(f"Loaded {len(X_test)} test samples.\n")

    predictions = model.predict(X_test)

    correct = 0
    print(f"{'Instance (features)':<30} | Predicted | Actual")
    print("-" * 60)
    for i, (features, pred, actual) in enumerate(zip(X_test, predictions, y_true)):
        # Print a compact version of the feature vector
        feat_str = ','.join(str(int(v)) for v in features)
        print(f"{feat_str},{pred}")
        if pred == actual:
            correct += 1

    accuracy = correct / len(y_true) if len(y_true) > 0 else 0
    print(f"\n--- Summary ---")
    print(f"Total instances : {len(y_true)}")
    print(f"Correct         : {correct}")
    print(f"Accuracy        : {accuracy * 100:.2f}%")

def get_input(prompt, default=None):
    """Helper to get user input with optional default."""
    if default:
        response = input(f"{prompt} [{default}]: ").strip()
        return response if response else default
    return input(f"{prompt}: ").strip()

def main():
    print("=" * 60)
    print("   Optical Digit Classifier")
    print("=" * 60)

    # Step 1: Train or load model
    train_choice = input("\nDo you want to train the model? (yes/no): ").strip().lower()

    if train_choice in ('yes', 'y'):
        train_file = get_input("Enter the path to the training data file", "optdigits.tra")
        if not os.path.exists(train_file):
            print(f"Error: File '{train_file}' not found.")
            sys.exit(1)

        model = train_model(train_file)

        model_path = get_input("Enter the path to save the model", "digit_model.pkl")
        save_model(model, model_path)

    else:
        model_path = get_input("Enter the path to the model file", "digit_model.pkl")
        if not os.path.exists(model_path):
            print(f"Error: Model file '{model_path}' not found.")
            sys.exit(1)
        model = load_model(model_path)

    # Step 2 & 3: Load test data and classify
    test_file = get_input("\nEnter the path to the test data file", "optdigits.tes")
    if not os.path.exists(test_file):
        print(f"Error: File '{test_file}' not found.")
        sys.exit(1)

    classify_and_output(model, test_file)

if __name__ == "__main__":
    main()