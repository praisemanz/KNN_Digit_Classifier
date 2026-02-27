import sys
import os
import pickle
import numpy as np
from collections import Counter

class CustomKNN:
    """
    Custom K-Nearest Neighbors Classifier.
    Implemented from scratch for 500 bonus points.
    """
    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        # Store the training data
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        if self.X_train is None or self.y_train is None:
            raise ValueError("Model has not been trained yet. Call fit() before predict().")
        X = np.array(X)
        predictions = []
        for x in X:
            # Compute Euclidean distance using vectorized numpy operations
            distances = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
            
            # Get indices of the 'k' smallest distances
            k_indices = np.argsort(distances)[:self.k]
            
            # Get the labels of those nearest neighbors
            k_nearest_labels = self.y_train[k_indices]
            
            # Take a majority vote to find the final prediction
            most_common = Counter(k_nearest_labels).most_common(1)
            predictions.append(most_common[0][0])
            
        return predictions

def main():
    print("--- OptDigits Classification Model ---")
    
    # 1. Ask the user if they want to train the model
    ans = input("Do you want to train the model? (y/n): ").strip().lower()

    if ans.startswith('y'):
        # 1a. i. Prompt for training data file
        train_file = input("Enter the training data file path (e.g., optdigits.tra): ").strip()
        if not os.path.exists(train_file):
            print(f"Error: Could not find {train_file}")
            sys.exit(1)

        print("Loading training data and building the model...")
        try:
            # Read comma-separated data. Last column is the label.
            data = np.loadtxt(train_file, delimiter=',')
            X_train = data[:, :-1]
            y_train = data[:, -1]

            # 1a. ii. Build the model
            model = CustomKNN(k=3)
            model.fit(X_train, y_train)

            # 1a. iii. Store the model for the next run
            model_file = input("Enter filename to save the model (e.g., model.pkl): ").strip()
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
            print(f"Model successfully saved to {model_file}\n")
        except Exception as e:
            print(f"Error during training: {e}")
            sys.exit(1)

    else:
        # 1b. i. Prompt for the location of the model file
        model_file = input("Enter the location of the model file (e.g., model.pkl): ").strip()
        if not os.path.exists(model_file):
            print(f"Error: Could not find {model_file}")
            sys.exit(1)

        print("Loading model from disk...")
        try:
            # 1b. ii. Load the stored model
            with open(model_file, 'rb') as f:
                model = pickle.load(f)
            print("Model successfully loaded.\n")
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)

    # 2. Prompt the user for the test data file
    test_file = input("Enter the test data file path (e.g., optdigits.tes): ").strip()
    if not os.path.exists(test_file):
        print(f"Error: Could not find {test_file}")
        sys.exit(1)

    print("Predicting test data...\n")
    try:
        # 3. Output each instance followed by its classification
        correct_predictions = 0
        total_predictions = 0
        
        with open(test_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split(',')
                # Extract features (everything except the last column)
                features = np.array([float(x) for x in parts[:-1]])
                # Extract the actual label (the last column)
                actual_label = float(parts[-1])

                # Get model prediction
                pred = model.predict([features])[0]

                # Check if the prediction is correct
                if int(pred) == int(actual_label):
                    correct_predictions += 1
                total_predictions += 1

                # Print exact instance text followed by the prediction
                print(f"{line} ---> Predicted Class: {int(pred)}")
        
        # Calculate and print the final accuracy
        if total_predictions > 0:
            accuracy = correct_predictions / total_predictions
            print("-" * 40)
            print(f"Total Instances Tested: {total_predictions}")
            print(f"Correct Predictions: {correct_predictions}")
            print(f"Overall Accuracy: {accuracy * 100:.2f}%")
            print("-" * 40)
                
    except Exception as e:
        print(f"Error during testing: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()