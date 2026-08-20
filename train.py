import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import joblib

def main():
    print("=== Phishing URL Detection: Model Training ===")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, 'phishing_url_dataset.csv')
    if not os.path.exists(dataset_path):
        dataset_path = 'phishing_url_dataset.csv'
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file 'phishing_url_dataset.csv' not found in the workspace.")
        return
        
    print(f"Reading dataset: {dataset_path}...")
    df = pd.read_csv(dataset_path)
    
    print(f"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nDataset columns available:")
    print(list(df.columns))
    
    # 1. Clean missing or blank data
    initial_rows = len(df)
    # Check for NaN values
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print("\nFound missing/null values in columns:")
        print(null_counts[null_counts > 0])
        # Clean missing values
        df = df.dropna()
        print(f"Cleaned {initial_rows - len(df)} rows containing null values.")
    else:
        print("\nNo missing/null values found in the dataset.")
        
    # Check for blank strings/spaces if any object columns exist
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.strip()
        df = df[df[col] != '']
    cleaned_rows = len(df)
    if initial_rows - cleaned_rows > 0:
        print(f"Cleaned {initial_rows - cleaned_rows} rows containing empty values.")
    
    # Identify target and features
    target_col = 'target'
    if target_col not in df.columns:
        print(f"Error: Target column '{target_col}' not found in dataset columns.")
        return
        
    features = [col for col in df.columns if col != target_col]
    print(f"\nTarget label: {target_col}")
    print(f"Features ({len(features)}): {features}")
    
    X = df[features]
    y = df[target_col]
    
    # Distribution of target
    target_dist = y.value_counts()
    print("\nClass distribution:")
    for label, count in target_dist.items():
        label_name = "Malicious (1)" if label == 1 else "Safe (0)"
        print(f"  {label_name}: {count} ({count/len(y)*100:.2f}%)")
        
    # 2. Split dataset (80% training / 20% testing)
    print("\nSplitting dataset into 80% training and 20% testing...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set shape: {X_train.shape[0]} samples")
    print(f"Testing set shape: {X_test.shape[0]} samples")
    
    # 3. Train RandomForestClassifier
    print("\nTraining RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    print("Model training completed successfully.")
    
    # Evaluate model
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n=== Model Evaluation (Test Set) ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe (0)", "Malicious (1)"]))
    
    # Save the model, features list, and some safe baseline stats for predict reasons
    print("\nSaving trained model and metadata...")
    # Calculate median/mean values of features for Safe (0) URLs to use as thresholds/guidelines in explanations
    safe_stats = X_train[y_train == 0].mean().to_dict()
    
    model_data = {
        'model': clf,
        'features': features,
        'safe_baselines': safe_stats
    }
    
    output_model_file = os.path.join(base_dir, 'phishing_model.joblib')
    joblib.dump(model_data, output_model_file)
    print(f"Model saved to '{output_model_file}'.\n")

if __name__ == '__main__':
    main()
