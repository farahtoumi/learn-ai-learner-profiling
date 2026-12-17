# main.py — Training Pipeline
# encoding: utf-8

from preprocessing import load_data, create_features, prepare_data
from model import (
    find_optimal_k,
    apply_clustering,
    assign_profiles,
    train_classifier,
)

def main():
    print("="*70)
    print("TRAINING — Learning Behavior Model")
    print("="*70)

    # 1. Load
    df = load_data()
    print(f"Loaded {len(df)} students.")

    # 2. Features
    df = create_features(df)
    Xs, scaler = prepare_data(df)

    # 3. Clustering
    k = find_optimal_k(Xs)
    df, km = apply_clustering(df, Xs, k)
    df = assign_profiles(df, km)

    # 4. Classifier
    clf = train_classifier(df, Xs)

    print("\nAll models saved in /models/")
    print("Run:  streamlit run app.py\n")

if __name__ == "__main__":
    main()