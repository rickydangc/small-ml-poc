import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    df = pd.read_csv("data/raw.csv")
    scaler = StandardScaler()
    df[["feature_1_scaled", "feature_2_scaled"]] = scaler.fit_transform(
        df[["feature_1", "feature_2"]]
    )
    features = df[["feature_1_scaled", "feature_2_scaled", "target"]]
    features.to_csv("data/features.csv", index=False)

if __name__ == "__main__":
    main()
