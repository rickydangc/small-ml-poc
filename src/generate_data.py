import os
import numpy as np
import pandas as pd

def main():
    np.random.seed(42)

    os.makedirs("data", exist_ok=True)

    n_samples = 1000
    X1 = np.random.normal(0, 1, n_samples)
    X2 = np.random.normal(5, 2, n_samples)
    noise = np.random.normal(0, 0.5, n_samples)

    y = 3 * X1 + 2 * X2 + noise

    df = pd.DataFrame({
        "feature_1": X1,
        "feature_2": X2,
        "target": y
    })

    df.to_csv("data/raw.csv", index=False)
    print("Synthetic raw data generated")

if __name__ == "__main__":
    main()
