import pandas as pd
import numpy as np

def load_and_clean_data(file_path):
    """
    Loads network traffic dataset, encodes labels, and handles missing/infinite values.
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path, low_memory=False)

    if "Label" in df.columns:
        df["Label"] = df["Label"].apply(lambda x: 0 if x == "Benign" else 1)
        y = df["Label"].values
        X = df.drop(columns=["Label"])
    else:
        y = None
        X = df.copy()

    X.columns = X.columns.str.strip()
    
    print("Converting to numeric and cleaning...")
    X = X.astype(str).apply(lambda col: pd.to_numeric(col, errors="coerce"))
    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    return X, y

if __name__ == "__main__":
    # Example usage:
    # X, y = load_and_clean_data("data/dataset.csv")
    pass
