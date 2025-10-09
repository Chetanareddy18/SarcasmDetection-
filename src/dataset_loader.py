import json
import pandas as pd
from pathlib import Path

def load_sarcasm_dataset(version="v1"):
    """
    Loads the Sarcasm Headlines dataset.
    Args:
        version (str): 'v1' or 'v2'
    Returns:
        DataFrame: Pandas DataFrame with ['headline', 'is_sarcastic']
    """
    base_path = Path(__file__).resolve().parents[1] / "data" / "raw"
    if version == "v1":
        file_path = base_path / "Sarcasm_Headlines_Dataset.json"
    else:
        file_path = base_path / "Sarcasm_Headlines_Dataset_v2.json"
    
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    return df[["headline", "is_sarcastic"]]

if __name__ == "__main__":
    # Quick test
    df1 = load_sarcasm_dataset("v1")
    df2 = load_sarcasm_dataset("v2")
    print("V1 shape:", df1.shape)
    print("V2 shape:", df2.shape)
    print(df1.head())
