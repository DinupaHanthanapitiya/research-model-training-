import pandas as pd
from pathlib import Path
import json

try:
    file_path = Path("dataset/smart_contracts_1000.csv")
    df = pd.read_csv(file_path)
    codes = df["code"].astype(str).tolist()
    print("Length:", len(codes))
    out = json.dumps({"success": True, "codes": codes})
    print("JSON length:", len(out))
except Exception as e:
    import traceback
    traceback.print_exc()
