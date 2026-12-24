import pandas as pd
from pathlib import Path

folder = Path("reports/stain_audit")
for filename in ["stain_correction_candidates.csv", "stain_review_summary.csv"]:
    path = folder / filename
    print("\n" + "=" * 70)
    print(filename)
    print("=" * 70)
    df = pd.read_csv(path, keep_default_na=False)
    print("COLUMNS:", df.columns.tolist())
    if filename == "stain_review_summary.csv":
        cols = [c for c in df.columns if any(k in c.lower() for k in ["verdict", "status", "result", "decision"])]
        if cols:
            col = cols[0]
            df = df[df[col].astype(str).str.contains("NEEDS_CORRECTION|NEEDS_FOLLOWUP", case=False, regex=True)]
    print(df.to_string(index=False))
