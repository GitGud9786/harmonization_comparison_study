import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = Path("Data/IXI Dataset")
SEED = 42
rows = []
for f in sorted(RAW.glob("*.nii.gz")):
    m = re.match(r"IXI(\d+)-(Guys|HH|IOP)-\d+-T1\.nii\.gz", f.name)
    if m:
        rows.append({"subject": m.group(1), "site": m.group(2), "path": str(f)})
df = pd.DataFrame(rows)
assert df.subject.is_unique, "Duplicate subject IDs found"

parts = []
for site, g in df.groupby("site"):
    tr, te = train_test_split(g, test_size=0.2, random_state=SEED)
    parts.append(tr.assign(split="train"))
    parts.append(te.assign(split="test"))
out = pd.concat(parts)
out.to_csv("splits.csv", index=False)
print(out.groupby(["site", "split"]).size())

df = pd.read_csv("splits.csv")
df["in_paths"] = [str(Path(p).resolve()) for p in df.path]
df["out_paths"] = [
    str((Path("processed") / r.split / r.site / Path(r.path).name).resolve())
    for r in df.itertuples()
]
for p in df.out_paths:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
df[["in_paths", "out_paths"]].to_csv("iguane_in_out.csv", index=False)