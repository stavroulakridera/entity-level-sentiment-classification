"""Calculate agreement from completed independent annotations and a hidden key."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

LABELS = {"Negative", "Neutral", "Positive", "Irrelevant"}


def agreement(sheet, key):
    cols = ["Item_ID", "Annotator_1_Label", "Annotator_2_Label"]
    data = sheet[cols].merge(key[["Item_ID", "Original_Label"]], on="Item_ID", validate="one_to_one", how="outer", indicator=True)
    if len(data) != 200 or not data["_merge"].eq("both").all():
        raise ValueError("Expected 200 consistently identified annotations and reference labels")
    if any(not data[c].isin(LABELS).all() for c in cols[1:] + ["Original_Label"]):
        raise ValueError("Missing or invalid labels; complete independent annotation first")
    if not data.Original_Label.value_counts().eq(50).all() or data.Original_Label.nunique() != 4:
        raise ValueError("Expected 50 reference instances per class")
    a, b, y = data.Annotator_1_Label, data.Annotator_2_Label, data.Original_Label
    return dict(annotated_instances=len(data), independent_annotators=2,
                inter_annotator_agreement_percent=100 * a.eq(b).mean(),
                cohens_kappa=cohen_kappa_score(a, b),
                annotator_1_dataset_agreement_percent=100 * a.eq(y).mean(),
                annotator_2_dataset_agreement_percent=100 * b.eq(y).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True, help="Completed sheet (both independent labels)")
    p.add_argument("--key", type=Path, required=True, help="Hidden reference key")
    p.add_argument("--out", type=Path, default=Path("results/dataset_diagnostics/human_annotation_agreement.csv"))
    args = p.parse_args()
    result = pd.DataFrame([agreement(pd.read_csv(args.annotations), pd.read_csv(args.key))])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
