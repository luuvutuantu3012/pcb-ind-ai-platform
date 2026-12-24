
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "reports" / "stain_audit"

SHORTLIST = AUDIT / "stain_review_shortlist.csv"
DECISIONS = AUDIT / "stain_shortlist_decisions.csv"

SUMMARY = AUDIT / "stain_review_summary.csv"
CORRECTIONS = AUDIT / "stain_correction_candidates.csv"
PENDING = AUDIT / "stain_pending_review.csv"

CORRECT = "Đúng - giữ nguyên"
SKIPPED = "Bỏ qua - không đánh giá"
FOLLOWUP = "Cần kiểm tra thêm"

CORRECTION_VERDICTS = {
    "Có box khoanh thiếu",
    "Có box khoanh thừa",
    "Có box vượt biên cần sửa",
    "Có box sai nhãn",
}


def main():

    if not SHORTLIST.is_file():
        raise FileNotFoundError(SHORTLIST)

    shortlist = pd.read_csv(
        SHORTLIST,
        keep_default_na=False,
    )

    if not DECISIONS.is_file():
        print("CHUA CO FILE DANH GIA:", DECISIONS)
        return

    decisions = pd.read_csv(
        DECISIONS,
        keep_default_na=False,
    )

    if decisions.empty:
        print("CHUA CO QUYET DINH DANH GIA.")
        return

    required = {
        "review_id", "split", "image",
        "verdict", "notes", "reviewed_at",
    }

    missing = required - set(decisions.columns)

    if missing:
        raise ValueError(
            f"Thieu cot trong decisions: {sorted(missing)}"
        )

    # Keep the latest decision for each image.
    decisions = decisions.sort_values(
        "reviewed_at",
        kind="stable",
    )

    decisions = decisions.drop_duplicates(
        subset=["review_id"],
        keep="last",
    )

    # Merge decisions with the original shortlist.
    data = shortlist.merge(
        decisions,
        on=["split", "image"],
        how="left",
        suffixes=("_shortlist", "_decision"),
        indicator=True,
    )

    data["verdict"] = (
        data["verdict"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    def classify(verdict):

        if verdict == CORRECT:
            return "CONFIRMED_OK"

        if verdict == SKIPPED:
            return "SKIPPED"

        if verdict == FOLLOWUP:
            return "NEEDS_FOLLOWUP"

        if verdict in CORRECTION_VERDICTS:
            return "NEEDS_CORRECTION"

        return "PENDING"

    data["audit_result"] = data["verdict"].apply(
        classify
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    status_order = [
        "CONFIRMED_OK",
        "NEEDS_CORRECTION",
        "NEEDS_FOLLOWUP",
        "SKIPPED",
        "PENDING",
    ]

    summary_rows = []

    for split in ["train", "val", "test"]:

        subset = data[data["split"] == split]

        for status in status_order:

            count = int(
                (subset["audit_result"] == status).sum()
            )

            if count > 0:
                summary_rows.append({
                    "split": split,
                    "result": status,
                    "images": count,
                })

    summary_df = pd.DataFrame(summary_rows)

    summary_df.to_csv(
        SUMMARY,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # CORRECTION CANDIDATES
    # --------------------------------------------------------

    correction_df = data[
        data["audit_result"] == "NEEDS_CORRECTION"
    ].copy()

    followup_df = data[
        data["audit_result"] == "NEEDS_FOLLOWUP"
    ].copy()

    candidates = pd.concat(
        [correction_df, followup_df],
        ignore_index=True,
    )

    candidates.to_csv(
        CORRECTIONS,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # PENDING IMAGES
    # --------------------------------------------------------

    pending_df = data[
        data["audit_result"] == "PENDING"
    ].copy()

    pending_df.to_csv(
        PENDING,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------

    print("=" * 60)
    print("PCB-IND STAIN REVIEW SUMMARY")
    print("=" * 60)

    print("SHORTLIST IMAGES:", len(shortlist))
    print("REVIEWED IMAGES:", int(
        (data["audit_result"] != "PENDING").sum()
    ))

    print("\nRESULT DISTRIBUTION:")

    for status in status_order:

        count = int(
            (data["audit_result"] == status).sum()
        )

        print(f"{status:22s}: {count}")

    print("\nCORRECTION CANDIDATES:", len(correction_df))
    print("FOLLOW-UP REQUIRED:", len(followup_df))
    print("PENDING:", len(pending_df))

    print("\nOUTPUT FILES:")
    print("SUMMARY:", SUMMARY)
    print("CORRECTIONS:", CORRECTIONS)
    print("PENDING:", PENDING)

    print("\nORIGINAL YOLO LABELS: UNCHANGED")
    print("=" * 60)


if __name__ == "__main__":
    main()
