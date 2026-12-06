import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_MANIFEST = PROJECT_ROOT / "reports" / "v4_dataset_split.csv"
GROUP_FILE = PROJECT_ROOT / "reports" / "v4_group_assignments_proposed.csv"
OUTPUT_MANIFEST = PROJECT_ROOT / "reports" / "v5_dataset_split.csv"

RANDOM_STATE = 42
VALIDATION_FRACTION = 0.20


def main():
    print("=" * 65)
    print("TruthLens AI - V5 Source-Aware Grouped Split")
    print("=" * 65)

    manifest = pd.read_csv(INPUT_MANIFEST)
    groups = pd.read_csv(GROUP_FILE)

    required_manifest = {"video_id", "label", "split", "frame_folder"}
    required_groups = {
        "video_id", "label", "language", "proposed_group_id"
    }

    if not required_manifest.issubset(manifest.columns):
        raise ValueError("V4 manifest is missing required columns.")

    if not required_groups.issubset(groups.columns):
        raise ValueError("Group file is missing required columns.")

    if manifest["video_id"].duplicated().any():
        raise ValueError("Duplicate video IDs in V4 manifest.")

    if groups["video_id"].duplicated().any():
        raise ValueError("Duplicate video IDs in group file.")

    data = manifest.merge(
        groups[
            ["video_id", "label", "language", "proposed_group_id"]
        ],
        on="video_id",
        how="left",
        validate="one_to_one",
        suffixes=("_manifest", "_group")
    )

    if data["proposed_group_id"].isna().any():
        raise ValueError("Some manifest videos have no group assignment.")

    # Normalize manifest labels: 0 = Real, 1 = Fake.
    data["label_manifest"] = pd.to_numeric(
        data["label_manifest"], errors="coerce"
    )

    # Normalize group labels: Real = 0, Fake = 1.
    data["label_group"] = (
        data["label_group"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"real": 0, "fake": 1})
    )

    if data["label_manifest"].isna().any():
        raise ValueError("Invalid labels in V4 manifest.")

    if data["label_group"].isna().any():
        raise ValueError("Unexpected labels in group file.")

    if not (data["label_manifest"] == data["label_group"]).all():
        raise ValueError("Label mismatch remains after normalization.")

    data["label"] = data["label_manifest"].astype(int)

    if not set(data["label"].unique()).issubset({0, 1}):
        raise ValueError("Labels must be 0 (Real) or 1 (Fake).")

    # Verify source and language.
    data["source"] = data["frame_folder"].str.contains(
        "v4_frames", case=False
    ).map({True: "Additional", False: "Original"})

    data["language"] = data["language"].str.lower()

    # Only the existing V4 training pool is eligible for a new split.
    train_pool = data[data["split"] == "train"].copy()
    reserved = data[data["split"] != "train"].copy()

    if len(train_pool) != 335:
        raise ValueError(
            f"Expected 335 training videos, found {len(train_pool)}."
        )

    if len(reserved[reserved["split"] == "validation"]) != 30:
        raise ValueError("Expected 30 reserved V4 validation videos.")

    if len(reserved[reserved["split"] == "test"]) != 30:
        raise ValueError("Expected 30 reserved V4 test videos.")

    # Each group must have one consistent language-label-source stratum.
    train_pool["stratum"] = (
        train_pool["language"].astype(str) + "_" +
        train_pool["label"].astype(str) + "_" +
        train_pool["source"].astype(str)
    )

    # Groups may contain different labels or sources. Keep them together during stratified splitting.\n\n    # StratifiedGroupKFold keeps each group intact.
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    selected_split = None
    selected_score = float("inf")

    # Evaluate deterministic candidate folds and select the closest
    # to 20% validation while retaining all strata where possible.
    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(
            train_pool,
            train_pool["stratum"],
            groups=train_pool["proposed_group_id"]
        ),
        start=1
    ):
        candidate_train = train_pool.iloc[train_idx]
        candidate_val = train_pool.iloc[val_idx]

        # Score class/source/language balance and validation size.
        full_counts = train_pool["stratum"].value_counts(normalize=True)
        val_counts = candidate_val["stratum"].value_counts(normalize=True)

        all_strata = full_counts.index.union(val_counts.index)
        val_counts = val_counts.reindex(all_strata, fill_value=0)
        full_counts = full_counts.reindex(all_strata, fill_value=0)

        distribution_error = (val_counts - full_counts).abs().sum()
        size_error = abs(
            len(candidate_val) / len(train_pool) - VALIDATION_FRACTION
        )

        score = distribution_error + size_error

        print(
            f"Candidate fold {fold}: "
            f"train={len(candidate_train)}, "
            f"validation={len(candidate_val)}, "
            f"score={score:.6f}"
        )

        if score < selected_score:
            selected_score = score
            selected_split = (train_idx, val_idx)

    if selected_split is None:
        raise RuntimeError("Unable to create a grouped split.")

    train_idx, val_idx = selected_split

    v5_train = train_pool.iloc[train_idx].copy()
    v5_val = train_pool.iloc[val_idx].copy()

    v5_train["split"] = "train"
    v5_val["split"] = "validation"

    # Keep V4 holdouts unchanged.
    output_reserved = reserved[
        ["video_id", "label", "split", "frame_folder"]
    ].copy()

    # Keep old V4 validation videos reserved, not part of V5 validation.
    output_reserved.loc[
        output_reserved["split"] == "validation", "split"
    ] = "reserved_v4_validation"

    output_train = v5_train[
        ["video_id", "label", "split", "frame_folder"]
    ]

    output_val = v5_val[
        ["video_id", "label", "split", "frame_folder"]
    ]

    output = pd.concat(
        [output_train, output_val, output_reserved],
        ignore_index=True
    )

    # Integrity checks.
    if output["video_id"].duplicated().any():
        raise RuntimeError("Duplicate video IDs in V5 output.")

    original_ids = set(manifest["video_id"])
    output_ids = set(output["video_id"])

    if original_ids != output_ids:
        raise RuntimeError("V5 output does not preserve the manifest inventory.")

    train_ids = set(v5_train["video_id"])
    val_ids = set(v5_val["video_id"])
    reserved_ids = set(reserved["video_id"])

    if train_ids & val_ids or train_ids & reserved_ids or val_ids & reserved_ids:
        raise RuntimeError("Video leakage detected between splits.")

    # Verify every related group remains entirely in one split.
    group_split_counts = output.merge(
        groups[["video_id", "proposed_group_id"]],
        on="video_id",
        validate="one_to_one"
    ).groupby("proposed_group_id")["split"].nunique()

    if (group_split_counts > 1).any():
        raise RuntimeError("A related group crosses V5 splits.")

    # Confirm the original V4 validation and test videos remain reserved.
    original_val_ids = set(
        manifest.loc[manifest["split"] == "validation", "video_id"]
    )
    original_test_ids = set(
        manifest.loc[manifest["split"] == "test", "video_id"]
    )

    new_val_ids = set(
        output.loc[
            output["split"] == "reserved_v4_validation", "video_id"
        ]
    )
    new_test_ids = set(
        output.loc[output["split"] == "test", "video_id"]
    )

    if original_val_ids != new_val_ids:
        raise RuntimeError("Existing V4 validation videos were not preserved.")

    if original_test_ids != new_test_ids:
        raise RuntimeError("Existing V4 test videos were not preserved.")

    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_MANIFEST, index=False)

    print("\nV5 SPLIT COUNTS")
    print(output.groupby(["split", "label"]).size().to_string())

    print("\nV5 TRAINING SOURCE DISTRIBUTION")
    print(pd.crosstab(v5_train["source"], v5_train["label"]))

    print("\nV5 VALIDATION SOURCE DISTRIBUTION")
    print(pd.crosstab(v5_val["source"], v5_val["label"]))

    print("\nV5 VALIDATION LANGUAGE DISTRIBUTION")
    print(pd.crosstab(v5_val["language"], v5_val["label"]))

    print("\nINTEGRITY CHECKS")
    print("Unique video IDs: PASS")
    print("All group assignments matched: PASS")
    print("Related groups kept together: PASS")
    print("V4 validation preserved: PASS")
    print("V4 test preserved: PASS")
    print("No train/validation/reserved overlap: PASS")
    print("Complete manifest inventory preserved: PASS")

    print("\nV5 manifest saved to:")
    print(OUTPUT_MANIFEST)


if __name__ == "__main__":
    main()
