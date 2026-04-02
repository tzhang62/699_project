import json
import os
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = DATA_DIR / "json"

TRAIT_GROUPS = {
    "big_five": {
        "scale": "1-5",
        "cols": ["extrovert.x", "agreeable.x", "conscientious.x", "neurotic.x", "open.x"],
    },
    "moral_foundations": {
        "scale": "1-6",
        "cols": ["care.x", "fairness.x", "loyalty.x", "authority.x", "purity.x", "freedom.x"],
    },
    "schwartz_values": {
        "scale": "1-6",
        "cols": [
            "conform.x", "tradition.x", "benevolence.x", "universalism.x",
            "self_direction.x", "stimulation.x", "hedonism.x", "achievement.x",
            "power.x", "security.x",
        ],
    },
    "decision_style": {
        "scale": "1-5",
        "cols": ["rational.x", "intuitive.x"],
    },
}

DEMOGRAPHIC_COLS = [
    "age.x", "sex.x", "race.x", "edu.x", "marital.x",
    "employment.x", "income.x", "religion.x", "ideology.x",
]

ALL_PERSONA_COLS = [
    col for group in TRAIT_GROUPS.values() for col in group["cols"]
] + DEMOGRAPHIC_COLS


def load_data():
    info = pd.read_csv(DATA_DIR / "full_info.csv")
    dialog = pd.read_csv(DATA_DIR / "full_dialog.csv")
    return info, dialog


def _clean_val(val):
    if pd.isna(val):
        return None
    if isinstance(val, float) and val == int(val):
        return int(val)
    return val


def get_persuadee_persona(info: pd.DataFrame, dialogue_id: str) -> dict | None:
    row = info[(info["B2"] == dialogue_id) & (info["B4"] == 1)]
    if row.empty:
        return None
    row = row.iloc[0]
    if row[ALL_PERSONA_COLS].isna().all():
        return None

    persona = {}
    for group_name, group_info in TRAIT_GROUPS.items():
        scores = {}
        for col in group_info["cols"]:
            scores[col.removesuffix(".x")] = _clean_val(row[col])
        persona[group_name] = {
            "scale": group_info["scale"],
            "scores": scores,
        }

    demographics = {}
    for col in DEMOGRAPHIC_COLS:
        demographics[col.removesuffix(".x")] = _clean_val(row[col])
    persona["demographics"] = demographics

    return persona


def build_conversation(dialog_group: pd.DataFrame) -> list[dict]:
    turns = []
    for turn_num, turn_df in dialog_group.groupby("Turn", sort=True):
        turn_entry = {"turn": int(turn_num), "utterances": []}
        for _, row in turn_df.iterrows():
            role = "persuader" if row["B4"] == 0 else "persuadee"
            turn_entry["utterances"].append({
                "role": role,
                "text": str(row["Unit"]),
            })
        turns.append(turn_entry)
    return turns


def process_conversations():
    info, dialog = load_data()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dialogue_ids = dialog["B2"].unique()
    count = 0

    skipped = 0
    for did in sorted(dialogue_ids):
        group = dialog[dialog["B2"] == did]
        persona = get_persuadee_persona(info, did)

        if persona is None:
            skipped += 1
            continue

        persuadee_rows = info[(info["B2"] == did) & (info["B4"] == 1)]
        persuadee_id = persuadee_rows.iloc[0]["B3"]
        donation = persuadee_rows.iloc[0]["B6"]
        if pd.isna(donation):
            donation = None

        record = {
            "dialogue_id": did,
            "persuadee": persuadee_id,
            "donation": donation,
            "persona": persona,
            "full_conversation": build_conversation(group),
        }

        out_path = OUTPUT_DIR / f"{did}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        count += 1

    print(f"Processed {count} conversations, skipped {skipped} (missing persona) -> {OUTPUT_DIR}")


if __name__ == "__main__":
    process_conversations()
