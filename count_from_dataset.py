import pandas as pd

DATASET_PATH = "data.csv"

def get_dataset_counts():
    df = pd.read_csv(DATASET_PATH)

    # ✅ New dataset column
    text_column = "Hazardous Event Description"

    counts = {
        "Fall / Slip Accident": 0,
        "Stairs Accident": 0,
        "Escalator / Crowd Accident": 0,
        "Electrical Accident": 0,
        "Train Struck Accident": 0,
        "Other / Unclassified Accident": 0
    }

    for text in df[text_column].dropna():
        text = str(text).lower()

        if any(w in text for w in [
            "electric", "electrical", "shock", "electrocution", "wire", "current"
        ]):
            counts["Electrical Accident"] += 1

        elif any(w in text for w in [
            "train", "hit by train", "run over", "collision", "struck by train"
        ]):
            counts["Train Struck Accident"] += 1

        elif any(w in text for w in [
            "escalator", "crowd", "congestion", "overcrowd", "stampede"
        ]):
            counts["Escalator / Crowd Accident"] += 1

        elif any(w in text for w in [
            "stairs", "steps", "staircase", "footbridge", "overbridge"
        ]):
            counts["Stairs Accident"] += 1

        elif any(w in text for w in [
            "slip", "slipped", "fall", "fell", "fallen", "wet", "imbalance"
        ]):
            counts["Fall / Slip Accident"] += 1

        else:
            counts["Other / Unclassified Accident"] += 1

    return counts


# 🔍 DEBUG CHECK (RUN THIS ONCE)
if __name__ == "__main__":
    counts = get_dataset_counts()
    print("\n📊 Accident Report Counts from Dataset:\n")
    total = 0
    for k, v in counts.items():
        print(f"{k:<35}: {v}")
        total += v
    print("-" * 45)
    print(f"{'TOTAL':<35}: {total}")
