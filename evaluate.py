import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

ART = Path(__file__).resolve().parents[1] / "artifacts"
REP = Path(__file__).resolve().parents[1] / "reports"
REP.mkdir(parents=True, exist_ok=True)

def plot_confusions(results):
    for name, res in results.items():
        cm = np.array(res["confusion_matrix"])
        fig = plt.figure()
        disp = ConfusionMatrixDisplay(cm)
        disp.plot(values_format="d")
        plt.title(f"Confusion Matrix - {name}")
        out = REP / f"confusion_{name}.png"
        plt.savefig(out, bbox_inches="tight")
        plt.close(fig)

def summarize_table(results):
    rows = []
    for name, res in results.items():
        auc = res.get("auc", None)
        f1 = res.get("report", {}).get("weighted avg", {}).get("f1-score", None)
        acc = res.get("report", {}).get("accuracy", None)
        rows.append({"model": name, "AUC": auc, "F1_weighted": f1, "Accuracy": acc})
    df = pd.DataFrame(rows).sort_values(by=["AUC","F1_weighted"], ascending=False)
    df.to_csv(REP / "model_summary.csv", index=False)
    return df

def main():
    try:
        results = json.load(open(ART / "eval_results.json"))
    except FileNotFoundError:
        print("No eval_results.json found in artifacts/. Run training first.")
        return
    df = summarize_table(results)
    print(df)
    plot_confusions(results)
    print(f"Saved plots and summary to: {REP}")

if __name__ == "__main__":
    main()
