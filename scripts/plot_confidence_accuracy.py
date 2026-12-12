"""Plot ARC-Easy accuracy by answer-score confidence bin."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "BF16": "qwen_bf16_acr_easy.json",
    "NF4": "qwen_int4_acr_easy.json",
    "Custom INT8": "qwen_int8_mine_acr_easy.json",
}
edges = np.linspace(0, 1, 6)
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(5)
width = 0.25
for index, (name, filename) in enumerate(MODELS.items()):
    data = json.loads((ROOT / "results" / filename).read_text())
    samples = data["samples"]["arc_easy"]
    confidence, correct = [], []
    for sample in samples:
        scores = np.array([response[0] for response in sample["filtered_resps"]])
        probabilities = np.exp(scores - scores.max())
        probabilities /= probabilities.sum()
        confidence.append(probabilities.max())
        correct.append(sample["acc"])
    confidence, correct = np.array(confidence), np.array(correct)
    bins = np.minimum(np.searchsorted(edges, confidence, side="right") - 1, 4)
    counts = np.bincount(bins, minlength=5)
    accuracy = [correct[bins == i].mean() * 100 if counts[i] else np.nan for i in range(5)]
    bars = ax.bar(x + (index - 1) * width, accuracy, width, label=name)
    for bar, count in zip(bars, counts):
        if count:
            ax.annotate(f"n={count}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, rotation=90)
ax.set(xticks=x, xticklabels=["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"],
       xlabel="Confidence in selected answer (softmax of answer log-likelihoods)",
       ylabel="Accuracy (%)", ylim=(0, 110), title="ARC-Easy accuracy by confidence bin")
ax.legend(ncol=3, loc="upper left")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(ROOT / "results" / "arc_easy_accuracy_by_confidence.png", dpi=200)
