"""Draw the Viterbi table for one real sentence, and the results."""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import read  # noqa: E402
from .model import MostCommonTag, Tagger  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})
SENTENCE = "We need to book a table"


def trellis(tagger, words, path):
    best, back = tagger.trellis(words)
    answer = tagger.tag(words)
    rows = sorted(t for t in tagger.tags if any(col[t] - max(col.values()) > math.log(0.005) for col in best))
    fig, ax = plt.subplots(figsize=(1.75 * len(words), 0.62 * len(rows) + 1))
    for i, col in enumerate(best):
        top = max(col.values())
        for t in rows:
            share, on = math.exp(col[t] - top), answer[i] == t
            y = rows.index(t)
            if i and back[i][t] in rows and share > 1e-4:
                right = on and answer[i - 1] == back[i][t]
                ax.annotate("", (i - 0.2, y), (i - 0.8, rows.index(back[i][t])),
                            arrowprops={"arrowstyle": "->", "color": BLUE if right else "#cccccc", "lw": 2.4 if right else 0.9})
            ax.scatter(i, y, s=520, color=plt.cm.Blues(0.08 + 0.55 * share ** 0.35), edgecolor=BLUE if on else "#bbbbbb", lw=2.2 if on else 0.8, zorder=3)
            ax.text(i, y, f"{share:.2f}" if share >= 0.005 else "0", ha="center", va="center", fontsize=8, zorder=4)
    ax.set_xticks(range(len(words)), words, fontsize=12)
    ax.set_yticks(range(len(rows)), rows)
    ax.set(xlim=(-0.5, len(words) - 0.5), ylim=(len(rows) - 0.4, -0.6))
    ax.xaxis.tick_top()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path)


def follow(tagger, path, top=10):
    """How often does each common tag come after each other one? Rows add up to 100%, tags that are left out included."""
    tags = [t for t, _ in tagger.tag_count.most_common(top)]
    share = [[100 * math.exp(tagger._log_follow[a][b]) for b in tags] for a in tags]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=75, aspect="auto")
    for i, row in enumerate(share):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 40 else "#333333" if v >= 5 else "#aaaaaa")
    ax.set_xticks(range(top), tags, fontsize=9)
    ax.set_yticks(range(top), tags, fontsize=9)
    ax.set(xlabel="... is followed by this tag (%)", ylabel="This tag ...")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path)


def overrule(tagger, word, before, after, path, tags=("NOUN", "ADJ")):
    """How the words around an unknown word can overrule its ending. Compares two tags, one piece of evidence at a time."""
    guess, share = tagger.guess_unknown(word), lambda t: tagger.tag_count[t] / tagger.total
    chance = lambda a, b: math.exp(tagger._log_follow[a][b])  # noqa: E731
    evidence = [(f"The ending of “{word}”\n(compared with an average word)", [guess[t] / share(t) for t in tags], "× {:.1f}"),
                ("Comes after a determiner", [100 * chance(before, t) for t in tags], "{:.0f}%"),
                ("Is followed by a noun", [100 * chance(t, after) for t in tags], "{:.0f}%")]
    evidence.append(("All three multiplied", [math.prod(values[i] for _, values, _ in evidence) / 10_000 for i in range(2)], "{:.2f}"))
    fig, axes = plt.subplots(1, 4, figsize=(10.4, 3.1))
    for ax, (title, values, style) in zip(axes, evidence):
        wins = [v == max(values) for v in values]
        bars = ax.bar(("noun", "adjective"), values, color=[BLUE if w else "#cfd8e3" for w in wins], width=0.62)
        ax.bar_label(bars, [style.format(v) for v in values], padding=3, fontsize=11)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(values) * 1.18)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
    axes[-1].set_facecolor("#fbf3ee")
    fig.tight_layout(w_pad=2)
    fig.savefig(path)
    return evidence


def main():
    m = json.loads(Path("results/metrics.json").read_text())
    train = read("train")
    tagger = Tagger(**m["settings"]).fit(train)
    trellis(tagger, SENTENCE.split(), "images/viterbi.png")
    follow(tagger, "results/follow.png")
    overrule(tagger, "glimmy", "DET", "NOUN", "images/overrule.png")  # She blorked the glimmy wugs
    print("model:", tagger.tag(SENTENCE.split()), "\nbaseline:", MostCommonTag().fit(train).tag(SENTENCE.split()))
    fig, ax = plt.subplots(figsize=(8, 3))
    kinds = ["all words", "seen in training", "new words"][::-1]
    for n, (name, colour) in enumerate((("most common tag", "#bfbfbf"), ("hidden Markov model", BLUE))):
        bars = ax.barh([i + (0.2 if n == 0 else -0.2) for i in range(3)], [m["test"][name][k] * 100 for k in kinds], 0.38, color=colour, label=name)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_yticks(range(3), kinds)
    ax.set(xlabel="Words tagged correctly", xlim=(0, 112))
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.18))
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
