"""Choose settings on the development part, then score once on the test part."""
import json
import time
from collections import Counter
from itertools import product
from pathlib import Path

from .data import read
from .model import MostCommonTag, Tagger


def score(tagger, sentences, known):
    right = Counter()
    total = Counter()
    mix = Counter()
    for s in sentences:
        for (w, t), g in zip(s, tagger.tag([w for w, _ in s])):
            kind = "seen in training" if w.lower() in known else "new words"
            for k in ("all words", kind):
                total[k] += 1
                right[k] += t == g
            mix[t, g] += 1
    return {k: round(right[k] / total[k], 4) for k in ("all words", "seen in training", "new words")}, mix, total


def main():
    train, dev, test = (read(s) for s in ("train", "dev", "test"))
    known = {w.lower() for s in train for w, _ in s}
    grid = {}
    for longest, rare, trust in product((3, 4, 5), (1, 3, 10), (1.0, 3.0)):
        t = Tagger(longest_ending=longest, rare=rare, trust=trust).fit(train)
        grid[longest, rare, trust] = score(t, dev, known)[0]["all words"]
    longest, rare, trust = max(grid, key=grid.get)
    models = {"most common tag": MostCommonTag().fit(train), "hidden Markov model": Tagger(longest_ending=longest, rare=rare, trust=trust).fit(train)}
    report = {"train_sentences": len(train), "test_sentences": len(test), "settings": {"longest_ending": longest, "rare": rare, "trust": trust},
              "dev_best": max(grid.values()), "test": {}}
    for name, m in models.items():
        start = time.time()
        report["test"][name], mix, total = score(m, test, known)
        report["test"][name]["words_per_second"] = round(total["all words"] / (time.time() - start))
    report["test_words"] = total["all words"]
    report["share_of_new_words"] = round(total["new words"] / total["all words"], 4)
    report["mistakes"] = [[t, g, n] for (t, g), n in mix.most_common() if t != g][:12]
    report["confusion"] = {f"{t}|{g}": n for (t, g), n in mix.items()}
    hmm = models["hidden Markov model"]
    report["examples"] = {s: hmm.tag(s.split()) for s in ("They can fish", "I left my left shoe", "The old man the boat", "She blorked the glimmy wugs",
                                                          "Time flies like an arrow", "We need to book a table and read the book")}
    whole = sum(all(t == g for (_, t), g in zip(s, hmm.tag([w for w, _ in s]))) for s in test)
    report["sentences_fully_right"] = round(whole / len(test), 4)
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "confusion"}, indent=1))


if __name__ == "__main__":
    main()
