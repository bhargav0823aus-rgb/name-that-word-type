"""A hidden Markov model for tagging words.

The idea: imagine someone first wrote down a row of tags, then turned each tag into a word. We only see
the words. Two tables let us work backwards:

    follow[a][b]    how often tag b comes after tag a          (a determiner is often followed by a noun)
    word given tag  how often this tag is written as this word  (a determiner is often "the")
"""
import math
from collections import Counter, defaultdict

START, END = "<start>", "<end>"


def shape(word):
    """A rough picture of the word, used when we have never seen it."""
    if any(c.isdigit() for c in word):
        return "digit"
    if not any(c.isalpha() for c in word):
        return "symbol"
    return "capital" if word[0].isupper() else "hyphen" if "-" in word else "lower"


class Tagger:
    def __init__(self, extra=0.1, longest_ending=4, rare=2, trust=3.0):
        self.extra, self.longest, self.rare, self.trust = extra, longest_ending, rare, trust

    def fit(self, sentences):
        self.follow, self.words, self.tag_count = defaultdict(Counter), defaultdict(Counter), Counter()
        for s in sentences:
            tags = [START] + [t for _, t in s] + [END]
            for a, b in zip(tags, tags[1:]):
                self.follow[a][b] += 1
            for w, t in s:
                self.words[w][t] += 1
                self.tag_count[t] += 1
        self.tags = sorted(self.tag_count)
        self.total = sum(self.tag_count.values())
        # Learn word endings and shapes from rare words only, because new words behave like rare words.
        self.endings = defaultdict(Counter)
        for w, tags in self.words.items():
            if sum(tags.values()) <= self.rare:
                for key in self._clues(w):
                    self.endings[key].update(tags)
        self._log_follow = {a: {b: math.log((self.follow[a][b] + self.extra) / (sum(self.follow[a].values()) + self.extra * (len(self.tags) + 1)))
                                for b in self.tags + [END]} for a in [START] + self.tags}
        self._cache = {}
        return self

    def _clues(self, word):
        """From the vaguest clue to the most exact: shape, then the last letter, the last two, and so on."""
        s, low = shape(word), word.lower()
        return [s] + [(s, low[-n:]) for n in range(1, min(self.longest, len(low)) + 1)]

    def guess_unknown(self, word):
        """P(tag) for a new word. Each longer ending adjusts the answer from the shorter one."""
        p = {t: self.tag_count[t] / self.total for t in self.tags}
        for key in self._clues(word):
            seen = self.endings.get(key)
            if seen:
                n = sum(seen.values())
                p = {t: (seen[t] + self.trust * p[t]) / (n + self.trust) for t in self.tags}
        return p

    def word_given_tag(self, word):
        """log P(word | tag), up to a constant that is the same for every tag."""
        if word not in self._cache:
            known = self.words.get(word) or (self.words.get(word.lower()) if word[:1].isupper() else None)
            if known:
                n = sum(known.values())
                unknown = self.guess_unknown(word)  # a small share, in case the word has a use we have not seen
                p = {t: (known[t] + 0.1 * unknown[t]) / (n + 0.1) for t in self.tags}
            else:
                p = self.guess_unknown(word)
            # Bayes' rule: P(word | tag) = P(tag | word) x P(word) / P(tag). P(word) is the constant.
            self._cache[word] = {t: math.log(p[t] * self.total / self.tag_count[t]) if p[t] > 0 else -50.0 for t in self.tags}
        return self._cache[word]

    def trellis(self, words):
        """The Viterbi algorithm.

        best[i][t] is the score of the best way to tag words 0 to i that ends in tag t. To fill it in we only
        need the column before. That turns 17 x 17 x 17 ... possible taggings into a short sum per word.
        """
        best, back = [], []
        for i, w in enumerate(words):
            emit, now, came = self.word_given_tag(w), {}, {}
            for t in self.tags:
                if i == 0:
                    now[t], came[t] = self._log_follow[START][t] + emit[t], START
                else:
                    score, prev = max((best[-1][p] + self._log_follow[p][t], p) for p in self.tags)
                    now[t], came[t] = score + emit[t], prev
            best.append(now)
            back.append(came)
        return best, back

    def tag(self, words):
        if not words:
            return []
        best, back = self.trellis(words)
        t = max(self.tags, key=lambda x: best[-1][x] + self._log_follow[x][END])
        out = [t]
        for i in range(len(words) - 1, 0, -1):  # follow the arrows back to the start
            t = back[i][t]
            out.append(t)
        return out[::-1]


class MostCommonTag:
    """Baseline: give each word the tag it had most often. New words are nouns."""

    def fit(self, sentences):
        table = defaultdict(Counter)
        for s in sentences:
            for w, t in s:
                table[w.lower()][t] += 1
        self.best = {w: c.most_common(1)[0][0] for w, c in table.items()}
        return self

    def tag(self, words):
        return [self.best.get(w.lower(), "NOUN") for w in words]
