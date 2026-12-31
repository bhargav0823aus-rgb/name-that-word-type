# Name That Word Type

<!-- series -->
*Project 8 of 20 in my NLP from scratch series. Previous: [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review) · next: [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names)*
<!-- /series -->

Is *book* a noun or a verb? It depends. In *read the book* it is a noun. In *book a table* it is a verb. You work it out from the words around it, and so does this program.

It is a **part-of-speech tagger**, built from scratch in plain Python with a hidden Markov model and the Viterbi algorithm.

## The idea

Imagine that someone first wrote a row of tags, then turned each tag into a word. We can only see the words. The job is to work out the most likely row of tags behind them.

![Hidden tags and visible words](images/hidden-markov-model.png)

Two things are learned by counting, from sentences that people have already tagged:

- **Which tag follows which.** After *to* (tagged PART), 69% of the next words are verbs and only 8% are nouns.
- **Which words go with which tag.** *Book* was a noun 22 times in the training text, and a verb 9 times.

## A worked example

**We need to *book* a table.** Look only at *book*:

| | Fits the word itself | Fits after *to* | Both together |
|---|---|---|---|
| Noun | 4.17 | 0.077 | 0.32 |
| Verb | 2.63 | 0.691 | **1.82** |

On its own, *book* looks more like a noun. After *to*, a verb is far more likely. Multiply the two, and verb wins.

*("Fits the word itself" is how much more often the word has this tag than an average word does.)*

## Finding the best row of tags

With 17 possible tags, a six-word sentence has 17⁶ = **24 million** possible taggings. The Viterbi algorithm finds the best one without trying them all. The trick: the best way to reach a word must build on the best way to reach the word before it, so everything else can be forgotten.

This is the real table from the trained model. Each circle shows how good the best path to that tag is, compared with the best tag for that word. The blue line is the answer.

![The Viterbi table](images/viterbi.png)

Look at *to*: when the program reaches it, two tags still look possible (1.00 and 0.51). It keeps both, and the next word settles it.

## How the code works

[model.py](src/postag/model.py) is about 130 lines. This is the heart of it:

```python
for t in self.tags:
    score, prev = max((best[-1][p] + self._log_follow[p][t], p) for p in self.tags)
    now[t], came[t] = score + emit[t], prev
```

For each tag, find the best previous tag and remember where you came from. At the end, follow the arrows back to the start.

### What about words it has never seen?

7.5% of the words in the test are new. The tagger looks at their endings and shape, learned from rare words in the training text:

> She **blorked** the **glimmy** **wugs**

| Made-up word | From its ending alone | In the sentence |
|---|---|---|
| blorked | verb (95%) | VERB ✓ |
| glimmy | noun (69%), adjective (20%) | ADJ ✓ |
| wugs | noun (94%) | NOUN ✓ |

*Glimmy* is the interesting one. Its ending points to a noun, but between *the* and another noun, an adjective makes more sense. The two clues work together.

## Results

Trained on 12,544 sentences and tested on 2,077 others (25,094 words) from emails, reviews, blogs and forums.

![Results](results/scores.png)

| Method | All words | Words seen before | New words |
|---|---|---|---|
| Give each word its most common tag | 86.2% | 90.8% | 28.6% |
| **Hidden Markov model** | **92.6%** | 94.0% | **75.8%** |

- The simple method is a strong opponent, because most words nearly always have the same tag.
- Nearly half of the mistakes disappear (13.8% wrong down to 7.4%), with the biggest gain on new words.
- **92.6% sounds better than it is.** Only 54% of *sentences* are completely right, because one mistake in a long sentence is enough to spoil it.

## Where it goes wrong

| Mistake | Why |
|---|---|
| I left my **left** shoe → VERB | *left* is usually a verb, and the model only looks at one tag before it |
| The old **man** the boat → NOUN | Here *man* is a verb (old people operate the boat). Most people get this wrong the first time too |
| Names and ordinary nouns (407 mistakes) | *Best Western* or *best western*? People online do not use capitals consistently |
| *that*, *to* and *have* | The commonest words cause the most mistakes, because each has several jobs |

The main limit is memory. The model only knows the tag just before the current one, and never looks further back.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 18 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest              # needs no data
python download.py            # 19 MB
python -m postag.evaluate     # about 2 minutes
python -m postag.plots
```

```python
from postag.data import read
from postag.model import Tagger

tagger = Tagger().fit(read("train"))
tagger.tag("We need to book a table".split())
# ['PRON', 'VERB', 'PART', 'VERB', 'DET', 'NOUN']
```

One of the tests compares Viterbi with trying every possible tagging, on short sentences.

## The 17 tags

ADJ adjective, ADP preposition, ADV adverb, AUX helper verb, CCONJ *and/or*, DET *the/a*, INTJ *oh*, NOUN noun, NUM number, PART *to/not*, PRON pronoun, PROPN name, PUNCT punctuation, SCONJ *because/if*, SYM symbol, VERB verb, X other

## Credits

- [Universal Dependencies English Web Treebank](https://github.com/UniversalDependencies/UD_English-EWT), CC BY-SA 4.0
- Brants, *TnT: a Statistical Part-of-Speech Tagger* (2000), for guessing new words from their endings
- *Wugs* come from Jean Berko's 1958 study of how children learn language

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. [Build a Search Engine](https://github.com/bhargav0823aus-rgb/build-a-search-engine): inverted index, TF-IDF, BM25
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. **Name That Word Type**: hidden Markov model, Viterbi (you are here)
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
