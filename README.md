# Part-of-Speech Tagging Using a Hidden Markov Model

Is *book* a noun or a verb? It depends. In *read the book* it is a noun. In *book a table* it is a verb. You work it out from the words around it, and so does this program.

It is a **part-of-speech tagger**, built from scratch in plain Python with a hidden Markov model and the Viterbi algorithm.

## Where this is used

Knowing the type of each word is rarely the goal. It is a step on the way to something else:

- **Reading aloud.** *I read it yesterday* and *I will read it* are spelled the same and sound different. *Record* is stressed on the first part as a noun, and on the second as a verb.
- **Checking grammar.** "A verb is missing here" is only possible if the program knows which words are verbs.
- **Finding the structure of a sentence.** Most programs that work out who did what to whom look at the word types first.
- **Studying language.** Researchers count how often people use adjectives, and how that changes over the years.

**A little history.** The mathematics behind hidden Markov models comes from the 1960s. Andrew Viterbi published his algorithm in 1967, and it had nothing to do with language. It was made to repair radio messages that arrive with errors, and mobile phones and space probes have used it for that. In the 1980s, researchers noticed that finding the tags behind a row of words is the same kind of problem.

### The words used on this page

| Term | Meaning |
|---|---|
| Tag | the label for a word type, such as NOUN or VERB. All 17 are listed at the end |
| Hidden | the tags are "hidden" because we only see the words |
| Markov model | a model in which each step depends only on the one before it |
| Path | one complete row of tags for the sentence |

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

**Where do the numbers come from?** 17% of all words in the training text are nouns. *Book* was a noun 22 times out of 31, which is 71%. That is 71 / 17 = **4.17** times as often as an average word. For verbs it is 29% against 11%, which gives **2.63**.

The other column is read from the table of tags that follow each other. This is that table, for the most common tags:

![Which tag follows which](results/follow.png)

Read it row by row. After a determiner such as *the* or *a*, a noun comes 59% of the time and an adjective 23%. After an adjective, it is a noun in 52% of the cases. Much of what we call grammar is visible here, and the program found it only by counting.

## Finding the best row of tags

With 17 possible tags, a six-word sentence has 17⁶ = **24 million** possible taggings. The Viterbi algorithm finds the best one without trying them all. The trick: the best way to reach a word must build on the best way to reach the word before it, so everything else can be forgotten.

This is the real table from the trained model. Each circle shows how good the best path to that tag is, compared with the best tag for that word. The blue line is the answer.

![The Viterbi table](images/viterbi.png)

Look at *to*: when the program reaches it, two tags still look possible (1.00 and 0.51). It keeps both, and the next word settles it.

**What happens at *book*?** The word before it, *to*, could be two things. In *to school* it is a preposition (ADP), and in *to swim* it is a particle (PART). At *book*, the program asks for the best way to reach each tag:

| Tag for *book* | Best tag for *to* | How good is the whole path? |
|---|---|---|
| VERB | PART, as in *to swim* | 1.00 |
| NOUN | ADP, as in *to school* | 0.19 |

So it does not decide about *to* first and about *book* later. Each answer brings its own explanation of the past, and the better pair wins.

**How much work is saved?** For each word, the program compares 17 × 17 = 289 pairs of tags. For six words that is fewer than 2,000 steps in place of 24 million.

## How the code works

[model.py](src/postag/model.py) is about 130 lines. This is the heart of it:

```python
for t in self.tags:
    score, prev = max((best[-1][p] + self._log_follow[p][t], p) for p in self.tags)
    now[t], came[t] = score + emit[t], prev
```

For each tag, find the best previous tag and remember where you came from. At the end, follow the arrows back to the start.

**Why does the code add logarithms?** The chance of a whole path is a long product of small numbers. After a few hundred factors, it would be too small for the computer to store. Adding logarithms gives the same winner and avoids the problem.

### What about words it has never seen?

7.5% of the words in the test are new. The tagger looks at their endings and shape, learned from rare words in the training text:

> She **blorked** the **glimmy** **wugs**

| Made-up word | From its ending alone | In the sentence |
|---|---|---|
| blorked | verb (95%) | VERB ✓ |
| glimmy | noun (69%), adjective (20%) | ADJ ✓ |
| wugs | noun (94%) | NOUN ✓ |

*Glimmy* is the interesting one. Its ending points to a noun, but between *the* and another noun, an adjective makes more sense. The two clues work together.

**How the guess for *glimmy* is made.** The program starts with what it knows about words in small letters, and then looks at longer and longer endings. Each of them corrects the guess a little:

| Clue | Seen in rare training words | Noun | Adjective |
|---|---|---|---|
| small letters | 24,661 times | 51% | 15% |
| ...y | 2,104 | 39% | 15% |
| ...my | 29 | 76% | 14% |
| ...mmy | 6 | 59% | 27% |
| ...immy | 1 | 69% | 20% |

A long ending says more, but it has been seen less often. So every step keeps part of the guess before it, and one single word can never decide everything.

The endings are learned from rare words only. New words behave like rare words. Very common words such as *the*, *is* and *was* have endings of their own, and would only confuse things.

**How the sentence overrules the ending.** So far, *glimmy* looks like a noun. But the tagger also looks at its neighbours, and multiplies three pieces of evidence for each tag:

![Three pieces of evidence for one unknown word](images/overrule.png)

1. **The ending.** It is 4.06 times as common among nouns as among all words together, and 3.14 times as common among adjectives. A small advantage for the noun.
2. **The word before.** After a determiner such as *the*, a noun comes in 59.4% of the cases and an adjective in 23.4%. Again the noun is ahead.
3. **The word after.** *Wugs* is clearly a noun. Only 12.4% of nouns are followed by another noun, but 51.8% of adjectives are.

Noun: 4.06 × 0.594 × 0.124 = **0.30**. Adjective: 3.14 × 0.234 × 0.518 = **0.38**. Two of the three clues were against the adjective, and it still wins, because the third one is so strong.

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

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 20 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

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

## Questions you might ask

**Why not simply ask a large language model?** You could, and it would make fewer mistakes, because it reads the whole sentence. This tagger learns in seconds on an ordinary processor, needs no internet, and every decision can be traced back to two small tables.

**Why does it only look at one tag before?** With two, the table would grow from 17 × 17 to 17 × 17 × 17 entries, and many of them would never be seen in training. It would help a little, and it would need the same tricks for unseen cases that language models need.

**How were the settings chosen?** I tried 18 combinations on the development sentences, for example how long the endings may be. The test sentences were used once, at the end.

**What would come next?** A model with links between tags *and* free clues about each word, such as "the word before it is *my*". That is called a conditional random field.

## The 17 tags

ADJ adjective, ADP preposition, ADV adverb, AUX helper verb, CCONJ *and/or*, DET *the/a*, INTJ *oh*, NOUN noun, NUM number, PART *to/not*, PRON pronoun, PROPN name, PUNCT punctuation, SCONJ *because/if*, SYM symbol, VERB verb, X other

## Credits

- [Universal Dependencies English Web Treebank](https://github.com/UniversalDependencies/UD_English-EWT), CC BY-SA 4.0
- Brants, *TnT: a Statistical Part-of-Speech Tagger* (2000), for guessing new words from their endings
- *Wugs* come from Jean Berko's 1958 study of how children learn language
