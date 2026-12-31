# Code map: Part-of-Speech Tagging Using a Hidden Markov Model

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [data.py](../src/postag/data.py) | Reads the tagged sentences. | nothing else here |
| [model.py](../src/postag/model.py) | The hidden Markov model, and a simple baseline. | nothing else here |
| [evaluate.py](../src/postag/evaluate.py) | Chooses the settings and scores both models. | [data.py](#datapy), [model.py](#modelpy) |
| [plots.py](../src/postag/plots.py) | Draws the Viterbi table and the results. | [data.py](#datapy), [model.py](#modelpy) |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## data.py

Reads the tagged sentences.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`read()`](../src/postag/data.py#L7) | Returns sentences as lists of words with their tags<br>*Takes* `split` | Used for training, tuning and testing | `main` in evaluate.py, `main` in plots.py |

## model.py

The hidden Markov model, and a simple baseline.

`fit` only counts. It fills three tables: which tag follows which (`follow`), which tags each word had (`words`), and which tags the endings of rare words had (`endings`). Everything else is worked out from these.

`trellis` and `tag` belong together. The first fills in the scores from left to right and remembers, for each tag, where the best path came from. The second starts at the end and follows these notes back to the beginning.

`word_given_tag` turns the question around with Bayes' rule. From the counts we know how often *book* is a noun. The model needs to know how well *book* fits the tag noun, compared with other words.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`shape()`](../src/postag/model.py#L15) | Describes how a word looks: capital, digit, hyphen and so on<br>*Takes* `word` | A useful hint for words never seen before | `Tagger._clues` |
| [`class Tagger`](../src/postag/model.py#L24) | Learns which tags follow each other and which words go with each tag | The main model of this project | `main` in evaluate.py, `main` in plots.py |
| [`.__init__()`](../src/postag/model.py#L25) | Sets how much to trust word endings and rare words<br>*Takes* `extra=0.1`, `longest_ending=4`, `rare=2`, `trust=3.0` | These settings are chosen on the development data | runs when you create one |
| [`.fit()`](../src/postag/model.py#L28) | Counts tags, words and endings in the training sentences<br>*Takes* `sentences` | This is all the learning there is | `main` in evaluate.py, `main` in plots.py |
| [`._clues()`](../src/postag/model.py#L50) | Lists what to look at in an unknown word, from vague to exact<br>*Takes* `word` | Longer endings are more telling, but seen less often | `.fit()`, `.guess_unknown()` |
| [`.guess_unknown()`](../src/postag/model.py#L55) | Guesses the tag of a new word from its shape and ending<br>*Takes* `word` | 7.5% of the test words are new | `.word_given_tag()`, `overrule` in plots.py |
| [`.word_given_tag()`](../src/postag/model.py#L65) | Scores how well a word fits each tag<br>*Takes* `word` | One of the two things that Viterbi combines | `.trellis()` |
| [`.trellis()`](../src/postag/model.py#L79) | Fills in the best score for every tag at every word<br>*Takes* `words` | The Viterbi algorithm: the heart of the project | `.tag()`, `trellis` in plots.py |
| [`.tag()`](../src/postag/model.py#L98) | Follows the best path back to the start<br>*Takes* `words` | Returns the finished tags | `main` in evaluate.py, `score` in evaluate.py, `main` in plots.py, `trellis` in plots.py |
| [`class MostCommonTag`](../src/postag/model.py#L110) | Always gives a word its most common tag | The baseline to beat | `main` in evaluate.py, `main` in plots.py |
| [`.fit()`](../src/postag/model.py#L113) | Counts the tags of every word<br>*Takes* `sentences` | Nothing else to learn | `main` in evaluate.py, `main` in plots.py |
| [`.tag()`](../src/postag/model.py#L121) | Looks up each word, and calls new words nouns<br>*Takes* `words` | Has no idea of context | `main` in evaluate.py, `score` in evaluate.py, `main` in plots.py |

## evaluate.py

Chooses the settings and scores both models.

Three separate parts of the data are used: one for counting, one for choosing the settings, and one for the final score. New words are scored on their own, because that is where the two models differ most.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`score()`](../src/postag/evaluate.py#L12) | Counts right answers for all words, known words and new words<br>*Takes* `tagger`, `sentences`, `known` | Shows where each model is weak | `main` |
| [`main()`](../src/postag/evaluate.py#L26) | Tunes on the development part and scores once on the test part | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the Viterbi table and the results.

It trains the tagger again, which takes only seconds. That way the pictures show the real numbers inside the model and not a sketch.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`trellis()`](../src/postag/plots.py#L19) | Draws the real table for one sentence, with the best path in blue<br>*Takes* `tagger`, `words`, `path` | Makes the algorithm visible | `main` |
| [`follow()`](../src/postag/plots.py#L45) | Draws how often each tag comes after each other tag<br>*Takes* `tagger`, `path`, `top=10` | Shows the grammar that the program found by counting | `main` |
| [`overrule()`](../src/postag/plots.py#L63) | Draws three pieces of evidence for an unknown word side by side<br>*Takes* `tagger`, `word`, `before`, `after`, `path`, `tags` | Shows how the sentence can overrule the ending of a word | `main` |
| [`main()`](../src/postag/plots.py#L87) | Trains the tagger and draws all pictures | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L14) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_postag.py](../tests/test_postag.py)**

- Viterbi finds the best of all possible taggings
- Context changes the answer
- Probabilities add up to one
- New words use their endings
- Shape
- Empty
