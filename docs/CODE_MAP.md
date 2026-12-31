# Code map: Name That Word Type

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
| [`read()`](../src/postag/data.py#L7) | Returns sentences as lists of words with their tags | Used for training, tuning and testing | `main` in evaluate.py, `main` in plots.py |

## model.py

The hidden Markov model, and a simple baseline.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`shape()`](../src/postag/model.py#L15) | Describes how a word looks: capital, digit, hyphen and so on | A useful hint for words never seen before | `Tagger._clues` |
| [`class Tagger`](../src/postag/model.py#L24) | Learns which tags follow each other and which words go with each tag | The main model of this project | `main` in evaluate.py, `main` in plots.py |
| [`.__init__()`](../src/postag/model.py#L25) | Sets how much to trust word endings and rare words | These settings are chosen on the development data | runs when you create one |
| [`.fit()`](../src/postag/model.py#L28) | Counts tags, words and endings in the training sentences | This is all the learning there is | `main` in evaluate.py, `main` in plots.py |
| [`._clues()`](../src/postag/model.py#L50) | Lists what to look at in an unknown word, from vague to exact | Longer endings are more telling, but seen less often | `.fit()`, `.guess_unknown()` |
| [`.guess_unknown()`](../src/postag/model.py#L55) | Guesses the tag of a new word from its shape and ending | 7.5% of the test words are new | `.word_given_tag()` |
| [`.word_given_tag()`](../src/postag/model.py#L65) | Scores how well a word fits each tag | One of the two things that Viterbi combines | `.trellis()` |
| [`.trellis()`](../src/postag/model.py#L79) | Fills in the best score for every tag at every word | The Viterbi algorithm: the heart of the project | `.tag()`, `trellis` in plots.py |
| [`.tag()`](../src/postag/model.py#L98) | Follows the best path back to the start | Returns the finished tags | `main` in evaluate.py, `score` in evaluate.py, `main` in plots.py, `trellis` in plots.py |
| [`class MostCommonTag`](../src/postag/model.py#L110) | Always gives a word its most common tag | The baseline to beat | `main` in evaluate.py, `main` in plots.py |
| [`.fit()`](../src/postag/model.py#L113) | Counts the tags of every word | Nothing else to learn | `main` in evaluate.py, `main` in plots.py |
| [`.tag()`](../src/postag/model.py#L121) | Looks up each word, and calls new words nouns | Has no idea of context | `main` in evaluate.py, `score` in evaluate.py, `main` in plots.py |

## evaluate.py

Chooses the settings and scores both models.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`score()`](../src/postag/evaluate.py#L12) | Counts right answers for all words, known words and new words | Shows where each model is weak | `main` |
| [`main()`](../src/postag/evaluate.py#L26) | Tunes on the development part and scores once on the test part | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the Viterbi table and the results.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`trellis()`](../src/postag/plots.py#L19) | Draws the real table for one sentence, with the best path in blue | Makes the algorithm visible | `main` |
| [`main()`](../src/postag/plots.py#L45) | Trains the tagger and draws both pictures | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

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
