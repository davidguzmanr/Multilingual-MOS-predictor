# Multilingual MOS Predictor

Automatic MOS prediction for text-to-speech in low- and mid-resource languages. Open MOS predictors
(UTMOS22, UTMOSv2, SSL-MOS) are trained on English listening tests and transfer poorly. Off the shelf,
UTMOS22 reaches an utterance-level SRCC of about 0.22 on the data below, against 0.88 on its English
benchmark. The goal is a predictor that also works on languages it never saw in training.

## Data

Training data: [multilingual-tts/open-bible-tts-mos](https://huggingface.co/datasets/multilingual-tts/open-bible-tts-mos)
(private), the human ratings collected for
[OpenBibleTTS](https://arxiv.org/abs/2606.09553).

- 10 languages: Haitian Creole, Hausa, Hindi, Oromo, Shona, Swahili, Telugu, Turkish, Vietnamese, Yoruba
- 6 systems: natural recordings, EveryVoice, VITS, F5, OmniVoice, Gemini
- 3 text domains: Open Bible, FLEURS, BOUQuET
- 3,380 clips, 10,140 ratings: 3 native-speaker raters per language, each rating every clip of their language
- one 1-5 score per rating, covering both naturalness and intelligibility

A second corpus is being collected for 14 languages: Japanese, Korean, Hindi, Vietnamese, Indonesian, Yoruba,
Swahili, Hausa, Haitian Creole, French, Spanish, German, Arabic and Turkish. It has about 300 clips per language,
8-9 systems and 5 raters per clip, with separate **naturalness** and **intelligibility** scores. The audio is on
[davidguzmanr/multilingual-mos-listening-test](https://huggingface.co/datasets/davidguzmanr/multilingual-mos-listening-test);
the ratings will be added as they come in.

## Evaluation

The test of generalization is held-out languages: train on some languages, test on one or two that were
never seen in training.

- **Metric:** utterance-level SRCC, computed per language and then averaged. Most languages have too few
  systems for a meaningful system-level correlation. LCC and MSE are reported alongside.
- **Hold-outs are by language across all datasets.** A held-out language is removed from every training
  corpus it appears in.
- **Leave-one-language-out** over all languages, alongside a fixed pair of test languages, since a single
  language of ~300 clips gives a noisy estimate.
- **Raters differ per language,** so a language's average score partly reflects its raters. Per-language
  SRCC is unaffected by this offset.

## Model

The starting point is the UTMOS22 strong learner
([Saeki et al., 2022](https://arxiv.org/abs/2204.02152)), adapted for multiple languages:

- a self-supervised speech encoder followed by a BLSTM and a frame-level score head, averaged over the clip
- a data-domain embedding (one per corpus, and later per rating question) and a listener embedding
  (one per rater); inference uses a mean listener
- a loss that combines clipped MSE with a pairwise contrastive (ranking) term
- the English wav2vec 2.0 encoder replaced with a multilingual one; the English phoneme encoder is left
  out at first