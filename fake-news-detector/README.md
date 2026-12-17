# Fake News Detector

A fake news classifier built with scikit-learn only: TF-IDF text features and classic machine learning models. It runs fully offline, with no API calls.

The project has two parts:

- `fake_news_detector.py` trains a logistic regression model, checks it with 5-fold cross-validation and a held-out test set, and classifies new text.
- `compare_models.py` trains seven model types on the same data and compares accuracy, mistakes and speed.

**Headline results** on 7,819 held-out articles from the ISOT dataset:

- Logistic regression: 98.9% accuracy (86 mistakes).
- Best model in the comparison: Linear SVM at 99.1% accuracy (70 mistakes).
- Slowest model: Random Forest, about 33 times slower to train than Linear SVM.

These scores are high partly because of how the dataset was collected. Read [Limitations](#limitations) before trusting them.

## Setup

```
pip install -r requirements.txt
```

### Dataset

The data is the ISOT "Fake and Real News" dataset (available on Kaggle), which comes as two files, `Fake.csv` and `True.csv`. The files are too large for GitHub, so they are not in this repository. Download them and place them like this:

```
fake-news-detector/
├── Fake/Fake.csv
├── True/True.csv
├── fake_news_detector.py
└── compare_models.py
```

After removing duplicates and near-empty rows, the scripts use 39,092 articles: 21,192 real and 17,900 fake.

## Usage

Train the logistic regression detector:

```
python3 fake_news_detector.py train --fake Fake/Fake.csv --true True/True.csv
```

Classify new text with the saved model:

```
python3 fake_news_detector.py predict "Some headline or article text"
python3 fake_news_detector.py predict --file article.txt
```

Compare all seven models:

```
python3 compare_models.py --fake Fake/Fake.csv --true True/True.csv
```

Both scripts also accept a single CSV with a text column and a label column:

```
python3 fake_news_detector.py train --data news.csv --text-col text --label-col label
```

## How it works

1. **Cleaning.** Article title and body are joined. The opening Reuters dateline (for example `WASHINGTON (Reuters) -`) and URLs are removed.
2. **Features.** Text is converted to TF-IDF scores over single words and word pairs, up to 200,000 features.
3. **Split.** 80% of articles (31,273) are used for training and 20% (7,819) are held out for testing. The split keeps the fake/real ratio the same in both parts.
4. **Model.** The model is trained on the 80% and scored on the 20% it has never seen.

## Logistic regression results

Full output: [`results/logistic_regression_output.txt`](results/logistic_regression_output.txt)

| | Precision | Recall | F1 | Articles |
| --- | --- | --- | --- | --- |
| Fake | 0.992 | 0.984 | 0.988 | 3,580 |
| Real | 0.987 | 0.993 | 0.990 | 4,239 |
| **Overall accuracy** | | | **0.989** | 7,819 |

Mistakes: 56 fake articles called real, and 30 real articles called fake.

The words that push the model hardest toward each label:

- **Fake:** video, read, image, featured image, just, gop, obama, president trump, watch, getty, breaking
- **Real:** said, reuters, president donald, wednesday, tuesday, thursday, friday, republican, minister, spokesman

## 5-fold cross-validation vs a single train/test split

Cross-validation does not produce a different or better model. It is a second way of **measuring** the same logistic regression, so the comparison below is between two evaluation methods, not two models.

| | Single train/test split | 5-fold cross-validation |
| --- | --- | --- |
| How it works | Train once on 80%, test once on the other 20% | Cut the training data into 5 parts; train on 4 and test on the 5th, rotating so each part is the test part once |
| Models trained | 1 | 5 (all discarded afterwards) |
| Articles used for scoring | 7,819 | All 31,273 training articles, each scored exactly once |
| Macro-F1 | 0.989 | 0.988 ± 0.001 |
| Tells you the spread? | No, one number only | Yes, the variation across the 5 folds |
| Cost | 1 training run | 5 training runs |

What this shows:

- **The two methods agree.** The single-split score (0.989) sits within the cross-validation spread (0.988 ± 0.001), so the test result is not a lucky split.
- **The score is stable.** A spread of 0.001 means the model performs almost identically whichever part of the data it is tested on.
- **Cross-validation is slightly lower, as expected.** Each fold trains on four-fifths of the training data (about 25,000 articles) instead of all 31,273, so each fold's model has a little less to learn from.
- **The saved model is not one of the five.** After cross-validation, one final model is trained on the full 80% training split. That is the model saved to `fake_news_model.joblib` and used by `predict`.

In short: the single split gives one honest number on unseen data, and cross-validation adds confidence that the number would hold on a different split.

## Model comparison

Full table: [`results/model_comparison.csv`](results/model_comparison.csv)

All models use the same split and the same TF-IDF features. Each was trained and tested once (no cross-validation in this script).

| Model | Accuracy (%) | Macro-F1 | Total mistakes | Fake called real | Real called fake | Training time (s) | Prediction time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linear SVM | 99.10 | 0.9910 | 70 | 51 | 19 | 0.28 | 0.0027 |
| SGD (linear) | 98.85 | 0.9884 | 90 | 67 | 23 | 0.15 | 0.0022 |
| Logistic Regression | 98.80 | 0.9879 | 94 | 66 | 28 | 0.36 | 0.0025 |
| Random Forest | 97.66 | 0.9764 | 183 | 136 | 47 | 9.22 | 0.2637 |
| Naive Bayes | 95.95 | 0.9592 | 317 | 137 | 180 | 0.04 | 0.0078 |
| Decision Tree | 95.24 | 0.9520 | 372 | 221 | 151 | 8.70 | 0.0063 |
| Baseline (always majority) | 54.21 | 0.3516 | 3,580 | 3,580 | 0 | 0.01 | 0.0004 |

Prediction time is for all 7,819 test articles. Timings are single runs on a MacBook Air and exclude building the TF-IDF features.

Logistic regression makes 94 mistakes here but 86 in `fake_news_detector.py`. The detector weights the two classes equally (`class_weight="balanced"`); the comparison script does not.

### Findings

- **Linear models win.** Linear SVM, SGD and logistic regression are within 0.31 percentage points of each other. TF-IDF text is a long, mostly empty list of word scores, and a linear model can add up weak evidence from thousands of words at once.
- **Random Forest has the highest latency.** It took 9.22 s to train and 0.26 s to predict, about 33 times and 98 times longer than Linear SVM, and was less accurate.
- **Naive Bayes is the fastest to train (0.04 s) but raises the most false alarms.** It called 180 real articles fake. It treats every word as independent evidence, so related words get counted more than once.
- **A single decision tree is the weakest model.** It judges each article on at most 20 words (its depth limit) and cannot combine many small signals. Averaging 200 trees in the Random Forest cut its mistakes from 372 to 183.
- **Accuracy did not cost speed.** The three most accurate models were also among the fastest.

### Strengths and weaknesses

| Model | Strengths | Weaknesses |
| --- | --- | --- |
| Linear SVM | Highest accuracy; fewest mistakes of both kinds; fast | Gives a score, not a probability |
| SGD (linear) | Fastest linear model; can learn in batches for very large data | Result depends on the random order of the data; needs tuning |
| Logistic Regression | Gives a probability; word weights are easy to read | Slightly behind Linear SVM |
| Random Forest | Few false alarms; can use word combinations | Slowest to train and predict; hard to explain |
| Naive Bayes | Fastest to train; very simple | Most false alarms; overconfident probabilities |
| Decision Tree | Can be drawn and followed by a person | Lowest accuracy; slow to train for its result |

## Limitations

- **The model detects style, not truth.** It learns which words are typical of each class in this dataset. It cannot check facts.
- **The dataset has giveaways.** Every real article comes from Reuters, and the fake articles carry website leftovers such as image credits. The top words above show the models rely on these, so the scores overstate performance on news from other sources.
- **The test set comes from the same sources as the training set.** No model here has been tested on a different dataset.
- **The model comparison uses one split and mostly default settings.** The small gaps between the three linear models are not confirmed, and no model was tuned.

## Possible next steps

1. Test every model on a different dataset to measure performance outside ISOT.
2. Remove the giveaway words and retrain to see what accuracy survives.
3. Add 5-fold cross-validation to `compare_models.py` so every model gets a mean and a spread.
4. Tune each model's main settings.

## Project structure

```
fake-news-detector/
├── README.md
├── requirements.txt
├── .gitignore
├── fake_news_detector.py        # logistic regression + 5-fold cross-validation + predict
├── compare_models.py            # seven-model comparison
└── results/
    ├── logistic_regression_output.txt
    └── model_comparison.csv
```
