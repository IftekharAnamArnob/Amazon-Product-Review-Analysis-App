# Amazon Product Review Sentiment Analysis

A machine learning web application that predicts whether an Amazon
product review expresses **Positive** or **Negative** sentiment. The
application is built using **TF-IDF**, **Multinomial Naive Bayes**, and
**Gradio** for an interactive user interface.

------------------------------------------------------------------------

## Features

-   Predicts the sentiment of Amazon product reviews.
-   Text preprocessing including:
    -   Lowercasing
    -   Punctuation removal
    -   Stopword removal
-   TF-IDF vectorization with unigram and bigram features.
-   Multinomial Naive Bayes classifier.
-   Interactive Gradio web interface.
-   Displays both the predicted sentiment and confidence scores.
-   Handles class imbalance using Random Oversampling.

------------------------------------------------------------------------

## Dataset

The model was trained on an Amazon product reviews dataset containing
positive and negative customer reviews.

------------------------------------------------------------------------

## Project Structure

``` text
Amazon Product Review Analysis App/

|── data/
|
|── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
|
|── notebook/
|
|── screenshots/
|
├── app.py
├── requirements.txt
├── README.md

```

------------------------------------------------------------------------

## Installation

### 1. Clone the repository

``` bash
git clone https://github.com/yourusername/amazon-review-sentiment-analysis.git
cd amazon-review-sentiment-analysis
```

### 2. Install dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## Running the Application

``` bash
python app.py
```

After launching, Gradio will generate a local URL similar to:

``` text
http://127.0.0.1:7860
```

Open the URL in your browser.

------------------------------------------------------------------------

## Machine Learning Pipeline

1.  Load and preprocess the review text.
2.  Convert text to lowercase.
3.  Remove punctuation.
4.  Remove English stopwords.
5.  Transform text using TF-IDF.
6.  Predict sentiment using Multinomial Naive Bayes.
7.  Display prediction and confidence scores.

------------------------------------------------------------------------

## Model

-   **Algorithm:** Multinomial Naive Bayes
-   **Feature Extraction:** TF-IDF Vectorizer
-   **Maximum Features:** 10,000
-   **N-grams:** Unigrams and Bigrams (`ngram_range=(1,2)`)

------------------------------------------------------------------------

## Handling Class Imbalance

The original dataset contained considerably more positive reviews than
negative reviews. To reduce prediction bias, **Random Oversampling** was
applied to the training data before model training.

This significantly improved the model's ability to identify negative
reviews.

------------------------------------------------------------------------

## Performance

  Metric            Score
  ---------- ------------
  Accuracy     **90.33%**

### Classification Report

  Class        Precision   Recall   F1-score
  ---------- ----------- -------- ----------
  Negative          0.78     0.83       0.80
  Positive          0.95     0.93       0.94

### Confusion Matrix

|                | Predicted Negative | Predicted Positive |
|----------------|-------------------:|-------------------:|
| **Actual Negative** | **797 (TN)** | **161 (FP)** |
| **Actual Positive** | **226 (FN)** | **2816 (TP)** |

------------------------------------------------------------------------

## Example Reviews

### Positive

> I absolutely love this app. It works perfectly and is very easy to
> use.

### Negative

> Terrible app. It crashes every time I open it.

------------------------------------------------------------------------

## Technologies Used

-   Python
-   Pandas
-   Scikit-learn
-   Imbalanced-learn
-   NLTK
-   Gradio
-   Joblib

------------------------------------------------------------------------

## Future Improvements

-   Support Neutral sentiment.
-   Apply lemmatization or stemming.
-   Experiment with additional machine learning models.
-   Deploy the application online.

------------------------------------------------------------------------

## Author

**Iftekhar Anam**

Software Engineering Student\
Shahjalal University of Science and Technology (SUST)
