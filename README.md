# Airline Reviews NLP: Sentiment and Complaint Topics

Can we tell if a traveller recommends an airline just from what they wrote? And what do unhappy travellers complain about?
This project applies NLP to **41,361 airline reviews** from Skytrax (airlinequality.com, 2002 to 2015, 362 airlines),
with a focus on Canadian airlines.

**Tools:** Python, scikit-learn (TF-IDF, Logistic Regression, Linear SVM, Naive Bayes, NMF), Hugging Face Transformers (DistilBERT), pandas, matplotlib

📓 **[Open the notebook](airline_reviews_nlp.ipynb)**

## Results

### 1. Sentiment model

Target: does the traveller recommend the airline (yes / no)? Only the review text is used, not the star ratings.
Three models were compared with 5-fold cross-validation on the training set (80%), then the best one was tuned with GridSearchCV
and evaluated once on the test set (20%, 8,273 reviews).

| Model | CV accuracy | CV F1 |
|-------|-------------|-------|
| **TF-IDF + Logistic Regression** | **0.880** | **0.889** |
| TF-IDF + Linear SVM | 0.878 | 0.887 |
| TF-IDF + Naive Bayes | 0.848 | 0.865 |

**Test set (tuned logistic regression, word 1-2 grams, C = 4):** accuracy **88.4%**, F1 **0.891**, ROC AUC **0.946**.

I also tested a pretrained **DistilBERT** sentiment model (trained on movie reviews, not on airline reviews) on 1,000 test reviews:

| Model | Accuracy | F1 |
|-------|----------|-----|
| TF-IDF + Logistic Regression (trained on airline reviews) | **88.7%** | **0.896** |
| DistilBERT SST-2 (pretrained only) | 81.3% | 0.808 |

A simple model trained on the right data beats a bigger pretrained model that never saw airline reviews.

![Top words](assets/top_words.png)

The strongest negative words are about the experience (*worst, poor, uncomfortable, rude, told, hours, cancelled*),
and the strongest positive ones are *smooth, pleasant, best, definitely fly*.

### 2. What do unhappy travellers complain about?

NMF topic modelling on the 19,281 negative reviews (airline names removed) finds 7 clear topics:

![Complaint topics](assets/complaint_topics.png)

Food, entertainment and service is the most common main topic (25%), followed by seat comfort and legroom (16%)
and cancellations and rebooking (15%).

### 3. Canadian airlines

| Airline | Reviews | Recommended | Avg overall rating (/10) |
|---------|---------|-------------|--------------------------|
| Porter Airlines | 113 | 52.2% | 6.6 |
| WestJet | 72 | 40.3% | 5.8 |
| Air Canada | 491 | 39.9% | 4.7 |
| Air Canada Rouge | 714 | 13.6% | 2.5 |

![Canadian airlines topics](assets/canada_topics.png)

- **Air Canada Rouge:** 55% of negative reviews are mainly about **seat comfort and legroom**.
- **Porter:** the problem is reliability, with **cancellations (46%)** and **delays (30%)**, not the cabin.
- **Air Canada and WestJet:** complaints are more spread out, with food and service and seats at the top.

Porter and WestJet have few negative reviews (under 60 each), so their percentages are less reliable.

## Method

1. **Cleaning:** remove invalid dates and duplicate texts, readable airline names.
2. **Features:** TF-IDF on words and word pairs (bigrams), English stop words removed, sublinear term frequency.
3. **Models:** Naive Bayes, Logistic Regression and Linear SVM compared with stratified 5-fold cross-validation, then GridSearchCV on C and n-gram range.
4. **Evaluation:** accuracy, F1, ROC AUC and confusion matrix on a test set never used for tuning.
5. **Explainability:** logistic regression weights show which words drive the prediction.
6. **Topics:** NMF with 7 topics on TF-IDF of negative reviews, topics named from their top words.

## Limitations

- Reviews stop in 2015, so they do not describe the airlines today.
- People who write reviews are not a random sample of passengers (unhappy travellers write more often).
- Some airline names still appear in the top words (for example a defunct airline with very bad reviews), so the model partly learns which airline is reviewed.
- The topic of a review is its strongest topic only. Many reviews talk about several problems.

## Data

[Skytrax User Reviews Dataset](https://github.com/quankiquanki/skytrax-reviews-dataset), collected from airlinequality.com in August 2015.
The license of the original reviews is not specified, so **the review texts are not stored in this repository**.
The notebook downloads them when it runs.

## How to run

~~~bash
pip install -r requirements.txt
jupyter notebook airline_reviews_nlp.ipynb
~~~

The DistilBERT comparison takes about 20 minutes on CPU (a few seconds on a GPU, for example in Google Colab).

## Author

**Jospin Ngouadjio** - [GitHub](https://github.com/tingouadjiojospin-bit) · [LinkedIn](https://www.linkedin.com/in/jospin-ngouadjio-06255618a)
