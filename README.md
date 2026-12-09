# Predicting Bank Customer Churn (Kaggle Playground S4E1)

I built a model that predicts which bank customers are going to close their account, using gradient boosted decision trees on the [Kaggle Playground Series S4E1](https://www.kaggle.com/competitions/playground-series-s4e1) data, and it scored a ROC AUC of 0.886 on Kaggle.

## Overview

My boosted decision tree model scored a ROC AUC of 0.886 on Kaggle, compared with about 0.90 at the top of the leaderboard and 0.75 for a simple baseline that only uses age. The competition gives one row per bank customer (age, country, gender, balance, number of products, whether they're an active member, and a few more) and asks for the probability that each customer leaves the bank. Submissions are scored with the area under the ROC curve. I started by looking at every feature and comparing how it's distributed for customers who left versus customers who stayed, which showed pretty quickly that age, number of products, activity and country matter most. After dropping the ID columns and encoding the categories, I compared a few models: age on its own gets an AUC of 0.75, a logistic regression gets 0.869, and boosted decision trees get 0.887 on my validation sample and 0.889 on a test sample I held out until the end. I retrained the boosted trees on all of the training data and submitted, and Kaggle scored it 0.886, which matches my own estimate. So I'm not that far from the top, considering I barely tuned the model.

## Summary of work done

### Data

- **Type:** one CSV table. Each row is a customer with 10 features plus 3 ID columns. 5 features are numerical (CreditScore, Age, Tenure, Balance, EstimatedSalary) and 5 are categorical (Geography, Gender, NumOfProducts, HasCrCard, IsActiveMember).
- **Target:** `Exited`, 1 = left the bank, 0 = stayed. 130,113 customers stayed (78.8%) and 34,921 left (21.2%), so the classes are imbalanced about 4 to 1.
- **Size:** `train.csv` has 165,034 customers (12 MB) and `test.csv` has 110,023 customers with no answers (8 MB).
- **Split:** I split `train.csv` into 60% training (99,020), 20% validation (33,007) and 20% test (33,007), keeping the churn rate at 21.2% in each. Kaggle's `test.csv` is only used for the final submission.
- The data is synthetic. Kaggle generated it from the original [Bank Customer Churn dataset](https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction), and you can tell in a few places (more on that below).

#### Preprocessing / clean up

The data was already pretty clean: no missing values and no duplicate rows. A few things I did:

- **Dropped `id`, `CustomerId` and `Surname`.** They identify people, they don't describe them. Oddly, there are only 23,221 different CustomerIds for 165,034 rows, so the generator reused IDs and the same ID doesn't even mean the same person.
- **Didn't remove any outliers.** The 1.5 IQR rule flags some low credit scores and older customers, but those are just the tails of the distributions and every value is realistic (credit scores 350 to 850, ages 18 to 92).
- **One-hot encoded `Geography` and `NumOfProducts`.** Number of products looks like a number, but churn doesn't go up or down steadily with it (see below), so treating it as a category made more sense.
- **Added a `ZeroBalance` flag.** 54% of customers have exactly $0 in their account. That isn't an error, but it means Balance is really two things, "has money or not" and "how much".
- **Standardized the numerical features**, only for the logistic regression. Trees don't care about scale.

That leaves 16 inputs for the models.

#### Data visualization

![numerical features](figures/numeric_features_by_class.png)

These are normalized histograms for the two classes, with the same bins. Age is the clearest difference by far: most customers who left are between 40 and 55, while most who stayed are between 28 and 40. Credit score, tenure and salary look basically the same for both groups. The spiky shapes in credit score and salary show up in both classes, so I think they come from how the synthetic data was generated rather than anything real.

![categorical features](figures/categorical_features_by_class.png)

The categories were honestly the most interesting part for me. Number of products has a U shape: only 6% of customers with 2 products leave, 35% with 1 product leave, and about 88% of customers with 3 or 4 products leave. Inactive members leave about twice as often as active ones, customers in Germany leave at 38% versus about 17% in France and Spain, and women leave more often than men. Having a credit card makes almost no difference. Here are the main ones as a table (churn rate = share of customers in that category who left; overall it's 21%):

| Feature | Category | Churn rate |
|---|---|---|
| NumOfProducts | 1 | 34.7% |
| NumOfProducts | 2 | 6.0% |
| NumOfProducts | 3 | 88.3% |
| NumOfProducts | 4 | 87.6% |
| IsActiveMember | no / yes | 29.7% / 12.5% |
| Geography | France / Germany / Spain | 16.5% / 37.9% / 17.2% |
| Gender | Female / Male | 28.0% / 15.9% |
| HasCrCard | no / yes | 22.7% / 20.6% |

All the tables are in `FirstLookAndVisualization.ipynb`.

### Problem formulation

- **Input:** the 16 encoded features. **Output:** the probability that the customer leaves.
- **Metric:** ROC AUC, which is the competition's own metric. It's 0.5 for random guessing and 1 for perfect ranking, and unlike accuracy it isn't fooled by the class imbalance (always guessing "stayed" is already 79% accurate).
- **Models:**
  - A constant guess and the best single feature (age), as baselines, so I'd know what "better than nothing" looks like.
  - Logistic regression, because it's simple and easy to interpret.
  - Gradient boosted trees (`HistGradientBoostingClassifier` in scikit-learn, learning rate 0.05, up to 1000 trees, early stopping after 20 trees with no improvement), because boosted trees are usually the strongest choice for tabular data.
- I tried both models with and without `class_weight="balanced"`, since the classes are about 4 to 1.

### Training

- I used Python and scikit-learn on a regular laptop. All four notebooks run in about 2 minutes total, and each tree model trains in a few seconds.
- Training itself wasn't the hard part. The tricky decisions were in the data: noticing that NumOfProducts isn't a straight-line feature (so I one-hot encoded it), and that more than half the balances are exactly 0 (so I added the ZeroBalance flag).
- Early stopping picked about 140 trees on the 60% training split and about 290 trees when retraining on all the data.
- Class weights didn't change the AUC at all; see the per-class table below for what they do change.

### Performance comparison

| Model | Validation ROC AUC |
|---|---|
| Constant guess | 0.500 |
| Age alone | 0.749 |
| Logistic regression | 0.869 |
| Logistic regression, balanced weights | 0.869 |
| **Boosted trees** | **0.887** |
| Boosted trees, balanced weights | 0.887 |

The boosted trees got 0.889 on my held-out test sample and 0.886 on Kaggle. To check whether small differences mean anything, I retrained on 5 different random splits and got 0.888 ± 0.002, so anything in the third decimal place is basically noise.

![ROC curves](figures/roc_validation.png)

Since the classes are imbalanced, here's how each class does on the validation sample when I turn the probability into a yes/no answer at 0.5:

| Boosted trees | Stayed: precision / recall | Left: precision / recall |
|---|---|---|
| No class weights | 0.89 / 0.95 | 0.75 / 0.55 |
| Balanced class weights | 0.93 / 0.83 | 0.55 / 0.78 |

Without weights the model misses almost half of the customers who leave. With balanced weights it catches 78% of them, but raises more false alarms. Which one is better depends on whether the bank cares more about missing a leaver or about bothering customers who would have stayed.

### Conclusions

Boosted trees beat logistic regression by about 0.02 in AUC. I think the main reason is that trees can pick up patterns that aren't straight lines, like the U shape in number of products, and combinations of features, without me having to build them by hand. Most of the useful information is in just a few features: age, number of products, whether the customer is active, and country. My Kaggle score lined up with my own held-out estimate, which tells me the validation setup was honest. Being about 0.015 below the top of the leaderboard with a mostly default model is a result I'm happy with, and it also showed me that most of the work in a project like this is understanding the data, not picking a fancy model.

### Future work

The first thing I'd try is tuning the trees (depth, learning rate, number of leaves) with cross-validation, because it's cheap and usually gives a small gain. After that I'd try LightGBM, XGBoost or CatBoost, which is what most of the top entries used, and adding the original 10,000-customer churn dataset to the training data, which a lot of people in the competition also did.

## How to reproduce results

1. Install the packages: `pip install -r requirements.txt` (Python 3.10 or newer).
2. Download the data (see below) into `data/`.
3. Run the notebooks top to bottom, in this order: FirstLookAndVisualization, CleaningAndPreparation, Models, Submission. The Submission notebook writes `submission.csv`, which you can upload on the competition page under "Submit Prediction" (late submissions are still accepted).

### Overview of files in repository

- `churnutils.py`: helper functions every notebook uses: column lists, loading the data, the feature table, the normalized comparison histograms, percentage tables, encoding, scaling, and the model settings.
- `FirstLookAndVisualization.ipynb`: first look at the files, feature table, class balance, per-class histograms and tables, single-feature baseline.
- `CleaningAndPreparation.ipynb`: cleaning decisions, encoding, scaling, before and after plots.
- `Models.ipynb`: train/validation/test split, baselines, logistic regression, boosted trees, comparison, stability check.
- `Submission.ipynb`: retrains the final model on all of `train.csv` and writes `submission.csv`.
- `figures/`: the plots used in this README (saved by the FirstLookAndVisualization and Models notebooks).
- `data/`: where the Kaggle files go (not included in the repo).

### Software setup

numpy, pandas, matplotlib, scikit-learn (1.3 or newer) and jupyter, all listed in `requirements.txt`.

### Data

The data isn't in this repository. Go to the [competition's Data tab](https://www.kaggle.com/competitions/playground-series-s4e1/data), click "Join Competition", then "Download All", and unzip `train.csv`, `test.csv` and `sample_submission.csv` into `data/`. Or, if you have the [Kaggle command-line tool](https://github.com/Kaggle/kaggle-api) and an API key:

```
kaggle competitions download -c playground-series-s4e1 -p data
unzip data/playground-series-s4e1.zip -d data
```

### Training

Run `Models.ipynb`. It splits `train.csv` into training, validation and test samples and trains the logistic regression and the boosted trees (with and without class weights). The model settings are in `make_logistic_regression` and `make_boosted_trees` in `churnutils.py`, so you can change them in one place. `Submission.ipynb` retrains the final model on all of `train.csv`.

#### Performance evaluation

Also in `Models.ipynb`: it prints the validation ROC AUC of every model in one table, draws the ROC curves, shows precision and recall for each class, repeats the training on 5 random splits to check stability, and evaluates the chosen model once on the held-out test sample.

## Citations

- Walter Reade and Ashley Chow. Binary Classification with a Bank Churn Dataset. Kaggle, 2024. https://kaggle.com/competitions/playground-series-s4e1
- Original data: Bank Customer Churn Prediction, https://www.kaggle.com/datasets/shubhammeshram579/bank-customer-churn-prediction
- Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2011.
