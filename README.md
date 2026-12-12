# Network Intrusion Detection

This is my project for NETW504 (stochastic processes). It looks at network connection records and tries to tell normal traffic from attacks using statistics, and then with Naive Bayes classifiers.

The data comes from a simulated US Air Force LAN with many kinds of intrusions. It uses the KDD Cup 99 feature set: duration, protocol, service, flag, bytes sent and so on, plus a `class` column that marks each record as `normal` or `anomaly`.

## Milestones

**Milestone 1: exploring the data** (`Milestone_1.py`)
- Lists the fields, data types, missing values and categories
- Gives the min, max, mean, variance and quartile stats for each numeric column
- Plots PDFs/PMFs and CDFs, and PDFs/PMFs conditioned on the traffic being normal or an attack

**Milestone 2: a statistical detector** (`Milestone_2.py`)
- Finds how strongly each feature correlates with the attack label
- Flags a record as an attack using a weighted z-score with a threshold. 0.5 gave the best accuracy and recall.
- Fits several distributions to each feature and keeps the one with the lowest MSE
- Plots conditional PDFs and PMFs

**Milestone 3: Naive Bayes** (`Milestone_3.py`)
- A Naive Bayes classifier written by hand, using the best-fit distributions from Milestone 2
- Compared against scikit-learn's Gaussian, Multinomial and Bernoulli Naive Bayes, scored on accuracy, precision and recall

**Extra** (`PCA_Extra.py`)
- Runs the same three scikit-learn models after scaling and PCA. It prints confusion matrices and plots ROC curves.

## Running it

You need Python 3 and these packages:

```
pip install pandas numpy matplotlib seaborn scipy scikit-learn
```

Run each script from the repo folder so it can find `Train_data.csv`:

```
python Milestone_1.py
python Milestone_2.py
python Milestone_3.py
python PCA_Extra.py
```

Many of the steps in Milestones 1 and 2 are commented out at the bottom of each section. Uncomment the ones you want to run, because running them all at once makes a lot of plots.

## Files

- `Train_data.csv`, `Test_data.csv`: the dataset
- `Project_Description.docx`: the project brief
- `Milestone_1_Description.pdf`, `Milestone_2_3_Description.pdf`: the milestone briefs
- `Milestone_3_Report.pdf`: our Milestone 3 report (Naive Bayes and PCA)
