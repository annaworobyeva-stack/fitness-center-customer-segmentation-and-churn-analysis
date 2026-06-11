# Fitness Center Customer Segmentation: Churn Analysis and Prediction

## Project Overview
This project analyzes customer churn for a fitness center and builds an end-to-end analytics workflow: exploratory data analysis, churn prediction, customer segmentation, and retention recommendations.

The goal is to identify churn-related behavior patterns and translate them into practical actions for customer retention.

## Main Goals
- Assess data quality and prepare the dataset for analysis.
- Explore churn patterns across customer, contract, and attendance features.
- Train and compare machine learning models for churn prediction.
- Segment customers using clustering and interpret the resulting profiles.
- Develop targeted retention recommendations for high-risk segments.

## Dataset
The dataset contains **4,000 customer records** and **14 features**.

| Feature | Description |
|---|---|
| `gender` | Customer gender |
| `Near_Location` | Whether the customer lives or works near the fitness center |
| `Partner` | Whether the customer is an employee of a partner company |
| `Promo_friends` | Whether the customer joined through the "bring a friend" promotion |
| `Phone` | Whether the customer provided a phone number |
| `Age` | Customer age |
| `Lifetime` | Number of months since the customer's first visit |
| `Contract_period` | Current membership length: 1, 6, or 12 months |
| `Month_to_end_contract` | Months remaining until the current contract expires |
| `Group_visits` | Whether the customer attends group classes |
| `Avg_class_frequency_total` | Average weekly attendance over the full customer lifetime |
| `Avg_class_frequency_current_month` | Average weekly attendance during the previous month |
| `Avg_additional_charges_total` | Total revenue from additional fitness center services |
| `Churn` | Churn flag for the current month |

## Methodology
The analysis is implemented in a Jupyter Notebook and follows a standard data analytics workflow:

1. **Data preparation**
   - Load the dataset
   - Check data types, missing values, and duplicates
   - Convert binary features to integer type
   - Apply IQR-based filtering for selected numerical outliers

2. **Exploratory Data Analysis**
   - Analyze descriptive statistics
   - Compare churned and retained customers
   - Visualize feature distributions and boxplots
   - Build a Pearson correlation matrix

3. **Churn prediction**
   - Use a stratified train-test split
   - Standardize numerical features
   - Train Logistic Regression and Random Forest models
   - Compare models using Accuracy, Precision, Recall, F1-score, and ROC-AUC

4. **Customer segmentation**
   - Exclude target leakage features from clustering
   - Transform attendance frequency into an engagement-change feature
   - Use KMeans clustering
   - Select the number of clusters using the elbow method, silhouette score, and business interpretability

5. **Retention recommendations**
   - Interpret customer profiles
   - Identify priority churn-risk segments
   - Propose targeted retention actions

## Key Findings

### Churn-related patterns
Customers with higher churn risk tend to have:
- shorter customer lifetime;
- shorter membership contracts;
- lower attendance frequency;
- lower spending on additional services;
- no partner-company status;
- no referral-based acquisition;
- no group-class participation.

Customers who stay longer are more likely to have longer contracts, higher attendance, group-class engagement, and stronger partner/referral signals.

### Model comparison
Logistic Regression performed better for the retention use case because it achieved higher Recall and F1-score.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.913 | 0.864 | 0.818 | 0.840 | 0.970 |
| Random Forest | 0.902 | 0.866 | 0.770 | 0.815 | 0.969 |

For churn prevention, **Recall** is especially important: missing a customer who is likely to churn is usually more costly than contacting a loyal customer by mistake.

### Customer segments
The clustering step identified five customer profiles:

| Segment | Churn rate | Main characteristic |
|---|---:|---|
| Critical early churn risk | ~99.8% | Short lifetime, low attendance, short contracts |
| Remote customers | ~36% | Customers who live or work far from the club |
| Moderate-risk low engagement | ~18% | Nearby customers, no group classes, low referral share |
| Loyal group-class participants | ~9% | Stable attendance and group-class participation |
| Loyal partner/referral customers | ~7% | Partner and referral signals, longer contracts |

The highest-risk segment contributes more than half of total churn and should be the first priority for retention actions.

## Business Recommendations

### Priority 1: Critical early churn risk
Goal: activate customers before the end of the first month.

- Trigger an onboarding intervention after the first 7-10 days if attendance remains low.
- Offer a free group-class trial or personal trainer check-in during the first two weeks.
- Send a personalized renewal or upgrade offer before the first month ends.
- Monitor attendance drop-off weekly rather than waiting until contract expiration.

### Priority 2: Remote customers
Goal: reduce the location-convenience barrier.

- Offer online classes as a complement to in-person visits.
- Emphasize convenient morning and evening time slots.
- Provide incentives for longer memberships.

### Priority 3: Moderate-risk low-engagement customers
Goal: increase social and behavioral engagement.

- Promote beginner-friendly group classes.
- Use referral incentives to create a social anchor inside the club.
- Send targeted messages around attendance consistency and small weekly goals.

## Tech Stack
- Python
- pandas, numpy
- matplotlib, seaborn, plotly
- scikit-learn
- scipy
- Jupyter Notebook

## Repository Structure
```text
.
|-- gym_churn_en.ipynb   # main notebook in English
|-- gym_churn.csv        # dataset
|-- README.md
```

## How to Run Locally
1. Clone the repository:
```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -U pip
pip install pandas numpy matplotlib seaborn plotly scikit-learn scipy jupyter
```

4. Launch Jupyter Notebook:
```bash
jupyter notebook
```

5. Open and run:
```text
gym_churn_en.ipynb
```

## Notes and Limitations
- This project uses observational data, so relationships should not be interpreted as proven causal effects.
- IQR-based outlier filtering should be validated in a real business setting because high lifetime, high attendance, or high additional spending may represent valuable customer behavior rather than noise.
- Cluster labels may change after rerunning KMeans. Business interpretation should always rely on the cluster profile table, not on the numeric cluster ID alone.
- A next step could be threshold tuning for the churn model to optimize Recall based on the cost of false negatives and false positives.

## Author
**Anna Vorobeva**

If you have questions or suggestions, feel free to open an issue or contact me via GitHub or LinkedIn.
