DATA 201 Final Project: Predicting Online Shopper Purchasing Intention

• Author: Arinze Ugbah
• Course: DATA 201 — Models in Practice
• Date: December 17, 2026
• Notebook File: Arinze_Final_Project_Data_201.ipynb
• Dataset File: online_shoppers_intention_uci.csv

Prediction Question

Can we predict whether an online store visitor will complete a purchase (Revenue = True) during a browsing session using pre-checkout clickstream and analytics metrics?

Dataset Source & Description

• Original Source: UCI Machine Learning Repository — Online Shoppers Purchasing Intention Dataset (ID 468)
• Size & Structure: 12,330 browsing sessions (rows) and 18 columns (17 predictors + 1 binary target Revenue), with 0 missing values.
• Data Cleaning: No rows or columns were removed because all 17 predictors capture pre-checkout session behavior without duplicates or post-outcome leakage. The boolean Weekend feature was converted to integer (0/1) for clean preprocessing, and the target Revenue was encoded as 1 (True, positive class) and 0 (False).
• Class Distribution: Imbalanced — 10,422 non-purchase sessions (False, 84.53%) and 1,908 completed purchases (True, 15.47%).
• Leakage-Free Data Split: Fixed 60% training (7,398 rows) / 20% validation (2,466 rows) / 20% untouched test (2,466 rows) stratified split (random_state=0). OneHotEncoder (and StandardScaler for Logistic Regression) were fit exclusively on the training set before transforming validation and test splits.

Chosen Model Path & Tuning

• Model Path: Path C — Random Forest Classifier (RandomForestClassifier(random_state=0))
• Tuning Metric: Recall on the positive class (Revenue = True / 1), selected prior to fitting because the 84.53% non-purchase majority makes accuracy misleading alone, and missing a genuine buyer (false negative) is costlier than showing a low-cost checkout prompt (false positive).
• Hyperparameter Investigations (Selected on Validation Data):
	1. n_estimators tested across [50, 100, 200, 400] (with max_depth=None fixed) \(\rightarrow \) selected n_estimators=200.
	2. max_depth tested across [3, 6, 12, None] (with n_estimators=200 fixed) \(\rightarrow \) selected max_depth=None.

Main Finding

On the untouched 20% test set (2,466 sessions), the tuned Random Forest model outperformed the Logistic Regression baseline, achieving 90.06% test accuracy and 54.97% test recall (versus 88.73% accuracy and 37.96% recall for Logistic Regression). Random Forest correctly identified 210 of 382 actual purchases (catching 65 more buyers than the baseline, with 2,011 true negatives, 73 false positives, and 172 false negatives). Feature importance analysis showed that PageValues (~0.352), ProductRelated_Duration (~0.089), and ExitRates (~0.086) contributed most strongly to the model's predictions.

Final Untouched Test Set Comparison


Model	Final Settings	Test Accuracy	Test Recall (Positive = Purchase)
Logistic Regression (Baseline)
	Default (StandardScaler + One-Hot Encoding)	0.8873	0.3796
Random Forest (Chosen)
	n_estimators=200, max_depth=None	0.9006	0.5497
