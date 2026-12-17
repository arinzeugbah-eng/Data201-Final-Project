# Data201-Final-Project

Predicting Online Shopper Purchasing Intention


Prediction Question

Can we predict whether an online store visitor will complete a purchase (Revenue = True) during a browsing session using pre-checkout clickstream and analytics metrics?

Dataset Source & Description

• Source: UCI Machine Learning Repository — Online Shoppers Purchasing Intention Dataset (ID 468)
• Size & Structure: 12,330 browsing sessions (rows) and 18 columns (17 predictors + 1 binary target Revenue), with 0 missing values. No rows or columns were removed.
• Class Distribution: Imbalanced — 10,422 non-purchase sessions (False, 84.53%) and 1,908 completed purchases (True, 15.47%).
• Data Split (No Leakage): Fixed 60% training (7,398 rows) / 20% validation (2,466 rows) / 20% untouched test (2,466 rows) stratified split (random_state=0). Categorical encoding and feature scaling (for Logistic Regression) were fit exclusively on the training split.

Chosen Model Path

• Path C: Random Forest Classifier (RandomForestClassifier(random_state=0))
• Tuning Metric: Recall on the positive class (Revenue = True / 1), chosen because the 84.5% non-purchase majority makes accuracy misleading and missing a genuine buyer is costlier than showing a low-cost checkout prompt.
• Settings Selected via Validation Data: n_estimators=200 (from [50, 100, 200, 400]) and max_depth=None (from [3, 6, 12, None]).

Main Finding

The tuned Random Forest model outperformed the Logistic Regression baseline on the untouched test set, reaching 90.06% accuracy and 54.97% recall (correctly identifying 210 of 382 actual purchases with only 73 false positives). Feature importance analysis showed that PageValues (~0.352), ProductRelated_Duration (~0.089), and ExitRates (~0.086) were the most influential predictors.

Final Test Set Comparison


Model	Final Settings	Test Accuracy	Test Recall (Positive = Purchase)
Logistic Regression (Baseline)
	Default (StandardScaler + One-Hot Encoding)	[INSERT BASELINE ACC]	[INSERT BASELINE REC]
Random Forest (Chosen)
	n_estimators=200, max_depth=None	0.9006	0.5497
