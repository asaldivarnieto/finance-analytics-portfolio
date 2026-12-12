# Corporate Credit Default Prediction

Predicts whether a firm defaults within 3 years (`Default_Within_3Y`) for **600 companies**, using Altman-style financial ratios (working capital, retained earnings, EBIT and sales over total assets; market value of equity over liabilities) together with ESG and market variables such as carbon intensity.

**Steps:** data cleaning and descriptive statistics → correlation analysis → PCA → train/test split → **logistic regression** and **Random Forest** → accuracy, precision, recall, specificity, F1, AUC and confusion matrices.

**Key result:** defaults are rare (about 2% of firms), so accuracy alone is misleading. Logistic regression reached **AUC 0.83** and caught half of the defaults with no false alarms. Random Forest reached 98% accuracy but missed every default. That gap shows why recall and AUC matter for credit risk.

*Course dataset (S&P-style credit and sustainability data) is not included; results are shown in the saved notebook outputs.*
