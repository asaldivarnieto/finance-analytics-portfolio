# Bank Customer Data Analysis (R)

Team project (6 members), Tecnológico de Monterrey, 2025.

Working with a bank's customer database (two Excel sources) in **R / tidyverse**:

1. **Data integration:** joined customer and product tables (`left_join`) and exported a consolidated base
2. **Data cleaning:** removed missing incomes, duplicates and inconsistent records (e.g., customers with no credit card but credit-card spending)
3. **Feature engineering:** average monthly card spending, recoded product variables
4. **Analysis:** customer segmentation by age and account type, income summaries
5. **Modeling:** correlation and simple and multiple linear regressions of monthly income on age and years with the bank, with `ggplot2` visualizations

**Run it:** put `bd_banco_v1.xlsx` and `bd_banco_v2.xlsx` in a `data/` folder (course files, not included) and run `bank_customer_analysis.R`.
