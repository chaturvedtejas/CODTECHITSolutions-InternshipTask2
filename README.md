# CODTECHITSolutions-InternshipTask2

_Name:_ M CHATURVED TEJAS

_Company:_ CODTECH IT SOLUTIONS

*ID:* CT6AI335

*Domain:* ARTIFICAL INTELLIGENCE

*Duration:*  from JULY 20th, 2024 to SEPTEMBER 5th, 2024.

*Mentor:* MUZAMMIL AHMED

## What it does

Compares three classifiers (logistic regression, random forest, SVM) on one table and says which is best.

- Works with two or more classes, text columns and empty cells.
- Tunes each model with 5-fold cross-validation. Data preparation happens inside each fold, so nothing leaks from test rows.
- Uses the same test rows for every model and also shows a "most common class" baseline.
- Picks the winner by cross-validation, not by test score.

## Run it

```bash
pip install -r requirements.txt
python model_comparison.py                              # example: penguins.csv
python model_comparison.py RawData.csv --target churn   # your own file
```

## Example result

Predicting the sex of a penguin, 67 test rows:

| Model | Cross-validation F1 | Test accuracy | Test F1 | Test AUC |
|---|---|---|---|---|
| **Random forest** | 0.936 | 0.910 | 0.910 | 0.950 |
| SVM | 0.928 | 0.881 | 0.880 | 0.958 |
| Logistic regression | 0.917 | 0.910 | 0.910 | 0.952 |
| Most common class | 0.335 | 0.507 | 0.337 | 0.500 |

The three real models are very close. With 67 test rows, these differences could be chance.

`penguins.csv` is the [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) dataset (Horst, Hill and Gorman, 2020; CC0).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Original output (September 2024)

This is a screenshot of the first version on a different file.

![Screenshot 2024-09-04 165418](https://github.com/user-attachments/assets/d7396b08-0a43-4466-a4d9-499a7b6ed298)
