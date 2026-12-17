# Bank Marketing - Feature Engineering

## Overview

This notebook creates new features from the cleaned Bank Marketing dataset.

## Files

- Notebook: `Feature_Engineering/Bank_Marketing_Feature_Engineering.ipynb`
- Input: `DATA/bank_marketing_cleaned.csv`
- Output: `DATA/bank_marketing_features.csv`

## New Features

| Feature | Description |
|---|---|
| `age_group` | Age in six groups |
| `campaign_group` | Contacts in this campaign: 1, 2-3, 4-6, 7+ |
| `campaign_log` | `log1p` of `campaign` |
| `unknown_count` | Number of `unknown` profile fields |
| `previous_group` | Earlier contacts: 0, 1, 2+ |
| `euribor_group` | `euribor3m`: low or high |

## Notes for the Next Stages

- Set the order of the grouped features manually when encoding (low to high).
- Do not use `duration` or `y` as model inputs.
- Some new features overlap with original columns.

## Technologies Used

Python, Pandas, NumPy, Matplotlib, Seaborn, Google Colab

## Author

Amna
