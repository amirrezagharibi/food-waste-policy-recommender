# Food-waste behaviour prediction and policy recommender

A decision-support tool for household food waste. It predicts a household's
food-waste behaviour (FWB) from seven behavioural factors, then ranks five policy
areas for the households that need support.

## How it works

1. **Predict behaviour.** A classifier maps a household's seven factor levels to one of
   five FWB levels. Five models are compared with a majority-class baseline.
2. **Recommend policies.** For households predicted at FWB 1–3, each policy area gets a
   priority score from expert weights. The scores are summed over the seven factors
   and ranked, so decision-makers see which mix of measures to focus on.

## Data

Seven behavioural factors, each at three levels (1 = low, 2 = moderate, 3 = high):

| Code | Factor |
|---|---|
| SR | Conscious shopping routine |
| LRR | Leftover reuse |
| PR | Planning routine |
| EH | Conscious eating habits |
| PN | Personal norms |
| PBC | Perceived behavioural control |
| GA | General awareness |

- **Profiles:** every combination of the factor levels, 3⁷ = 2,187 profiles.
- **Labels:** each profile gets an FWB level from 1 (very high waste) to 5 (very low waste)
  by a fixed rule on its average factor level (cut-offs 1.4, 1.8, 2.2 and 2.6).
  Levels 1 and 5 hold only 36 profiles each, so the classes are imbalanced.
- **Policy weights:** for each factor and level, a priority weight from 1 to 5 for five
  policy areas: economic incentives (EI), regulatory measures (RM), information and
  education campaigns (IEC), business and retailer solutions (BR) and mobile apps (MA).

`make_data.py` builds both tables in `data/`.

## Method

- 60 / 20 / 20 split into training, validation and test sets, stratified by FWB level.
- Inputs are scaled with a scaler fitted on training rows only.
- Each model is trained on the original training rows and on randomly oversampled
  training rows (ROS). Only training rows are oversampled, so no copy of a test profile
  enters training.
- The model and sampling method are chosen on validation macro F1, refitted on
  training + validation rows, then scored once on the test set.

## Results

Validation macro F1 (higher is better; the baseline always predicts the most common level):

| Model | Original | ROS |
|---|---|---|
| MLP | **1.000** | 1.000 |
| SVM (polynomial kernel) | 0.929 | 0.911 |
| Random forest | 0.552 | 0.507 |
| Decision tree | 0.503 | 0.446 |
| KNN | 0.485 | 0.475 |
| Baseline | 0.135 | – |

![Validation comparison](figures/validation_comparison.png)

The selected model, an MLP trained on the original rows, classifies all 438 test
profiles correctly (accuracy and macro F1 1.00).

The tree-based models score much lower because the label depends on the sum of all
seven factors. Splitting on one factor at a time only approximates that, while the MLP
and SVM can learn it directly.

**Example recommendation.** A household with SR = 1, LRR = 1, PR = 2, EH = 1, PN = 2,
PBC = 3 and GA = 2 is predicted at FWB 2. Its policy ranking:

| Rank | Policy | Score (7–35) |
|---|---|---|
| 1 | Information and education campaigns | 28 |
| 2 | Mobile applications | 25 |
| 3 | Business and retailer solutions | 16 |
| 4 | Economic incentives | 14 |
| 5 | Regulatory measures | 11 |

Across the 330 test profiles predicted at FWB 1–3, the order is the same, with
information and education campaigns first.

## Limitations

- The labels come from a fixed rule, so the perfect test score means the MLP has
  recovered that rule. The pipeline is meant to be retrained on labelled survey data
  from real households.
- Levels 1 and 5 have only 7 test profiles each.
- Policy scores rank expert priorities. They do not measure how much a policy reduces waste.

## Run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python make_data.py
jupyter notebook food_waste_recommender.ipynb
```

Or open the notebook in Google Colab after running `make_data.py` there.

## Files

| File | Contents |
|---|---|
| `make_data.py` | Builds the behaviour profiles and policy weights |
| `food_waste_recommender.ipynb` | Model comparison, test result and policy recommender |
| `data/` | The two input tables |
| `figures/` | Figures saved by the notebook |

## Source of the labelling rule and policy weights

The FWB labelling rule and the policy weights are taken from:

Kamran, M. A., Babazadeh, R., Gharibi, A., El-Said, O., Afsharfar, S., & Al Saqri, J. (2026).
Food waste behaviour prediction and policy recommender system: data-driven machine
learning approaches. *Food Policy*, 138, 103032.
https://doi.org/10.1016/j.foodpol.2025.103032
