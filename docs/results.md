# Results

This document reports how well the final model works on data it has never seen. The test set was opened **once**, after the model and its settings were chosen with cross-validation on the training data.

## Setup

- **Data:** Ames Housing, house sales in Ames, Iowa from 2006 to 2010 (prices in US dollars).
- **Houses used:** Normal and partial sales only (2,655 houses after cleaning). Training set: 2,124 houses. Test set: 531 houses.
- **Final model:** The average of two models, Ridge regression and Gradient Boosting. Both predict the log of the price, and the prediction is converted back to dollars.
- **Main metric:** MdAPE (median absolute percentage error). An MdAPE of 4.6% means half of the predictions are within 4.6% of the real price.
- **Price groups:** Low = cheapest 25% of the test houses, High = most expensive 10% (56 houses), Mid = the rest.

## Test set results

| Metric | Final model | Baseline (median price of the neighborhood) |
|--------|-------------|---------------------------------------------|
| MdAPE, all houses | **4.61%** | 12.83% |
| Predictions within 10% of the real price | **82.1%** | 41.2% |
| MdAPE, Low group | 4.73% | 14.10% |
| MdAPE, Mid group | 4.40% | 11.72% |
| MdAPE, High group | 4.45% | 19.49% |

## Goals from the business document

| Goal | Result | Status |
|------|--------|--------|
| MdAPE, all houses, at most 8% | 4.61% | Passed |
| At least 70% of predictions within 10% | 82.1% | Passed |
| MdAPE, Low group, at most 10% | 4.73% | Passed |
| MdAPE, Mid group, at most 8% | 4.40% | Passed |
| MdAPE, High group, at most 12% | 4.45% | Passed |
| Beat the baseline by at least 3 points | 8.22 points | Passed |
| No data leakage | Checked by reviewing every feature and by a shuffled-target test. This lowers the risk but does not prove there is none. | Checked |
| Prediction time under 200 ms | Not measured yet | Open |

For the High group, the target was 8% and the stretch goal was 5%. The result (4.45%) is below both, but see the uncertainty below.

## How sure are we?

- MdAPE for all houses: 4.61%, 95% interval 4.19% to 5.05%.
- MdAPE for the High group: 4.45%, 95% interval 2.89% to 5.89%. This group has only 56 houses, so the number is not precise. The stretch goal of 5% is inside the interval, so we cannot say for sure that we reached it.
- Cross-validation on the training data gave 4.77% for the same model. This is inside the test interval, so the two results agree.

## Bias (does the model guess too high or too low?)

The median signed error is +1.13% for the Low group, +0.14% for the Mid group and -2.41% for the High group. The model is slightly too high for cheap houses and slightly too low for expensive houses.

## Limits

- The data comes from one small city in 2006 to 2010. The model does not know today's market or other cities.
- Only normal and partial sales are covered. Distressed, family and other non-market sales were removed on purpose.
- The model can be badly wrong for houses far outside the sizes it was trained on (it predicted about ten times the real price for three removed houses above 4,000 sq ft). The API must reject or warn for such inputs.
- Expensive houses are guessed about 2.4% too low on average.
- The estimates are not appraisals.
