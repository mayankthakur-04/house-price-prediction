# Results

This document reports how well the models work on houses they have never seen. It also says exactly how the test set was used.

## Setup

- **Data:** Ames Housing, house sales in Ames, Iowa from 2006 to 2010 (prices in US dollars).
- **Houses used:** Normal and partial sales only (2,655 houses after cleaning). Training set: 2,124 houses. Test set: 531 houses.
- **Models:** The average of two models, Ridge regression and Gradient Boosting. Both predict the log of the price, and the prediction is converted back to dollars.
  - **Full model:** uses all 71 columns of the cleaned data. It is the reference.
  - **Web form model:** uses only the 14 inputs of the web form. This is the model that will be deployed.
- **Main metric:** MdAPE (median absolute percentage error). An MdAPE of 5.4% means half of the predictions are within 5.4% of the real price.
- **Price groups:** Low = cheapest 25% of the test houses, High = most expensive 10% (56 houses), Mid = the rest.

## Test set results

| Metric | Web form model (14 inputs) | Full model (71 columns) | Baseline (median price of the neighborhood) |
|--------|----------------------------|-------------------------|---------------------------------------------|
| MdAPE, all houses | **5.42%** | 4.61% | 12.83% |
| Predictions within 10% of the real price | **78.7%** | 82.1% | 41.2% |
| MdAPE, Low group | 5.66% | 4.73% | 14.10% |
| MdAPE, Mid group | 5.14% | 4.40% | 11.72% |
| MdAPE, High group | 6.69% | 4.45% | 19.49% |

The web form model gives up about 0.8 points of MdAPE compared with the full model. This is the price of asking the user for 14 inputs instead of 71.

## Goals from the business document (web form model)

| Goal | Result | Status |
|------|--------|--------|
| MdAPE, all houses, at most 8% | 5.42% | Passed |
| At least 70% of predictions within 10% | 78.7% | Passed |
| MdAPE, Low group, at most 10% | 5.66% | Passed |
| MdAPE, Mid group, at most 8% | 5.14% | Passed |
| MdAPE, High group, at most 12% | 6.69% | Passed |
| Beat the baseline by at least 3 points | 7.41 points | Passed |
| No data leakage | Checked by reviewing every feature, by a shuffled-target test and by looking at the feature importance. This lowers the risk but does not prove there is none. | Checked |
| Prediction time under 200 ms | Not measured yet | Open |

For the High group, the target was 8% and the stretch goal was 5%. The result is 6.69%. The stretch goal was not reached. The target is met by the single number, but the interval below goes slightly above 8%.

## How sure are we?

- Share of predictions within 10%: 78.7%, 95% interval 75.1% to 82.3%.
- MdAPE for the High group: 6.69%, 95% interval 4.73% to 8.23%. This group has only 56 houses, so the number is not precise.
- MdAPE for all houses: 5.42%, 95% interval 4.79% to 5.91%.
- Cross-validation on the training data gave MdAPE 5.15% and 75.7% within 10% for the web form model. The test results are close to this, and the cross-validation value of 75.7% is inside the test interval (75.1% to 82.3%). The two results agree.
- For comparison, the full model had an MdAPE of 4.61% for all houses (95% interval 4.19% to 5.05%) and 4.45% for the High group (95% interval 2.89% to 5.89%).

## Bias (does the model guess too high or too low?)

For the web form model, the median signed error is +2.90% for the Low group, +0.11% for the Mid group and -3.92% for the High group. The model is a little too high for cheap houses and a little too low for expensive houses.

## What happens when users make mistakes?

The goals above are measured with correct inputs. We also simulated user mistakes on the training data (cross-validation). The sizes of the mistakes are assumptions, not measurements: 40% of the users one step away on the ratings, areas off by about 10%, years off by 3 to 5 years, and 10% of the counts off by one.

| Mistakes in | MdAPE of the web form model | Share within 10% |
|-------------|-----------------------------|------------------|
| None | 5.15% | 75.7% |
| Ratings | 6.87% | 67.9% |
| Areas | 6.48% | 67.9% |
| Years | 5.32% | 75.1% |
| Counts | 5.27% | 75.2% |
| All together | 7.56% | 61.7% |

Ratings (`Overall Qual`, `Overall Cond`, `Kitchen Qual`) and areas matter most. Real users may get a less exact result than the goals suggest, so the web page should show a range and not only one number.

## How the test set was used

The test set was used **two times**. No model, setting or input list was changed after seeing a test result.

1. **First use: the full model (71 columns).** The model and its settings were chosen with cross-validation on the training data only. Its test result is in the table above.
2. **Second use: the web form model (14 inputs).** This is the model that will be deployed. The inputs were chosen with cross-validation on the training data only. The test set was opened once for this model.

Facts that the reader should know:
- The result of the first use was seen before the web form model was built. This may have influenced the decisions a little.
- A first rule for choosing the number of inputs (it chose 10 inputs) was written after the cross-validation results of the form sizes were seen. It was replaced by rules that were written before the last two experiments (basement input and user mistakes). Those rules chose 14 inputs and the total finished basement area.
- The mistake sizes of the user mistake simulation are assumptions.
- The test set is now used up. It must not be used again to choose anything.

## Limits

- The data comes from one small city in 2006 to 2010. The model does not know today's market or other cities.
- Only normal and partial sales are covered. Distressed, family and other non-market sales were removed on purpose.
- The model can be badly wrong for houses far outside the sizes it was trained on (it predicted about ten times the real price for three removed houses above 4,000 sq ft). The API must reject or warn for such inputs.
- Expensive houses are guessed about 4% too low on average.
- Ratings given by users may differ from the ratings of the city assessor that were used in the data.
- The estimates are not appraisals.
