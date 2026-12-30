# Web Form Inputs (draft)

This document lists the inputs that the web form will ask for, what each one means in the dataset, and how hard it is for a normal user to answer. It will guide the API checks (Phase 11) and the form design (Phase 12).

**Source of the meanings:** the Ames Housing data documentation by Dean De Cock (https://jse.amstat.org/v19n3/decock/DataDocumentation.txt). Ideas for help texts that are not in that documentation are marked "our idea".

**Two different questions for every input:**
1. Is it known before a sale? (This is the rule from our business document.) All 14 inputs pass, because they describe the house itself and not the sale.
2. Can a normal user answer it correctly? This is the question of this document.

## The 14 inputs

| # | Input | What it means in the dataset | Difficulty | Help text idea |
|---|-------|-------------------------------|------------|----------------|
| 1 | `Gr Liv Area` | Living area above the ground, in square feet. The basement is not included. | Medium | "Living area above ground in sq ft. Do not include the basement or garage." Offer a sq m to sq ft helper (1 sq m = 10.764 sq ft). |
| 2 | `Overall Qual` | Rating from 1 to 10 of the overall material and finish of the house (1 = Very Poor, 5 = Average, 10 = Very Excellent). | **High** | Show the labels from the documentation. Our idea: add short examples for 3, 5, 7 and 9. |
| 3 | `Year Built` | Year of the original construction. | Low | Number input. |
| 4 | `Total Bsmt SF` | Total basement area in square feet. | Medium | "Enter 0 if there is no basement." |
| 5 | `Overall Cond` | Rating from 1 to 10 of the overall condition of the house (1 = Very Poor, 5 = Average, 10 = Very Excellent). | **High** | Same as `Overall Qual`. Explain that this is the condition today, not the quality of the build. |
| 6 | `Neighborhood` | One of 28 areas inside Ames city limits. | Medium | Dropdown with full names (for example "North Ames", not "NAmes") and a link to the city map. The model is only valid for Ames. |
| 7 | `Garage Cars` | Size of the garage as the number of cars it holds. | Low | "Enter 0 if there is no garage." |
| 8 | `Lot Area` | Size of the lot in square feet. | Medium | Offer helpers for acres (1 acre = 43,560 sq ft) and sq m. |
| 9 | `Bsmt Fin SF` | Total finished basement area in square feet. In the training data it is the sum of the two finished parts (`BsmtFin SF 1` and `BsmtFin SF 2`). | Medium | "Total finished area of the basement in sq ft. Enter 0 if the basement is not finished." It cannot be bigger than `Total Bsmt SF`. |
| 10 | `Year Remod/Add` | Year of the remodel or addition. It is the same as the construction year if there was no remodel or addition. | Medium | Fill it with `Year Built` by default. |
| 11 | `Full Bath` | Full bathrooms above ground. Basement bathrooms are not included. | Low | Whole number. |
| 12 | `Half Bath` | Half bathrooms above ground (a toilet and a sink, no shower or bath). | Low | Whole number with a short explanation. |
| 13 | `Bedroom AbvGr` | Bedrooms above ground. Basement bedrooms are not included. | Low | Whole number. |
| 14 | `Kitchen Qual` | Kitchen quality: Poor, Fair, Typical/Average, Good, Excellent. | Medium to high | Show the five labels. Our idea: add one short example for each. |

## What needs the most care

- **Ratings (`Overall Qual`, `Overall Cond`, `Kitchen Qual`):** in the dataset these ratings were given by the city assessor, and the documentation only gives labels, not exact rules. A home owner may rate the same house differently, and owners often rate their own house higher. From our plots, one rating step of `Overall Qual` changes the predicted price by roughly 5% to 7%, and one step of `Overall Cond` by roughly 4%. This is about the same size as the typical error of the model (about 5%). So a wrong rating can matter as much as the model's own error.
- **Finished basement area:** the dataset has two finished parts (`BsmtFin SF 1` and `BsmtFin SF 2`), but a user thinks of one total. We ask for the total. A second finished part exists in 11.8% of the training houses.
- **Units:** all areas are in square feet. The form must say so and offer helpers.
- **Place:** the model only knows Ames, Iowa (sales from 2006 to 2010).

## Rules for the form and the API

- Show the unit next to every number field.
- Use 0 for "none" in `Total Bsmt SF`, `BsmtFin SF 1` and `Garage Cars`.
- Fill `Year Remod/Add` with `Year Built` unless the user changes it.
- Use a dropdown for `Neighborhood` and the five labels for `Kitchen Qual`.
- Check every number against the range seen in training (planned in Phase 10 as `feature_ranges.json`). Reject or warn for values outside the range.
- Tell the user that the result is an estimate and not an appraisal, and that rating inputs change the result.

## Decisions

1. **Number of inputs: 14.** In cross-validation the 14-input model is a little better than the 10-input model (MdAPE 5.15 against 5.38, both with the total finished basement area). The four extra inputs (`Full Bath`, `Half Bath`, `Bedroom AbvGr`, `Kitchen Qual`) are easy to answer, except `Kitchen Qual`. We also added assumed user mistakes to the inputs (see below). With all mistakes together the 14-input model was not worse than the 10-input model (MdAPE 7.56 against 7.69), so the rule fixed in advance chose 14 inputs.
2. **Basement input:** the total finished basement area replaces `BsmtFin SF 1`. It was not worse in cross-validation (the difference was -0.01 and -0.05 MdAPE points), it is easier to understand, and it also counts the second finished part.

## What user mistakes do to the result (cross-validation, training data only)

The mistake sizes are assumptions, not measurements: 40% of the users are one step away on the ratings, areas are off by about 10%, years by about 3 to 5 years, and 10% of the counts are off by one.

| Mistakes in | MdAPE of the 14-input model | Increase over clean inputs |
|-------------|-----------------------------|----------------------------|
| None (clean inputs) | 5.15 | - |
| Ratings | 6.87 | +1.72 |
| Areas | 6.48 | +1.33 |
| Years | 5.32 | +0.17 |
| Counts | 5.27 | +0.12 |
| All together | 7.56 | +2.41 |

With all mistakes together, the share of predictions within 10% falls from 75.7% to 61.7%. The goals in the business document are measured with correct inputs, so real users may get a less exact result.

What this means for the form:
- Put the most help text on the ratings, then add unit helpers and range checks for the areas.
- Years and counts matter much less.
- The result page should show a range and not only one number.
