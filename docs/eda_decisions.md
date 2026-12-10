# EDA Decisions (Phase 4)

This document lists the decisions we made from the exploratory data analysis. It is the direct input for Phase 5 (preprocessing and feature engineering). The evidence for each decision is in `notebooks/01_eda.ipynb`.

**Status:** Draft. Items marked "to test" will be checked again in later phases.

---

## 1. Target

| Item | Decision |
|------|----------|
| Skew | `SalePrice` is right-skewed (skewness 1.74). After `log(1 + price)` the skewness is -0.01. |
| Training target | Train on `log(1 + SalePrice)`. Convert predictions back with `expm1`. |
| To test (Phase 7) | Compare the log target with the raw target on the original price scale, using MdAPE. |

## 2. Rows to remove

All rules are applied in one documented function, before the train/test split. Each rule has a data-quality reason. We never remove a house only because it is expensive.

| Rule | Rows | Reason |
|------|------|--------|
| Keep only `Sale Condition` = `Normal` or `Partial` | Removes `Abnorml` (190), `Family` (46), `Alloca` (24), `AdjLand` (12) | These are not normal market sales (Assumption 1). For `Abnorml`, the data supports this: these houses sell for about 11% less than `Normal` houses at the same quality level, and for about 15% less per sq ft. For `Family`, `Alloca` and `AdjLand` (82 rows, 2.8% of the data), the reason comes mainly from the definition of the sale type. The data evidence is mixed and the groups are small. |
| Remove `Partial` sales with `Gr Liv Area` above 4,000 sq ft | 3 rows | Price does not match size (living area 4,676 to 5,642 sq ft, price 160,000 to 185,000). |

**Kept on purpose:**
- `Partial` sales in general. They are mostly new houses (median `Year Built` 2006), so a higher price is expected.
- The `Normal` sale in `NoRidge` with a living area of 4,316 sq ft (sold for 755,000). It fits the price trend and is our most expensive valid house, so it is important for our expensive-home goal. The other `NoRidge` house above 4,000 sq ft (4,476 sq ft, sold for 745,000) is an `Abnorml` sale, so the first rule removes it.

About 2,655 rows remain after filtering. We will recount the top 10% price group after filtering.

**To test (Phase 6 and 7):**
- After the first baseline model, check the prediction error (residual) of each removed sale condition. If `Family`, `Alloca` or `AdjLand` have residuals close to zero, they can come back into the data.
- Train with and without the removed rows and compare on the same test set (later, optional).

**Result of the residual check (Phase 7A):** We trained Ridge on normal sales and predicted the removed rows. A positive bias means the house sold for less than the model's market estimate. For comparison, the typical error on normal houses is about 5%.

| Group | Houses | Typical error (MdAPE) | Bias |
|-------|--------|----------------------|------|
| `Abnorml` | 190 | 11.1% | +7.3% |
| `Family` | 46 | 9.4% | +2.4% |
| `Alloca` | 24 | 12.4% | -5.7% |
| `AdjLand` | 12 | 6.2% | -6.2% |
| `Partial` above 4,000 sq ft | 3 | Far off. The model predicts about 10 times the real price. | Far above zero |

**Decision:** Keep all four groups removed. `Abnorml` shows a clear pattern: these houses sold about 7% below the market estimate, and the typical error is more than twice as large as for normal sales. `Family`, `Alloca` and `AdjLand` are small groups, so their numbers are noisy, but all of them have a larger typical error than normal houses (6% to 12% against about 5%). The reason to remove them is that their prices may not follow the market, not that the model finds them hard.

## 3. Columns we will not use

| Column(s) | Reason |
|-----------|--------|
| `Order`, `PID` | Row identifiers, no pricing information. |
| `Sale Type`, `Sale Condition` | Not known before the sale. (`Sale Condition` is used only to filter rows, see Section 2.) |
| `1st Flr SF`, `2nd Flr SF`, `Low Qual Fin SF` | Together they equal `Gr Liv Area` in all 2,930 rows. We keep `Gr Liv Area`. |
| `Yr Sold`, `Mo Sold` | Median price is almost flat from 2006 to 2010 (155,000 to 165,125). Users ask about today's market, which is outside this period. Used for analysis only. |
| `Garage Yr Blt` (proposed) | Hard for a user to know, 159 missing values, and it is close to `Year Built` (correlation 0.83). |
| `Garage Area` (proposed) | `Garage Cars` is easier for a user to enter and is just as strongly linked to price (Pearson 0.65 vs 0.64). The two are correlated at 0.89. |
| `price_per_sqft` | Built from the target. It was used only in EDA and must never be a feature. |

## 4. Missing values plan

The data loader keeps the text "NA" and "None" as real text values. Only blank cells are missing. All fill values are learned from the **training data only**, inside the pipeline.

| Group | Columns | Meaning | Plan |
|-------|---------|---------|------|
| Text "NA" in category columns | `Pool QC`, `Misc Feature`, `Alley`, `Fence`, `Fireplace Qu`, garage and basement text columns | The house does not have the feature | Keep "NA" as its own category. |
| Numeric columns for absent features | For example `Garage Cars`, `Total Bsmt SF` | No garage or basement | Use 0 (after checking the row). |
| Real missing, large | `Lot Frontage` (490 rows, 16.7%) | Value not recorded | Fill with the median of the same `Neighborhood` (training data only). If a neighborhood has no value, use the overall training median. |
| Real missing, masonry | `Mas Vnr Type` and `Mas Vnr Area` (23 each) | Probably no veneer | Fill type with "None" and area with 0, after checking that "None" houses have area 0. |
| Real missing, tiny | Basement, garage and `Electrical` columns (1 to 4 rows each) | Not recorded | Inspect the rows first. Then use the most frequent value (text) or the median (numbers). |
| Two inconsistent garage rows (row index 1356 and 2236) | `Garage Type` is `Detchd`, but `Garage Finish` and some number columns are blank, and `Garage Qual` and `Garage Cond` say "NA" | Data entry errors. A house with a garage cannot have "NA" (no garage) for quality. | If `Garage Type` is not "NA" but `Garage Qual` or `Garage Cond` is "NA", treat the value as missing. Then fill with the most frequent value (text) or the median (numbers), learned from training data only. |

## 5. Categorical columns plan

| Column(s) | Plan |
|-----------|------|
| `Neighborhood` (28 values, median price from 88,250 in `MeadowV` to 319,000 in `StoneBr`) | `Neighborhood` is nominal (it has no natural order), so use one-hot encoding. Do not rank it by median price, because that order comes from the target. Group rare neighborhoods (`Landmrk` has 1 house, `GrnHill` 2, `Greens` 8, `Blueste` 10) with a minimum frequency. Unknown values go to the "infrequent" group. The API will also check the value against the list of known neighborhoods. |
| Quality ratings: `Exter Qual`, `Exter Cond`, `Kitchen Qual`, `Bsmt Qual`, `Bsmt Cond`, `Heating QC`, `Fireplace Qu`, `Garage Qual`, `Garage Cond`, `Pool QC` | Ordinal encoding in the order Po < Fa < TA < Gd < Ex, with "NA" as the lowest value. Median price rises with each step (for example `Exter Qual`: Fa 85,000, TA 139,000, Gd 219,500, Ex 370,967). |
| `MS SubClass` | Treat as a category, not a number. |
| Other text columns (`Exterior 1st`, `Exterior 2nd`, `House Style` and others) | One-hot encoding with a minimum frequency. |

## 6. Feature ideas for Phase 5

- `has_second_floor` = `2nd Flr SF` greater than 0 (keeps the "more than one floor" information).
- Keep `Gr Liv Area` and `TotRms AbvGrd` together for now (correlation 0.81, but they describe different things).
- Age features need care because `Yr Sold` is not an input. Use `Year Built` directly unless there is a clear reason.

## 7. Open questions

1. Which features will the user type in on the web form? We plan to compare a small "user inputs" set (about 10 to 15 features) with a full feature set in Phase 7.
2. Why is `Overall Cond` slightly negatively linked to price (-0.10)? To check in Phase 5 or 6.
3. Why does `Lot Frontage` have missing values? Check whether it depends on `Lot Config` or `Neighborhood`.
4. Why does 2010 have fewer sales (341)? Confirm in the dataset documentation.
5. The model can be badly wrong for houses far outside the training range (the three removed houses above 4,000 sq ft were predicted at about 10 times their real price). The API must reject or warn for inputs outside the range seen in training.
