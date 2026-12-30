# House Price Prediction

An end-to-end machine learning project that estimates the sale price of a house.

## Status
Work in progress. Phases 1 to 3 done (problem definition, dataset, project setup).

## Project structure
See the folder layout in this repository. Code lives in `src/`, notebooks in `notebooks/`, documents in `docs/`.

## Setup
1. Create a virtual environment: `python -m venv .venv`
2. Activate it: `.venv\Scripts\Activate.ps1` (Windows)
3. Install packages: `pip install -r requirements.txt`
4. Download `AmesHousing.csv` (see `docs/dataset_notes.md` for the source) and put it in `data/raw/`.

## Documents
- `docs/business_problem.md`: what problem we solve and how we measure success
- `docs/dataset_notes.md`: what the data is and what we know about it

## How to reproduce the model
1. Install the packages: `pip install -r requirements.txt`
2. Download `AmesHousing.csv` (see `docs/dataset_notes.md`) and put it in `data/raw/`.
3. Train the model: `python -m src.models.train` (about 8 minutes).
4. Check the result: `python -m scripts.check_reproducibility`

The files are saved in `models/`: the model, the allowed input ranges and information about how the model was made.
