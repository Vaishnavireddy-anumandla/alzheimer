# alzheimer

Alzheimer disease prediction using machine learning.
## Features

- Predicts one of three results: no dementia, dementia, or converted (developed dementia at a later visit)
- Compares SVM and Decision Tree models
- Accepts a CSV of test data and lets you download the predictions
- Lets you turn the CDR (clinical dementia rating) input on or off
- Shows the training data and class counts

## Tech stack

Python, Streamlit, pandas, scikit-learn

## Project files

| File | Purpose |
|---|---|
| `app.py` | Web app and model training |
| `requirements.txt` | Python libraries |
| `run.bat` | Starts the app on Windows |
| `Dataset/Dataset.csv` | Training data |
| `Dataset/testData.csv` | Sample test data |

## Run locally

Double-click `run.bat` on Windows, or run:

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

1. Upload the project to a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
3. Click **Create app**, choose the repository, set the main file to `app.py`, and deploy.

## Results

Scores on patients held out from training:

| Model | Accuracy with CDR | Accuracy without CDR |
|---|---|---|
| SVM | 86.1% | 62.5% |
| Decision Tree | 70.8% | 51.4% |

## Limitations

- The dataset is small (373 records).
- Results rely heavily on CDR, which is close to the diagnosis itself.
- The scores come from a single train and test split.
- The sample test records appear to come from the training data.
