import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["Visit", "MR Delay", "M/F", "Age", "EDUC", "SES", "MMSE", "CDR", "eTIV", "nWBV", "ASF"]
RESULT = {"Demented": "Dementia", "Nondemented": "No dementia",
          "Converted": "Converted (developed dementia at a later visit)"}

def prepare(df):
    x = df[FEATURES].copy()
    x["M/F"] = x["M/F"].map({"F": 0, "M": 1})
    return x.apply(pd.to_numeric, errors="coerce")

@st.cache_resource
def train(use_cdr):
    data = pd.read_csv("Dataset/Dataset.csv")
    cols = [c for c in FEATURES if use_cdr or c != "CDR"]
    x, y = prepare(data)[cols], data["Group"]
    # All visits of one patient stay on the same side of the split
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2)
    tr, te = next(split.split(x, y, data["Subject ID"]))
    models = {
        "SVM": make_pipeline(SimpleImputer(), StandardScaler(), SVC(C=2.0)),
        "Decision Tree": make_pipeline(SimpleImputer(), DecisionTreeClassifier(random_state=2)),
    }
    scores = {}
    for name, model in models.items():
        model.fit(x.iloc[tr], y.iloc[tr])
        p = model.predict(x.iloc[te])
        kw = dict(average="macro", zero_division=0)
        scores[name] = {"Accuracy": accuracy_score(y.iloc[te], p) * 100,
                        "Precision": precision_score(y.iloc[te], p, **kw) * 100,
                        "Recall": recall_score(y.iloc[te], p, **kw) * 100,
                        "F1 score": f1_score(y.iloc[te], p, **kw) * 100}
    return models, pd.DataFrame(scores), cols, data

st.set_page_config(page_title="Alzheimer disease prediction")
st.title("Alzheimer disease prediction")

use_cdr = st.sidebar.checkbox("Use CDR (clinical dementia rating)", value=True,
                              help="CDR is close to the diagnosis itself, so it raises the scores.")
models, scores, cols, data = train(use_cdr)

tab_predict, tab_compare, tab_data = st.tabs(["Predict", "Compare models", "Training data"])

with tab_predict:
    name = st.radio("Model", list(models), index=0, horizontal=True)
    file = st.file_uploader("Upload test data (CSV)", type="csv")
    test = pd.read_csv(file if file else "Dataset/testData.csv")
    if not file:
        st.caption("Showing results for the sample file, testData.csv.")
    missing = [c for c in cols if c not in test.columns]
    if missing:
        st.error("Add these columns to your file and upload it again: " + ", ".join(missing))
    elif test.empty:
        st.error("This file has no rows. Upload a file with at least one patient record.")
    else:
        x = prepare(test.reindex(columns=test.columns.union(FEATURES)))[cols]
        out = test.copy()
        out.insert(0, "Prediction", [RESULT[p] for p in models[name].predict(x)])
        st.dataframe(out, hide_index=True)
        st.download_button("Download results", out.to_csv(index=False), "predictions.csv")

with tab_compare:
    st.bar_chart(scores.T, stack=False)
    st.dataframe(scores.round(1))
    st.caption("Scores are percentages on patients held out from training.")

with tab_data:
    st.bar_chart(data["Group"].value_counts())
    st.dataframe(data, hide_index=True)
