"""Rebuilds the 16 features the SVM was trained on (preprocessor.pkl was not supplied).
Values were recovered from the model's support vectors and the training split."""
import numpy as np

# name: (training mean, training std)
SCALE = {
    "ApplicantIncome": (5502.645621181261, 5926.9066141545145),
    "CoapplicantIncome": (1676.488635414746, 3174.403962667266),
    "LoanAmount": (148.07942973523427, 86.25817240116119),
}
# used when a value is missing
DEFAULTS = {"Gender": "Male", "Married": "Yes", "Dependents": "0", "Education": "Graduate",
            "Self_Employed": "No", "LoanAmount": 129, "Loan_Amount_Term": 360,
            "Credit_History": 1}
ONE_HOT = {"Gender": ["Female", "Male"], "Married": ["No", "Yes"],
           "Self_Employed": ["No", "Yes"], "Property_Area": ["Rural", "Semiurban", "Urban"]}

def transform(row):
    r = {k: v for k, v in row.items() if v is not None and v == v and v != ""}
    r = {**DEFAULTS, **r}
    out = [float(r[col] == c) for col, cats in ONE_HOT.items() for c in cats]
    out += [(float(r[k]) - mean) / std for k, (mean, std) in SCALE.items()]
    out += [
        float(str(r["Dependents"]).replace("3+", "3")),
        float(r["Education"] == "Graduate"),
        float(r["Loan_Amount_Term"]) / 12,
        float(r["Credit_History"]),
    ]
    return np.array(out)
