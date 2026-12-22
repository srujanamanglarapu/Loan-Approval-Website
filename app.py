import math
import pickle
from pathlib import Path

from flask import Flask, render_template, request

from preprocessing import transform

app = Flask(__name__)
with open(Path(__file__).parent / "model" / "best_svm_loan_model.pkl", "rb") as f:
    model = pickle.load(f)

CHOICES = {
    "Gender": ["Male", "Female"],
    "Married": ["No", "Yes"],
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["No", "Yes"],
    "Credit_History": ["1", "0"],
    "Property_Area": ["Urban", "Semiurban", "Rural"],
}
NUMBERS = {"ApplicantIncome": 0, "CoapplicantIncome": 0, "LoanAmount": 1, "Loan_Amount_Term": 12}

def validate(form):
    data, errors = {}, []
    for name, options in CHOICES.items():
        data[name] = form.get(name, "")
        if data[name] not in options:
            errors.append(f"Choose a value for {name.replace('_', ' ').lower()}.")
    for name, lowest in NUMBERS.items():
        try:
            value = float(form.get(name, ""))
            if not math.isfinite(value) or value < lowest:
                raise ValueError
            data[name] = value
        except ValueError:
            errors.append(f"Enter {name.replace('_', ' ')} as a number, {lowest} or more.")
    return data, errors

@app.route("/", methods=["GET", "POST"])
def index():
    result, errors = None, []
    if request.method == "POST":
        data, errors = validate(request.form)
        if not errors:
            result = int(model.predict([transform(data)])[0])  # 1 = Y, 0 = N
    return render_template("index.html", result=result, errors=errors, form=request.form)

if __name__ == "__main__":
    app.run(debug=False)
