from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
le = pickle.load(open("location_encoder.pkl", "rb"))


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/predict-page")
def predict_page():
    return render_template(
        "predict.html",
        locations=le.classes_,
        prediction=""
    )


@app.route("/predict", methods=["POST"])
def predict():

    area = float(request.form["area"])
    bath = int(request.form["bath"])
    bhk = int(request.form["bhk"])
    location = request.form["location"]

    loc_encoded = le.transform([location])[0]

    input_df = pd.DataFrame(
        [[loc_encoded, area, bath, bhk]],
        columns=["location", "total_sqft", "bath", "bhk"]
    )

    price = model.predict(input_df)[0]

    if np.isnan(price) or price < 0:
        price = 0

    return render_template(
        "predict.html",
        locations=le.classes_,
        prediction=f"🏠 Estimated Price: ₹ {round(price,2)} Lakhs"
    )


if __name__ == "__main__":
    app.run(debug=True)
