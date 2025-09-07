from flask import Flask, request, jsonify
import joblib, pandas as pd
app = Flask(__name__)
scaler = joblib.load("artifacts/scaler.joblib")
iso = joblib.load("artifacts/isolation_forest.joblib")
@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    data = payload.get("data")
    df = pd.DataFrame(data)
    Xs = scaler.transform(df.values)
    preds = iso.predict(Xs)
    preds_bin = [1 if p==-1 else 0 for p in preds]
    return jsonify({"predictions": preds_bin})
if __name__ == "__main__": app.run(host="0.0.0.0", port=8080)
