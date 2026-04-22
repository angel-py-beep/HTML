from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import sys

app = Flask(__name__)

def crear_features(X):
    X = X.copy()
    X['actividad2'] = X['actividad'] ** 2
    X['interaccion'] = X['actividad'] * X['sueno'] * X['estres']
    return X

sys.modules['__main__'].crear_features = crear_features

try:
    modelo = joblib.load("modelo_bienestar.pkl")
    print("✅ Servidor listo")
except Exception as e:
    print(f"❌ Error: {e}")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        s = float(data.get("sueno", 0))
        a = float(data.get("actividad", 0))
        e = float(data.get("estres", 0))

        # VALIDACIÓN CRÍTICA: Si los datos son irreales o ceros
        if s < 1 or (a == 0 and s == 0):
            return jsonify({"prediccion": 0})
        
        df = pd.DataFrame([{"actividad": a, "sueno": s, "estres": e}])
        df = crear_features(df)
        pred = modelo.predict(df)[0]
        
        # Asegurar que el puntaje no sea negativo ni exceda el límite lógico
        resultado = max(0, min(300, float(pred)))
        return jsonify({"prediccion": resultado})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5005, debug=True)