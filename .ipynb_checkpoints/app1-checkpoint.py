from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os
import sys

app = Flask(__name__)

# Función para crear features adicionales (Necesaria para tu modelo .pkl)
def crear_features(X):
    X = X.copy()
    X['actividad2'] = X['actividad'] ** 2
    X['interaccion'] = X['actividad'] * X['sueno'] * X['estres']
    return X

# Inyectar la función para que joblib la reconozca
sys.modules['__main__'].crear_features = crear_features

# Cargar el modelo
modelo = joblib.load("modelo_bienestar.pkl")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        # Convertir a DataFrame con los nombres exactos de las columnas
        df = pd.DataFrame([{
            "actividad": float(data["actividad"]),
            "sueno": float(data["sueno"]),
            "estres": float(data["estres"])
        }])
        
        df = crear_features(df)
        pred = modelo.predict(df)[0]

        return jsonify({"prediccion": round(float(pred), 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    # Usa el puerto 10000 que tienes configurado en tu terminal
    app.run(host="0.0.0.0", port=5005, debug=True)