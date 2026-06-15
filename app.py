from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# 1. Load model dan scaler yang sudah kamu download dari Google Colab
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# 2. Daftar nama model yang disimpan di dalam file pkl (sesuai jobsheet)
model_names = ['Decision Tree', 'SVC']

@app.route('/')
def index():
    # Menampilkan halaman utama dan mengirimkan daftar nama model ke dropdown HTML
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    # Mengambil pilihan model yang dipilih user di dropdown web
    selected_model = request.form['model']
    
    # 3. Mengambil data input dari form HTML (nama-nama form menggunakan huruf kecil)
    # Key dictionary disesuaikan persis dengan nama kolom di diabetes.csv tanpa spasi agar tidak warning
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree']),
        'Age': int(request.form['age'])
    }
    
    # 4. Mengubah data input menjadi DataFrame Pandas sebelum di-scaler
    input_data = pd.DataFrame(data, index=[0])
    input_data_scaled = scaler.transform(input_data)
    
    # 5. Mengambil objek model yang sesuai dengan pilihan dropdown user
    selected_model_idx = model_names.index(selected_model)
    selected_model_obj = model[selected_model_idx]
    
    # 6. Melakukan prediksi menggunakan model pilihan tersebut
    prediction = selected_model_obj.predict(input_data_scaled)
    
    # Menentukan hasil teks prediksi
    if prediction[0] == 1:
        prediction_result = 'Diabetic'
    else:
        prediction_result = 'Non-Diabetic'
        
    return render_template("index.html", model_names=model_names, prediction=prediction_result)

if __name__ == '__main__':
    app.run(debug=True)