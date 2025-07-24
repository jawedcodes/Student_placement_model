from flask import Flask, request, render_template
import pickle
import numpy as np


app = Flask(__name__)


# Load the trained ML model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)


@app.route('/')
def home():
    return render_template('index.html')  # This is your HTML form


@app.route('/predict', methods=['POST'])
def predict():
    # Collect input values from form
    try:
        features = [
            float(request.form['Internship_Experience']),
            float(request.form['Projects_Completed']),
            float(request.form['Communication_Skills']),
            float(request.form['Extra_Curricular_Score']),
            float(request.form['Academic_Performance']),
            float(request.form['CGPA']),
            float(request.form['Prev_Sem_Result']),
            float(request.form['IQ'])
        ]
    except ValueError:
        return "Invalid input. Please ensure all fields are numeric."


    # Convert to NumPy array for prediction
    input_data = np.array([features])


    # Predict using the loaded model
    prediction = model.predict(input_data)[0]


    # Display the result
    if prediction == 1:
        result = "✅ Congratulations! The student is likely to be placed."
    else:
        result = "🚫 The student might not get placed. Consider skill improvement."


    return render_template('result.html', result=result)


if __name__ == '__main__':
    app.run(debug=True)
