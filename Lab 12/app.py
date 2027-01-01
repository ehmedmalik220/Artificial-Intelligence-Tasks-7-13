
from flask import Flask, request, render_template_string
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load('insurance_model.pkl')

html = """
<h2>Insurance Charges Prediction</h2>

<form method="POST">
    Age: <input type="number" name="age" required><br><br>
    BMI: <input type="number" step="any" name="bmi" required><br><br>
    Children: <input type="number" name="children" required><br><br>

    Sex:
    <select name="sex_male">
        <option value="0">Female</option>
        <option value="1">Male</option>
    </select><br><br>

    Smoker:
    <select name="smoker_yes">
        <option value="0">No</option>
        <option value="1">Yes</option>
    </select><br><br>

    Region:
    <select name="region">
        <option value="0">Northeast</option>
        <option value="1">Northwest</option>
        <option value="2">Southeast</option>
        <option value="3">Southwest</option>
    </select><br><br>

    <button type="submit">Predict</button>
</form>

<h3>{{ result }}</h3>
"""

@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""

    if request.method == 'POST':
        age = int(request.form['age'])
        bmi = float(request.form['bmi'])
        children = int(request.form['children'])
        sex_male = int(request.form['sex_male'])
        smoker_yes = int(request.form['smoker_yes'])
        region = int(request.form['region'])

        regions = [0, 0, 0]

        if region > 0:
            regions[region - 1] = 1

        inputs = pd.DataFrame([[
            age, bmi, children, sex_male, smoker_yes,
            regions[0], regions[1], regions[2]
        ]], columns=[
            'age', 'bmi', 'children', 'sex_male', 'smoker_yes',
            'region_northwest', 'region_southeast', 'region_southwest'
        ])

        prediction = model.predict(inputs)
        result = f"Predicted Insurance Charges: {prediction[0]:.2f}"

    return render_template_string(html, result=result)

if __name__ == '__main__':
    app.run(debug=True)
