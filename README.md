# Resume Screening App

A machine learning-powered application for automatic resume categorization and screening.

## Features

- Cleans and preprocesses resume text
- Vectorizes resumes using TF-IDF
- Trains multiple classifiers (SVC, KNN, Random Forest, etc.)
- Predicts resume category from raw text via a REST API
![input](image1.png)
![Result](image2.png)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/lavanyadhiman/Resume-Screening-App.git
   cd Resume-Screening-App
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Train the model:
   Open and run the notebook:
   ```
   analysis.ipynb
   ```

4. Start the prediction API:
   ```bash
   python app.py
   ```

## Project Structure

```
Resume-Screening-App/
│
├── analysis.ipynb        # Data exploration, training, and model serialization
├── app.py                # Flask API for predictions
├── requirements.txt      # Required Python packages
└── README.md             # Project overview
```

## Model Files

Due to GitHub file size limitations, trained model files such as `clf.pkl`, `tfidf.pkl`, and `encoder.pkl` are not included.  
Please download them from external storage and place them in the project root directory.

## API Usage Example

Send a POST request to `/predict` with raw resume text in JSON format:

**Request:**
```json
POST /predict
Content-Type: application/json

{
  "resume": "Experienced data scientist with expertise in Python, ML, and data visualization..."
}
```

**Response:**
```json
{
  "category": "Data Science"
}
```

## Sample app.py Overview

```python
from flask import Flask, request, jsonify
import pickle
import re

app = Flask(__name__)

# Load model and preprocessing objects
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
clf = pickle.load(open('clf.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

def cleanResume(txt):
    cleanText = re.sub('http\\S+\\s', ' ', txt)
    cleanText = re.sub('RT|cc', ' ', cleanText)
    cleanText = re.sub('#\\S+\\s', ' ', cleanText)
    cleanText = re.sub('@\\S+', '  ', cleanText)
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub('\\s+', ' ', cleanText)
    return cleanText

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    resume_text = data.get('resume', '')
    cleaned_text = cleanResume(resume_text)
    vectorized_text = tfidf.transform([cleaned_text]).toarray()
    pred_category = clf.predict(vectorized_text)
    category_name = le.inverse_transform(pred_category)[0]
    return jsonify({'category': category_name})

if __name__ == '__main__':
    app.run(debug=True)
```
