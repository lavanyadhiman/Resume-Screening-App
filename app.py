# app.py

import streamlit as st
import pickle
from docx import Document
import PyPDF2
import re

# Load pre-trained model and TF-IDF vectorizer
svc_model = pickle.load(open('clf.pkl', 'rb'))       # SVM or other ML model
tfidf = pickle.load(open('tfidf.pkl', 'rb'))         # TF-IDF vectorizer
le = pickle.load(open('encoder.pkl', 'rb'))          # LabelEncoder

# Clean the text from resume
def cleanResume(txt):
    cleanText = re.sub(r'http\S+\s', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', '  ', cleanText)
    # Fixed the escape sequence issue - added double backslash for the bracket
    cleanText = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText

# Extract text from PDF
def extract_text_from_pdf(file):
    try:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ''
        for page in pdf_reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return ""

# Extract text from DOCX
def extract_text_from_docx(file):
    try:
        doc = Document(file)
        text = ''
        for paragraph in doc.paragraphs:
            text += paragraph.text + '\n'
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {str(e)}")
        return ""

# Extract text from TXT
def extract_text_from_txt(file):
    try:
        return file.read().decode("utf-8")
    except Exception as e:
        st.error(f"Error reading TXT: {str(e)}")
        return ""

# Handle file upload and format
def handle_file_upload(uploaded_file):
    file_extension = uploaded_file.name.split('.')[-1].lower()
    if file_extension == 'pdf':
        return extract_text_from_pdf(uploaded_file)
    elif file_extension == 'docx':
        return extract_text_from_docx(uploaded_file)
    elif file_extension == 'txt':
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")

# Predict category of resume
def pred(input_resume):
    try:
        cleaned_text = cleanResume(input_resume)
        vectorized_text = tfidf.transform([cleaned_text]).toarray()
        predicted_category = svc_model.predict(vectorized_text)
        predicted_category_name = le.inverse_transform(predicted_category)
        return predicted_category_name[0]
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return "Error in prediction"

# Streamlit App
def main():
    st.set_page_config(page_title="Resume Category Predictor", page_icon="📄", layout="wide")
    st.title("📄 Resume Category Prediction App")
    st.markdown("Upload a resume in PDF, TXT, or DOCX format to predict the job category.")

    uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        try:
            resume_text = handle_file_upload(uploaded_file)
            
            if resume_text:
                st.success("Resume text extracted successfully.")

                if st.checkbox("Show extracted text"):
                    st.text_area("Extracted Resume Text", resume_text, height=300)

                st.subheader("Predicted Category")
                category = pred(resume_text)
                st.write(f"This resume belongs to the category: **{category}**")
            else:
                st.error("Could not extract text from the uploaded file.")

        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

if __name__ == "__main__":
    main()