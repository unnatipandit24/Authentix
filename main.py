from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import joblib
import re
import nltk
from fastapi import UploadFile, File
from PIL import Image
import pytesseract
from nltk.corpus import stopwords

# DOWNLOAD STOPWORDS

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
fake_keywords = [
    
    "best",
    "must buy",
    "amazing",
    "excellent",
    "perfect",
    "100%",
    "life changing",
    "highly recommended",
    "wonderful",
    "awesome",
    "good"
]

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# LOAD MODEL + VECTORIZER

model = joblib.load("fake_review_model.pkl")

vectorizer = joblib.load("tfidf_vectorizer.pkl")

print("Model Loaded Successfully!")

# CREATE FASTAPI APP

app = FastAPI()
app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"],
)
# REQUEST MODEL

class ReviewRequest(BaseModel):

    review: str

# TEXT CLEANING FUNCTION


def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# HOME ROUTE


@app.get("/")

def home():

    return {
        "message":
        "Fake Review Detection API Running!"
    }

# PREDICT ROUTE
# Text Review Prediction 
@app.post("/predict")

def predict_review(data: ReviewRequest):

    # GET REVIEW
    review = data.review

    # CLEAN REVIEW
    cleaned_review = clean_text(review)

    # VECTORIZE
    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    # PREDICT
    prediction = model.predict(review_vector)
    review_lower = review.lower()

    fake_score = 0

    for word in fake_keywords:

       if word in review_lower:
        fake_score += 1

    probability = model.predict_proba(review_vector)
    confidence = round(max(probability[0]) * 100, 2)

    # RESULT
    
    if prediction[0] == 1 or fake_score >= 2:
    
         result = "Fake Review"

         reasons = [
        "Too many promotional words",
        "Suspicious review pattern",
        "Overly positive language detected"
    ]

    else:
         result = "Genuine Review"

         reasons = [
        "Natural writing style detected",
        "Balanced review language",
        "No suspicious patterns found"
    ]

    return {

        "review": review,
        "prediction": result,
        "confidence": confidence,
        "reasons": reasons
    }

# IMAGE REVIEW PREDICTION

@app.post("/predict-image")

async def predict_image(file: UploadFile = File(...)):

    # OPEN IMAGE
    image = Image.open(file.file)

    # EXTRACT TEXT USING OCR
    extracted_text = pytesseract.image_to_string(image)

    # CLEAN TEXT
    cleaned_review = clean_text(extracted_text)

    # VECTORIZE
    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    # PREDICT
    prediction = model.predict(review_vector)
    review_lower = extracted_text.lower()

    fake_score = 0

    for word in fake_keywords:

      if word in review_lower:
        fake_score += 1
        
    probability = model.predict_proba(review_vector)
    confidence = round(max(probability[0]) * 100, 2)


    # RESULT
    if prediction[0] == 1 or fake_score >= 2:
        result = "Fake Review"
        reasons = [
        "Natural writing style detected",
        "Balanced review language",
        "No suspicious patterns found"
    ]
    else:
        result = "Genuine Review"
        reasons = [
        "Natural writing style detected",
        "Balanced review language",
        "No suspicious patterns found"
    ]

    return {

        "extracted_text": extracted_text,
        "prediction": result,
        "confidence": confidence,
        "reasons": reasons
    }

# Voice Review 
@app.post("/predict-voice")

def predict_voice(data: ReviewRequest):

    # GET REVIEW
    review = data.review

    # CLEAN REVIEW
    cleaned_review = clean_text(review)

    # VECTORIZE
    review_vector = vectorizer.transform(
        [cleaned_review]
    )

    # PREDICT
    prediction = model.predict(review_vector)

    review_lower = review.lower()

    fake_score = 0

    for word in fake_keywords:

        if word in review_lower:
            fake_score += 1

    probability = model.predict_proba(review_vector)

    confidence = round(
        max(probability[0]) * 100,
        2
    )

    # RESULT
    if prediction[0] == 1 or fake_score >= 2:

        result = "Fake Review"

        reasons = [
            "Too many promotional words",
            "Suspicious review pattern",
            "Overly positive language detected"
        ]

    else:

        result = "Genuine Review"

        reasons = [
            "Natural writing style detected",
            "Balanced review language",
            "No suspicious patterns found"
        ]

    return {

        "review": review,
        "prediction": result,
        "confidence": confidence,
        "reasons": reasons
    }
# cd authentix
# npm run dev
 # cd C:\Users\DELL\Desktop\AuthentiX
#  uvicorn main:app --reload
    
    
    