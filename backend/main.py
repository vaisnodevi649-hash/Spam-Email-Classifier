import joblib
from fastapi import FastAPI, HTTPException
#Defines the format of incoming data
from pydantic import BaseModel
from backend.database import Base, engine
from backend.models.user import User

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Spam Email Classifier")

# defining the email data that the API will receive
class EmailRequest(BaseModel):
    email_text: str

# loading the saved trained Naive Bayes model and the TF-IDF vectorizer
model = joblib.load("ml-model/spam_model.joblib")
vectorizer = joblib.load("ml-model/tfidf_vectorizer.joblib")

# creating an endpoint to check whether an email is spam or ham
@app.post("/predict")
def predict_email(request: EmailRequest):
    if not request.email_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Email text cannot be empty"
        )

    email = [request.email_text]
    email_tfidf = vectorizer.transform(email)
    prediction = model.predict(email_tfidf)

    return {"prediction": prediction[0]}