import joblib
from fastapi import FastAPI
#Defines the format of incoming data
from pydantic import BaseModel

# creating the FastAPI application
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

    # getting the email text from the request
    email = [request.email_text]

    # converting the email into numerical features
    email_tfidf = vectorizer.transform(email)

    # predicting the email category
    prediction = model.predict(email_tfidf)

    # sending the prediction back to the user
    return {"prediction": prediction[0]}