import joblib
from fastapi import FastAPI, HTTPException, Depends
#Defines the format of incoming data
from pydantic import BaseModel
from sqlalchemy.orm import Session
from backend.database import Base, engine, get_db
from backend.models.user import User
from backend.schemas.user import UserCreate, UserResponse, UserLogin
from backend.auth import (hash_password, verify_password, create_access_token, get_current_user)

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

@app.post("/register", response_model=UserResponse)
def register_user(
    request: UserCreate,
    db: Session = Depends(get_db)
):
    existing_user = db.query(User).filter(
        User.email == request.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=409,
            detail="Email already registered"
        )
    hashed_password = hash_password(request.password)


    new_user = User(
        name=request.name,
        email=request.email,
        hashed_password=hashed_password
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.post("/login")
def login_user(
    request: UserLogin,
    db: Session = Depends(get_db)
):
    user = db.query(User).filter(
        User.email == request.email
    ).first()
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )
    if not verify_password(request.password, user.hashed_password):
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password"
        )
    access_token = create_access_token(
        data={"sub": str(user.id)}
    )
    return {
        "access_token": access_token,
        "token_type": "bearer"
    }

@app.get("/me", response_model=UserResponse)
def read_current_user(
    current_user: User = Depends(get_current_user)
):
    return current_user