# using joblib to load the saved model
import joblib

# loading the saved spam detection model(trained Naive Bayes model)
model = joblib.load("ml-model/spam_model.joblib")

# loading the saved TF-IDF vectorizer used during training
vectorizer = joblib.load("ml-model/tfidf_vectorizer.joblib")


# adding a sample email to check the model
# adding a normal email for testing
email = ["Hi John, the team meeting is scheduled for tomorrow at 10 AM. Please review the project report before the meeting."]

# converting the email into numbers using the saved vectorizer
email_tfidf = vectorizer.transform(email)

# checking whether the email is spam or ham
prediction = model.predict(email_tfidf)

# showing the email and its predicted category
print("Email:", email[0])
print("Prediction:", prediction[0])