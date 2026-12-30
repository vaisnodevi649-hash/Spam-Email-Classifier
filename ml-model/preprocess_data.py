import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("datasets/enron_spam_data.csv")


# selecting Subject and Message columns and replacing missing values with empty strings
df[["Subject", "Message"]] = df[["Subject", "Message"]].fillna("")

# checking whether missing values have been removed
print("Missing subjects:", df["Subject"].isnull().sum())
print("Missing messages:", df["Message"].isnull().sum())

# combining email subject and message into one column
df["email_text"] = df["Subject"] + " " + df["Message"]

# displaying the first 5 combined email texts
print("\nCombined email text:")
print(df["email_text"].head())

# removing emails where both subject and message are empty
df = df[df["email_text"].str.strip() != ""]

# checking the total number of emails after removing empty records
print("\nTotal emails after removing empty records:", len(df))

# converting all email text to lowercase
df["email_text"] = df["email_text"].str.lower()

# displaying the first 5 cleaned email texts
print("\nEmail text after lowercase conversion:")
print(df["email_text"].head())

# removing extra spaces from email text
df["email_text"] = df["email_text"].str.replace(r"\s+", " ", regex=True).str.strip()

# displaying cleaned email text
print("\nEmail text after removing extra spaces:")
print(df["email_text"].head())

# selecting email text as input features
X = df["email_text"]

# selecting spam or ham as target labels
y = df["Spam/Ham"]

# splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,     #Keep 20% for testing
    random_state=42,   #Keep the random split consistent
    stratify=y         #Maintain the Spam/Ham balance
)

# checking the number of training and testing records
print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# creating the TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=5000)

# learning word importance from training emails and converting them into numbers
X_train_tfidf = vectorizer.fit_transform(X_train)

# converting testing emails using the same learned vocabulary
X_test_tfidf = vectorizer.transform(X_test)

# .shape tells us the number of rows and columns.
print("\nTraining data shape after TF-IDF:", X_train_tfidf.shape)
print("Testing data shape after TF-IDF:", X_test_tfidf.shape)

# creating the Multinomial Naive Bayes model
model = MultinomialNB()

# training the model using TF-IDF data and email labels
model.fit(X_train_tfidf, y_train)

# displaying training confirmation
print("\nSpam email classification model trained successfully!")

# predicting spam or ham labels for test emails
y_pred = model.predict(X_test_tfidf)

# calculating model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# displaying precision, recall and F1-score
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# displaying confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# saving the trained model
joblib.dump(model, "ml-model/spam_model.joblib")

# saving the TF-IDF vectorizer
joblib.dump(vectorizer, "ml-model/tfidf_vectorizer.joblib")

print("\nModel and vectorizer saved successfully!")

# checking the number of records in features and labels
print("\nTotal feature records:", len(X))
print("Total target records:", len(y))

# displaying the first 5 labels
print("\nFirst 5 email labels:")
print(y.head())

# checking spam and ham distribution in training data
print("\nTraining label distribution:")
print(y_train.value_counts())

# checking spam and ham distribution in testing data
print("\nTesting label distribution:")
print(y_test.value_counts())
