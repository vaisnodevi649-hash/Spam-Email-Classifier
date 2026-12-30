import pandas as pd

# reading the CSV dataset and Storing the loaded data in df
df = pd.read_csv("datasets/enron_spam_data.csv")

#len(df) counts the total number of rows(emails) in the df
print("Total number of emails:", len(df))

# showing first 5 rows
print(df.head())

#df["Spam/Ham"] selects the label column.
#value_counts() counts how many times each category appears.
print("\nSpam and Ham email count:")
print(df["Spam/Ham"].value_counts())

# checking missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# checking duplicate rows
print("\nTotal duplicate rows:", df.duplicated().sum())

# checking missing subjects
print("\nMissing subjects:", df["Subject"].isnull().sum())

# checking missing message bodies
print("Missing messages:", df["Message"].isnull().sum())

# checking emails where both subject and message are missing
print("Emails missing both:", df[["Subject", "Message"]].isnull().all(axis=1).sum())

# checking the unique categories in the label column
print("\nUnique email labels:")
print(df["Spam/Ham"].unique())