# importing the required modules
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# loading environment variables from the .env file
load_dotenv()

# getting the database URL from environment variables
database_url = os.getenv("DATABASE_URL")
# checking whether the database URL is available
if not database_url:
    raise ValueError("DATABASE_URL is missing from the .env file")

# creating the SQLAlchemy engine
engine = create_engine(database_url)

# checking whether the database connection is working
with engine.connect() as connection:

    # executing a simple SQL query
    result = connection.execute(text("SELECT 1"))

    # displaying the query result
    print("Database connection successful!")
    print("Query result:", result.fetchone())

    # checking which database user is connected
    result = connection.execute(text("SELECT current_user"))

    print("Connected database user:", result.fetchone())