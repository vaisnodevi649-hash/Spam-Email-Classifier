from backend.auth import  (
    get_current_user,
    hash_password,
    verify_password,
    create_access_token,
    verify_access_token
)

from backend.database import SessionLocal

password = "TestPassword123"

hashed_password = hash_password(password)

print("Password hashed successfully")

print("Correct password:", verify_password(password, hashed_password))
print("Wrong password:", verify_password("WrongPassword", hashed_password))

print("\nTesting JWT authentication")

token_data = {"sub": "1"}

token = create_access_token(token_data)

print("JWT created successfully")

decoded_token = verify_access_token(token)

print("Valid token:", decoded_token)
db = SessionLocal()

current_user = get_current_user(token, db)

print("Current user:", current_user.name)

db.close()

invalid_token = verify_access_token("invalid.token.value")

print("Invalid token:", invalid_token)