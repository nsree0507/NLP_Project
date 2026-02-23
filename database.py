from pymongo import MongoClient

# Connect to MongoDB (local)
client = MongoClient("mongodb://localhost:27017/")

# Create database
db = client["medical_reports_db"]

# Create collection
collection = db["reports"]