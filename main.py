import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from nlp.preprocessing import clean_text
from models.ml_model import train_model
from models.bert_model import BERTModel
from database import collection

# =========================
# INSERT CSV INTO MONGODB (ONLY IF EMPTY)
# =========================
if collection.count_documents({}) == 0:
    print("Inserting data into MongoDB...")

    df_csv = pd.read_csv("data/mtsamples.csv")
    df_csv = df_csv[['description', 'medical_specialty']]
    df_csv.dropna(inplace=True)

    for _, row in df_csv.iterrows():
        collection.insert_one({
            "text": str(row["description"]),
            "label": str(row["medical_specialty"])
        })

    print("Data inserted successfully!")
else:
    print("Data already exists in MongoDB.")

# =========================
# LOAD DATA FROM MONGODB
# =========================
data = list(collection.find({}, {"_id": 0}))
df = pd.DataFrame(data)

print("Total records loaded from MongoDB:", len(df))

# =========================
# CLEAN TEXT
# =========================
df["text"] = df["text"].apply(clean_text)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.2,
    random_state=42
)

# =========================
# TRAIN BASELINE MODEL
# =========================
print("\nTraining TF-IDF + Logistic Regression Model...\n")

model, vectorizer = train_model(X_train, y_train)

# =========================
# EVALUATE BASELINE MODEL
# =========================
X_test_vec = vectorizer.transform(X_test)
y_pred = model.predict(X_test_vec)

print("Baseline Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))

# =========================
# BERT ZERO-SHOT MODEL
# =========================
print("\nSwitching to BERT Zero-Shot Model...\n")

bert = BERTModel()

# All possible labels
labels = list(set(df["label"]))

# =========================
# USER INPUT LOOP
# =========================
while True:
    text = input("\nEnter medical report (type 'exit' to stop): ")

    if text.lower() == "exit":
        break

    text_cleaned = clean_text(text)

    prediction = bert.predict(text_cleaned, labels)

    print("Predicted Category:", prediction)

    # Save prediction to MongoDB
    collection.insert_one({
        "text": text,
        "label": "User Input",
        "predicted_label": prediction
    })