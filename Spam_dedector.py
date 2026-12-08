from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

spam = [
    "Win a free iPhone now, click this link",
    "Congratulations! You won 1 lakh rupees, claim now",
    "Get cheap loans instantly, no documents needed",
    "Limited offer! Buy one get one free today only",
    "Your account is blocked, verify now to avoid suspension",
    "Free recharge offer, click here to claim",
    "You have been selected for a lottery prize, send details",
    "Earn 50000 per month from home, join now",
    "Exclusive discount just for you, order now",
    "Urgent! Claim your reward before it expires",
]
ham = [
    "Hi, are we meeting at college tomorrow?",
    "Please send me the assignment notes",
    "Happy birthday! Have a great day",
    "Call me when you reach home",
    "The class is postponed to Monday",
    "Can you share the project report?",
    "Let's have lunch at 1 pm",
    "Thanks for helping me with the lab record",
    "Amma said to come home early today",
    "Don't forget the exam hall ticket tomorrow",
]

messages = spam + ham
labels = [1] * len(spam) + [0] * len(ham)   # 1 = spam, 0 = not spam

# Text -> numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.25, random_state=42, stratify=labels
)

# Train the model
model = MultinomialNB()
model.fit(X_train, y_train)

print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# Try your own messages
while True:
    text = input("Enter a message (or 'quit'): ")
    if text.lower() == "quit":
        break
    result = model.predict(vectorizer.transform([text]))[0]
    print("SPAM" if result == 1 else "NOT SPAM")