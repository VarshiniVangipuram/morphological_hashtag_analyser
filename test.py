from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Define sample training data
TRAINING_DATA = {
    "hashtags": [
        "ArtificialIntelligence", "DigitalMarketing", "HealthyLiving", 
        "TechNews", "StartupLife", "DataScience", "UXDesign", 
        "ClimateChange", "FinancialFreedom", "FitnessMotivation",
        "RemoteWork", "CyberSecurity", "EcommerceTips", "ContentCreation",
        "PersonalBrand", "MachineLearning", "CloudComputing", "DevOps",
        "SocialMediaMarketing", "Investing", "NutritionTips", "MentalHealth",
        "ProductManagement", "WomenInTech", "SustainableBusiness", "CryptoNews",
        "BlockchainTechnology", "VRGaming", "PhotographyTips", "CareerGrowth"
    ],
    "domains": [
        "AI", "Marketing", "Health", "Technology", "Startup",
        "Data", "UX", "Sustainability", "Finance", "Sports",
        "Business", "Cybersecurity", "Ecommerce", "Marketing", 
        "Business", "AI", "Cloud", "DevOps", "SocialMedia", 
        "Finance", "Health", "Health", "Business", "Technology",
        "Sustainability", "Crypto", "Blockchain", "Gaming", 
        "Photography", "Career"
    ]
}

# Load hashtags and labels
X = TRAINING_DATA['hashtags']
y = TRAINING_DATA['domains']

# Train-test split (70% train, 30% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Create model pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
    ('clf', MultinomialNB())
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate
print(f"Accuracy Score: {accuracy_score(y_test, y_pred):.2f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred, labels=list(set(y)))
df_cm = pd.DataFrame(conf_matrix, index=list(set(y)), columns=list(set(y)))

plt.figure(figsize=(10, 8))
sns.heatmap(df_cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.ylabel("Actual Domain")
plt.xlabel("Predicted Domain")
plt.tight_layout()
plt.show()
