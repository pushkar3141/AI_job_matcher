import pandas as pd
import re 
import nltk
import numpy as np
import faiss
import sentence_transformers

import pandas as pd

d = pd.read_csv('/Users/pushkarkhanna/Downloads/archive-3/cleaned_jobs_dataset.csv')

print(d[['positionName']].head(30))
exit()

d = pd.read_csv('/Users/pushkarkhanna/Downloads/cleaned_jobs_dataset.csv')

"""nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('punkt_tab')"""

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Text preprocessing tools

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    # Convert to string if it's not already
    text = str(text.strip())

    # Convert to lowercase
    text = text.lower()

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', '', text)
    
    # Tokenize the text
    tokens = word_tokenize(text)
    
    # Remove stop words and lemmatize the tokens
    processed_tokens = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words and len(word) > 2
        ]
    
    return ' '.join(processed_tokens)


d = pd.read_csv('/Users/pushkarkhanna/Downloads/archive-3/jobs_dataset.csv')
print("Dataset loaded successfully!")

"""print("First 5 rows of the dataset:")
print(d.head())
print("Last 5 rows of the dataset:")
print(d.tail())
print("Dataset shape:")
print(d.shape)
print("Dataset columns:")
print(d.columns)
print("Dataset info:")
print(d.info())
print("Dataset description:")
print(d.describe())
print("Number of missing values in each column:")
print(d.isnull().sum())"""

# Handling missing values

d.drop(columns=['jobType/1', 'jobType/2', 'jobType/3'], inplace=True)

d['salary'] = d['salary'].fillna('Not Disclosed')
print(d['salary'].isnull().sum())

d['jobType/0'] = d['jobType/0'].fillna('unknown')
print(d['jobType/0'].isnull().sum())

d['externalApplyLink'] = d['externalApplyLink'].fillna('unknown')
print(d['externalApplyLink'].isnull().sum())

"""print("Dataset info after handling missing values:")
d.info()"""

# Preprocess the 'description' column
d['clean_description'] = d['description'].apply(preprocess_text)
print("Text preprocessing completed!")

d.drop(columns=['description'], inplace=True)

# Save the cleaned dataset to a new CSV file
"""d.to_csv('/Users/pushkarkhanna/Downloads/archive-3/cleaned_jobs_dataset.csv', index=False)
print("Cleaned dataset saved successfully!")"""

# feature engineering and encoding

d['externalApplyLink'] = d['externalApplyLink'].notnull().astype(int)

encoder = LabelEncoder()

d['jobType_encoded'] = encoder.fit_transform(d['jobType/0'])

tfidf_vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf_vectorizer.fit_transform(d['clean_description'])
print("TF-IDF vectorization completed!")

d.info()


