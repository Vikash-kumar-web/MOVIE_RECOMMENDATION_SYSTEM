# MOVIE RECOMMENDATION SYSTEM 

# This program suggests movies that are similar to a given movie

import pandas as pd          # Used to read and handle movie data
from sklearn.feature_extraction.text import CountVectorizer  # Converts text to numbers
from sklearn.metrics.pairwise import cosine_similarity       # Finds similarity between movies
import os                   # Used to check files in folder

# CHECK FILES 

# Show all files present in the current folder
print("Files in folder:", os.listdir())

# LOAD DATA

# Load movie data from CSV file
movies = pd.read_csv("movies.csv")

# Remove extra spaces from column names
movies.columns = movies.columns.str.strip()
print("Columns found:", movies.columns)

# Keep only title, cast, and crew columns
movies = movies[['title', 'cast', 'crew']]

# Replace missing values with empty text
movies['cast'] = movies['cast'].fillna('')
movies['crew'] = movies['crew'].fillna('')

# Combine cast and crew into one column
movies['tags'] = movies['cast'] + " " + movies['crew']

# Keep only title and tags
movies = movies[['title', 'tags']]

# Reset index so everything stays clean
movies.reset_index(drop=True, inplace=True)

#TEXT TO NUMBER 


# Convert text data into numbers so computer can understand
cv = CountVectorizer(stop_words='english', max_features=5000)
vectors = cv.fit_transform(movies['tags']).toarray()

# FIND SIMILARITY

# Compare every movie with every other movie
similarity = cosine_similarity(vectors)

# RECOMMEND MOVIES 

def recommend(movie):
    # Check if movie name exists
    if movie not in movies['title'].values:
        print("❌ Movie not found")
        return

    # Get index number of the selected movie
    index = movies[movies['title'] == movie].index[0]

    # Get similarity scores for that movie
    distances = similarity[index]

    # Sort movies from most similar to least similar
    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]  # Skip the same movie and take top 5 similar movies

    # Show recommended movies
    print("\n🎬 Recommended Movies:")
    for i in movie_list:
        print("👉", movies.iloc[i[0]].title)

# USER INPUT 

# Show some example movie names
print("\n🎥 Sample Movies:")
print(movies['title'].head(10))

# Ask user to enter movie name
movie_name = input("\nEnter movie name exactly: ")

# Get movie recommendations
recommend(movie_name)

# END 
