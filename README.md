# 📂 Dataset

This project uses two datasets to build a **Hybrid Music Recommendation System** by combining **Collaborative Filtering** and **Content-Based Filtering** techniques.

## 🎵 Datasets Used

### 1. Spotify Million Playlist Dataset
**Purpose:** Collaborative Filtering

The Spotify Million Playlist Dataset contains millions of user-created playlists and is used to capture user listening behavior and song co-occurrence patterns.

#### Usage
- Build user-item interaction matrices
- Train collaborative filtering models
- Analyze playlist similarities
- Learn user listening patterns

---

### 2. `spotify_dataset.csv`
**Purpose:** Content-Based Filtering

This dataset contains Spotify track metadata and audio features that are used to recommend songs based on their musical characteristics.

#### Features Used
- Track Name
- Artist
- Album
- Genre
- Popularity
- Danceability
- Energy
- Loudness
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo
- Duration
- Explicit

#### Usage
- Compute song similarity
- Generate feature vectors
- Build content-based recommendation models
- Analyze musical attributes

---

## 🤝 Hybrid Recommendation Approach

The recommendation system combines both techniques to provide personalized recommendations.

- **Collaborative Filtering** recommends songs based on user interactions and playlist behavior.
- **Content-Based Filtering** recommends songs with similar audio features and metadata.
- **Hybrid Model** combines the outputs of both methods to improve recommendation accuracy and diversity.

