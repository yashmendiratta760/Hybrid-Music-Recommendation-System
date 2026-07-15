import pickle
import pandas as pd
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches
import warnings

warnings.filterwarnings('ignore')

# -------- Content Based --------
with open("content/songs_df.pkl", "rb") as f:
    songs_df = pickle.load(f)

with open("content/tfIdf_matrix.pkl", "rb") as f:
    tfidf_matrix = pickle.load(f)

with open("content/tfIdf.pkl", "rb") as f:
    tfidf = pickle.load(f)

# -------- Collaborative --------
with open("collab/final_df_checkpoint.pkl", "rb") as f:
    final_df = pickle.load(f)

with open("collab/track_sim_df.pkl", "rb") as f:
    track_sim_df = pickle.load(f)

with open("collab/pivot.pkl", "rb") as f:
    pivot = pickle.load(f)



def normalize(name):
    if pd.isna(name):
        return ""

    name = str(name).lower()
    name = re.sub(r"\(.*?\)", "", name)
    name = re.sub(r"\[.*?\]", "", name)
    name = re.sub(r"[^a-z0-9 ]", "", name)
    name = " ".join(name.split())
    return name



def content_recommend(song_name, artist_name=None, top_n=10):

    songs_df["track_key"] = songs_df["track_name"].apply(normalize)

    matches = songs_df[songs_df["track_key"] == normalize(song_name)]

    if artist_name is not None:
        matches = matches[
            matches["artists"].str.lower() == artist_name.lower()
        ]

    if matches.empty:
        return pd.DataFrame(
            columns=["track_name", "artists", "content_score"]
        )

    idx = matches.index[0]

    similarity = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    indices = similarity.argsort()[::-1]

    rec = songs_df.iloc[indices][["track_name", "artists"]].copy()
    rec["content_score"] = similarity[indices]

    # Remove the queried song
    rec = rec[
        ~(
            (rec["track_name"] == matches.iloc[0]["track_name"]) &
            (rec["artists"] == matches.iloc[0]["artists"])
        )
    ]

    return rec.head(top_n)


def find_track_key(track_name, artist_name=None):
    """
    Look up the correct track_key using just the track name.
    If multiple artists have a song with that name, either:
    - use artist_name to disambiguate, or
    - return all matches so the user/caller can pick
    """
    matches = final_df[final_df['track_name'].str.lower() == track_name.lower()]
    matches = matches.drop_duplicates(subset='track_key')
    
    if matches.empty:
        return None
    
    if artist_name:
        artist_match = matches[matches['artist_name'].str.lower() == artist_name.lower()]
        if not artist_match.empty:
            return artist_match['track_key'].iloc[0]
    
    if len(matches) == 1:
        return matches['track_key'].iloc[0]
    
    # Multiple matches, no artist given — return options instead of guessing
    return matches[['track_key', 'artist_name']]


def collab_recommend(track_name, artist_name=None, top_n=10):

    result = find_track_key(track_name, artist_name)

    if result is None:
        print(f"No track found matching '{track_name}'")
        return pd.DataFrame(columns=["track_name", "artist_name", "collab_score"])

    if isinstance(result, pd.DataFrame):
        print("Multiple matches found:")
        print(result)
        return pd.DataFrame(columns=["track_name", "artist_name", "collab_score"])

    track_key = result

    if track_key not in track_sim_df.columns:
        return pd.DataFrame(columns=["track_name", "artist_name", "collab_score"])

    # Similarity scores
    similar_scores = (
        track_sim_df[track_key]
        .sort_values(ascending=False)
        .iloc[1:top_n+1]
    )

    # Fetch metadata
    matches = (
        final_df[final_df["track_key"].isin(similar_scores.index)]
        .drop_duplicates(subset="track_key")
        .set_index("track_key")
        .reindex(similar_scores.index)
    )

    # Add similarity score
    matches["collab_score"] = similar_scores.values

    return matches.reset_index()[[
        "track_name",
        "artist_name",
        "collab_score"
    ]]

# def collab_recommend(song_name, top_n=30):

#     all_tracks = list(track_sim_df.index)

#     match = get_close_matches(song_name, all_tracks, n=1, cutoff=0.4)

#     if not match:
#         return pd.DataFrame(columns=["track_name", "collab_score"])

#     actual_song = match[0]

#     print(f"Collaborative matched: {actual_song}")

#     scores = track_sim_df.loc[actual_song]

#     rec = (
#         scores.sort_values(ascending=False)
#         .iloc[1:top_n+1]
#         .reset_index()
#     )

#     rec.columns = ["track_name", "collab_score"]

#     return rec



def hybrid_recommend(song_name,
                     top_n=10,
                     artist_name=None,
                     content_weight=0.5,
                     collab_weight=0.5):

    content = content_recommend(song_name,artist_name, 50)
    collab = collab_recommend(song_name, artist_name,top_n=50)

    if len(content) > 0:
        content["content_score"] /= content["content_score"].max()

    if len(collab) > 0:
        collab["collab_score"] /= collab["collab_score"].max()

    content["key"] = content["track_name"].apply(normalize)
    collab["key"] = collab["track_name"].apply(normalize)

    merged = pd.merge(
        content,
        collab,
        on="key",
        how="outer",
        suffixes=("_content", "_collab")
    )

    merged["track_name"] = merged["track_name_content"].combine_first(
        merged["track_name_collab"]
    )

    merged["content_score"] = merged["content_score"].fillna(0)
    merged["collab_score"] = merged["collab_score"].fillna(0)

    merged["hybrid_score"] = (
    0.6 * merged["content_score"] +
    0.4 * merged["collab_score"]
    )

# Bonus if both recommend the song
    merged["hybrid_score"] += (
        (merged["content_score"] > 0) &
        (merged["collab_score"] > 0)
    ).astype(int) * 0.2

    merged = merged.sort_values(
        by="hybrid_score",
        ascending=False
    )

    merged = merged.drop_duplicates(subset=["track_name"])

    return merged[
        ["track_name",
         "content_score",
         "collab_score",
         "hybrid_score"]
    ].head(top_n)



def search_song(song):

    key = normalize(song)

    print("\nCONTENT DATASET")

    content = songs_df[
        songs_df["track_name"].apply(normalize).str.contains(key)
    ]["track_name"].unique()

    for i in content[:10]:
        print(i)

    print("\nCOLLAB DATASET")

    collab = []

    for s in track_sim_df.index:
        if key in normalize(s):
            collab.append(s)

    for i in collab[:10]:
        print(i)



song = "Do You Know"
artist = "Diljit Dosanjh"

print("Searching...\n")

search_song(song)

print("\nTop Hybrid Recommendations\n")

recommendations = hybrid_recommend(
    song,
    top_n=10,
    artist_name=artist,
    content_weight=0.5,
    collab_weight=0.5
)

print(recommendations)