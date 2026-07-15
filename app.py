import streamlit as st
from hybrid import hybrid_recommend

st.set_page_config(
    page_title="Hybrid Music Recommender",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 Hybrid Music Recommendation System")

song = st.text_input("Song")

artist = st.text_input("Artist (Optional)")

top_n = st.slider(
    "Recommendations",
    5,
    20,
    10
)

if st.button("Recommend"):

    result = hybrid_recommend(
        song_name=song,
        artist_name=artist if artist else None,
        top_n=top_n
    )

    if len(result) == 0:
        st.warning("No recommendations found.")
    else:
        st.dataframe(result)