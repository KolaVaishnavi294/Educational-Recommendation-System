import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Educational Recommendation System",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Educational Recommendation System")

st.write(
    "Get personalized course recommendations based on your interests."
)

df = pd.read_csv("courses.csv")

df["features"] = df["Category"] + " " + df["Level"]

cv = CountVectorizer()

matrix = cv.fit_transform(df["features"])

similarity = cosine_similarity(matrix)

course_list = df["Course"].values

selected_course = st.selectbox(
    "Select a course or interest",
    course_list
)

def recommend(course):
    index = df[df["Course"] == course].index[0]

    distances = list(enumerate(similarity[index]))

    courses = sorted(
        distances,
        key=lambda x: x[1],
        reverse=True
    )[1:6]

    recommendations = []

    for i in courses:
        recommendations.append(df.iloc[i[0]]["Course"])

    return recommendations

if st.button("Recommend Courses"):

    results = recommend(selected_course)

    st.subheader("Recommended Courses")

    for course in results:
        st.success(course)