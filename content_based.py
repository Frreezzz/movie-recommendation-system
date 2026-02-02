import pandas as pd
from database import engine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def _load_movie_content() -> pd.DataFrame:

    movies = pd.read_sql(
        "SELECT movie_id, title FROM movies",
        engine
    )

    genres = pd.read_sql(
        """
        SELECT mg.movie_id, g.name AS genre
        FROM movie_genres mg
        JOIN genres g ON g.genre_id = mg.genre_id
        """,
        engine
    )
    genres_text = (
        genres.groupby("movie_id")["genre"]
        .apply(lambda xs: " ".join(xs))
        .reset_index()
    )

    tags = pd.read_sql(
        "SELECT movie_id, tag FROM tags",
        engine
    )
    if not tags.empty:
        tags_text = (
            tags.groupby("movie_id")["tag"]
            .apply(lambda xs: " ".join(map(str, xs)))
            .reset_index()
        )
    else:
        tags_text = pd.DataFrame(columns=["movie_id", "tag"])

    df = movies.merge(genres_text, on="movie_id", how="left")
    df = df.merge(tags_text, on="movie_id", how="left")

    df["genre"] = df["genre"].fillna("")
    df["tag"] = df["tag"].fillna("")

    df["content"] = df["genre"] + " " + df["tag"]

    return df


def build_content_model():

    movies_df = _load_movie_content()

    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=5000
    )

    tfidf_matrix = tfidf.fit_transform(movies_df["content"])

    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

    return movies_df, cosine_sim


def recommend_similar_by_movie_id(
    movie_id: int,
    top_n: int = 10
) -> pd.DataFrame:
    movies_df, cosine_sim = build_content_model()

    id_to_index = {
        row.movie_id: idx
        for idx, row in movies_df.iterrows()
    }

    if movie_id not in id_to_index:
        raise ValueError(f"Film o id={movie_id} nie istnieje w bazie.")

    idx = id_to_index[movie_id]

    sim_scores = list(enumerate(cosine_sim[idx]))

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    sim_scores = sim_scores[1 : top_n + 1]

    movie_indices = [i for i, score in sim_scores]
    scores = [score for i, score in sim_scores]

    result = movies_df.iloc[movie_indices][["movie_id", "title"]].copy()
    result["similarity"] = scores

    return result


def recommend_similar_by_title(
    title_substring: str,
    top_n: int = 10
) -> pd.DataFrame:
    movies_df = _load_movie_content()

    matches = movies_df[
        movies_df["title"].str.contains(title_substring, case=False, na=False)
    ]

    if matches.empty:
        raise ValueError(f"Nie znaleziono filmu z tytułem zawierającym: {title_substring!r}")

    movie_id = int(matches.iloc[0]["movie_id"])
    print(f"Wybrany film bazowy: {matches.iloc[0]['title']} (id={movie_id})")

    return recommend_similar_by_movie_id(movie_id, top_n=top_n)


if __name__ == "__main__":
    base_title = "Matrix"
    print(f"\n=== Filmy podobne do: {base_title!r} ===")
    df_similar = recommend_similar_by_title(base_title, top_n=10)
    print(df_similar.to_string(index=False))
