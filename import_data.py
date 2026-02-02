import pandas as pd
from sqlalchemy import create_engine

DB_USER = "postgres"
DB_PASSWORD = "5206"
DB_NAME = "movies_recommender"
DB_HOST = "localhost"
DB_PORT = "5432"

engine = create_engine(
    f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)


def load_data():

    print("📂 Wczytywanie plików CSV...")
    movies_df = pd.read_csv("data/movies.csv")
    ratings_df = pd.read_csv("data/ratings.csv")

    try:
        tags_df = pd.read_csv("data/tags.csv")
    except FileNotFoundError:
        tags_df = None
        print("⚠ Brak pliku tags.csv — pomijam wczytywanie tagów.")

    print("✔ Pliki zostały wczytane.")


    # ---------- 2. USERS ----------
    print("👥 Ładowanie użytkowników...")

    users_df = pd.DataFrame({"user_id": ratings_df["userId"].unique()})

    with engine.begin() as conn:
        users_df.to_sql("users", conn, if_exists="append", index=False)

    print("🎬 Ładowanie filmów...")

    movies_clean = movies_df.rename(columns={"movieId": "movie_id"})[["movie_id", "title"]]
    movies_clean["year"] = (
        movies_clean["title"].str.extract(r"\((\d{4})\)").astype("float").astype("Int64")
    )

    with engine.begin() as conn:
        movies_clean.to_sql("movies", conn, if_exists="append", index=False)

    print("🏷️ Ładowanie gatunków i powiązań...")

    all_genres = set()
    for gs in movies_df["genres"]:
        for g in gs.split("|"):
            if g != "(no genres listed)":
                all_genres.add(g)

    genres_df = pd.DataFrame({"name": sorted(all_genres)})

    with engine.begin() as conn:
        genres_df.to_sql("genres", conn, if_exists="append", index=False)

        genres_table = pd.read_sql("SELECT genre_id, name FROM genres", conn)
        name_to_id = dict(zip(genres_table["name"], genres_table["genre_id"]))

    movie_genres_rows = []
    for _, row in movies_df.iterrows():
        movie_id = row["movieId"]
        for g in row["genres"].split("|"):
            if g != "(no genres listed)":
                movie_genres_rows.append({
                    "movie_id": movie_id,
                    "genre_id": name_to_id[g]
                })

    movie_genres_df = pd.DataFrame(movie_genres_rows)

    with engine.begin() as conn:
        movie_genres_df.to_sql("movie_genres", conn, if_exists="append", index=False)

    print("⭐ Ładowanie ocen...")

    ratings_clean = ratings_df.rename(columns={
        "userId": "user_id",
        "movieId": "movie_id",
        "timestamp": "rated_at"
    })

    ratings_clean["rated_at"] = pd.to_datetime(
        ratings_clean["rated_at"], unit="s"
    )

    with engine.begin() as conn:
        ratings_clean.to_sql("ratings", conn, if_exists="append", index=False)

    if tags_df is not None:
        print("🏷️ Ładowanie tagów...")

        tags_clean = tags_df.rename(columns={
            "userId": "user_id",
            "movieId": "movie_id",
            "timestamp": "tagged_at"
        })

        tags_clean["tagged_at"] = pd.to_datetime(
            tags_clean["tagged_at"], unit="s"
        )

        with engine.begin() as conn:
            tags_clean.to_sql("tags", conn, if_exists="append", index=False)

    print("==========================================")
    print("✅ Dane MovieLens zostały pomyślnie załadowane do PostgreSQL!")
    print("==========================================")


if __name__ == "__main__":
    load_data()
