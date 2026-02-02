import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from database import engine


def _load_ratings_matrix():

    ratings = pd.read_sql("SELECT user_id, movie_id, rating FROM ratings", engine)

    user_ids = sorted(ratings["user_id"].unique())
    movie_ids = sorted(ratings["movie_id"].unique())

    user_index = {u: i for i, u in enumerate(user_ids)}
    movie_index = {m: j for j, m in enumerate(movie_ids)}

    R = np.zeros((len(user_ids), len(movie_ids)), dtype=np.float32)

    for row in ratings.itertuples(index=False):
        i = user_index[row.user_id]
        j = movie_index[row.movie_id]
        R[i, j] = row.rating

    return R, user_ids, movie_ids


def build_svd_model(n_components: int = 20):

    R, user_ids, movie_ids = _load_ratings_matrix()

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    U = svd.fit_transform(R)           # [num_users, k]
    S = svd.singular_values_          # [k]
    Vt = svd.components_              # [k, num_movies]


    R_hat = np.dot(U, np.dot(np.diag(S), Vt))

    return R_hat, user_ids, movie_ids


def recommend_for_user_svd(user_id: int, top_n: int = 10) -> pd.DataFrame:

    R_hat, user_ids, movie_ids = build_svd_model(n_components=20)

    if user_id not in user_ids:
        raise ValueError(f"Użytkownik o id={user_id} nie istnieje w bazie.")


    user_idx = user_ids.index(user_id)
    user_predictions = R_hat[user_idx]

    ratings = pd.read_sql(
        "SELECT movie_id FROM ratings WHERE user_id = %(uid)s",
        engine,
        params={"uid": user_id},
    )
    seen_movie_ids = set(ratings["movie_id"].tolist())

    recs = []
    for movie_id, pred in zip(movie_ids, user_predictions):
        if movie_id not in seen_movie_ids:
            recs.append((movie_id, float(pred)))

    recs.sort(key=lambda x: x[1], reverse=True)
    recs = recs[:top_n]

    if not recs:
        raise ValueError("Brak rekomendacji – użytkownik ocenił prawie wszystkie filmy?")

    result = pd.DataFrame(recs, columns=["movie_id", "predicted_rating"])

    movies = pd.read_sql(
        "SELECT movie_id, title FROM movies WHERE movie_id = ANY(%(ids)s)",
        engine,
        params={"ids": list(result["movie_id"])},
    )

    result = result.merge(movies, on="movie_id", how="left")
    result = result[["movie_id", "title", "predicted_rating"]]

    return result


if __name__ == "__main__":
    test_user_id = 1
    print(f"=== Rekomendacje SVD dla użytkownika {test_user_id} ===")
    df_recs = recommend_for_user_svd(test_user_id, top_n=10)
    print(df_recs.to_string(index=False))
