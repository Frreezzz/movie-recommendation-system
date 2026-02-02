import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from database import engine


def _load_ratings_matrix():

    ratings = pd.read_sql("SELECT user_id, movie_id, rating FROM ratings", engine)

    user_item_matrix = ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating"
    )

    return user_item_matrix


def recommend_for_user_cf(user_id: int, top_n: int = 10, min_sim: float = 0.1) -> pd.DataFrame:


    user_item = _load_ratings_matrix()

    if user_id not in user_item.index:
        raise ValueError(f"Użytkownik o id={user_id} nie istnieje w bazie.")

    ratings_filled = user_item.fillna(0.0)

    similarity_matrix = cosine_similarity(ratings_filled)
    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=ratings_filled.index,
        columns=ratings_filled.index,
    )

    sim_scores = similarity_df.loc[user_id]

    sim_scores = sim_scores[sim_scores.index != user_id]
    sim_scores = sim_scores[sim_scores > min_sim]

    if sim_scores.empty:
        raise ValueError(f"Brak wystarczająco podobnych użytkowników dla user_id={user_id}.")

    similar_users_ratings = user_item.loc[sim_scores.index]

    user_rated_movies = user_item.loc[user_id]
    user_seen = user_rated_movies[~user_rated_movies.isna()].index

    candidate_ratings = similar_users_ratings.drop(columns=user_seen, errors="ignore")

    weights = sim_scores.values.reshape(-1, 1)  # (num_sim_users, 1)
    weighted_ratings = np.nan_to_num(candidate_ratings.values) * weights

    sum_weights = ( (~candidate_ratings.isna()).values * weights ).sum(axis=0)

    sum_weighted_ratings = weighted_ratings.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        predicted = np.divide(sum_weighted_ratings, sum_weights)
        predicted[sum_weights == 0] = 0.0

    movie_ids = candidate_ratings.columns
    predicted_series = pd.Series(predicted, index=movie_ids, name="predicted_rating")

    predicted_series = predicted_series[predicted_series > 0]

    top_recs = predicted_series.sort_values(ascending=False).head(top_n)

    result = top_recs.reset_index()
    result.columns = ["movie_id", "predicted_rating"]

    movies = pd.read_sql(
        "SELECT movie_id, title FROM movies WHERE movie_id = ANY(%(ids)s)",
        engine,
        params={"ids": list(result["movie_id"])}
    )

    result = result.merge(movies, on="movie_id", how="left")

    result = result[["movie_id", "title", "predicted_rating"]]

    return result


if __name__ == "__main__":
    test_user_id = 1
    print(f"=== Rekomendacje CF (user-based) dla użytkownika {test_user_id} ===")
    df_recs = recommend_for_user_cf(test_user_id, top_n=10)
    print(df_recs.to_string(index=False))
