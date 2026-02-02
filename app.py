from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np

from database import engine
from content_based import build_content_model


app = Flask(__name__)


def get_popular_movies(limit: int = 100) -> pd.DataFrame:

    query = """
    SELECT
        m.movie_id,
        m.title,
        COUNT(r.rating) AS rating_count
    FROM movies m
    JOIN ratings r ON r.movie_id = m.movie_id
    GROUP BY m.movie_id, m.title
    ORDER BY rating_count DESC
    LIMIT %(n)s;
    """
    return pd.read_sql(query, engine, params={"n": limit})


@app.route("/", methods=["GET"])
def index():

    popular_df = get_popular_movies(100)
    movies = popular_df.to_dict(orient="records")
    return render_template("index.html", movies=movies)


@app.route("/recommend", methods=["POST"])
def recommend():

    selected_ids = request.form.getlist("movies")

    if not selected_ids:
        return redirect(url_for("index"))

    selected_ids = [int(x) for x in selected_ids]

    movies_df, cosine_sim = build_content_model()

    id_to_index = {int(row.movie_id): idx for idx, row in movies_df.iterrows()}

    valid_ids = [mid for mid in selected_ids if mid in id_to_index]
    if not valid_ids:
        return redirect(url_for("index"))

    indices = [id_to_index[mid] for mid in valid_ids]

    sim_vectors = cosine_sim[indices, :]
    mean_sim = sim_vectors.mean(axis=0)

    for idx in indices:
        mean_sim[idx] = 0.0

    top_n = 20
    ranked_indices = np.argsort(-mean_sim)[:top_n]
    scores = mean_sim[ranked_indices]

    recs_df = movies_df.iloc[ranked_indices][["movie_id", "title"]].copy()
    recs_df["score"] = scores

    liked_df = movies_df[movies_df["movie_id"].isin(valid_ids)][["movie_id", "title"]]

    return render_template(
        "recommendations.html",
        liked_movies=liked_df.to_dict(orient="records"),
        recs=recs_df.to_dict(orient="records"),
    )


if __name__ == "__main__":
    app.run(debug=True)
