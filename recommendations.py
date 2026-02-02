import pandas as pd
from database import engine


def recommend_top_popular(n: int = 10) -> pd.DataFrame:
    """
    Proste rekomendacje:
    Zwraca Top-N najpopularniejszych filmów na podstawie liczby ocen.
    """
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
    df = pd.read_sql(query, engine, params={"n": n})
    return df


def recommend_top_rated(n: int = 10, min_votes: int = 50) -> pd.DataFrame:
    """
    Proste rekomendacje:
    Zwraca Top-N najwyżej ocenianych filmów (średnia ocen),
    z warunkiem minimalnej liczby ocen (min_votes).
    """
    query = """
    SELECT
        m.movie_id,
        m.title,
        COUNT(r.rating) AS rating_count,
        AVG(r.rating) AS avg_rating
    FROM movies m
    JOIN ratings r ON r.movie_id = m.movie_id
    GROUP BY m.movie_id, m.title
    HAVING COUNT(r.rating) >= %(min_votes)s
    ORDER BY avg_rating DESC, rating_count DESC
    LIMIT %(n)s;
    """
    df = pd.read_sql(query, engine, params={"n": n, "min_votes": min_votes})
    return df


if __name__ == "__main__":
    print("=== Proste rekomendacje: TOP 10 najpopularniejszych ===")
    print(recommend_top_popular(10).to_string(index=False))

    print("\n=== Proste rekomendacje: TOP 10 najwyżej ocenianych (min 50 ocen) ===")
    print(recommend_top_rated(10, min_votes=50).to_string(index=False))
