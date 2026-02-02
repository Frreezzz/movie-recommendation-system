import pandas as pd
from database import engine

def top_popular_movies(n=10):
    """
    Najpopularniejsze filmy.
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
    print(f"\n=== TOP {n} najpopularniejszych filmów (po liczbie ocen) ===")
    print(df.to_string(index=False))


def top_best_rated_movies(n=10, min_votes=50):
    """
    Najwyżej oceniane filmy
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
    print(f"\n=== TOP {n} najwyżej ocenianych filmów (min {min_votes} ocen) ===")
    print(df.to_string(index=False))


def top_active_users(n=10):
    """
    Użytkownicy z największą liczbą ocen.
    """
    query = """
    SELECT
        u.user_id,
        COUNT(r.rating) AS rating_count
    FROM users u
    JOIN ratings r ON r.user_id = u.user_id
    GROUP BY u.user_id
    ORDER BY rating_count DESC
    LIMIT %(n)s;
    """
    df = pd.read_sql(query, engine, params={"n": n})
    print(f"\n=== TOP {n} użytkowników z największą liczbą ocen ===")
    print(df.to_string(index=False))


def rating_distribution():
    """
    Rozkład ocen.
    """
    query = """
    SELECT
        rating,
        COUNT(*) AS count
    FROM ratings
    GROUP BY rating
    ORDER BY rating;
    """
    df = pd.read_sql(query, engine)
    print("\n=== Rozkład ocen (rating -> count) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    top_popular_movies(10)
    top_best_rated_movies(10, min_votes=50)
    top_active_users(10)
    rating_distribution()
