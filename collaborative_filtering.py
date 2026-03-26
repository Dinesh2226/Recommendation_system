"""
collaborative_filtering.py
--------------------------
User-Based Collaborative Filtering using cosine similarity.

Algorithm:
  1. Build a User × Movie rating matrix (missing → 0)
  2. Compute cosine similarity between all user vectors
  3. For a given user, find the K most similar users
  4. Aggregate movies rated highly by neighbours that the target
     user has NOT yet rated → produce ranked recommendations
"""

import pandas as pd
import numpy as np
import pickle
import os
import logging

from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class CollaborativeFilter:
    """
    User-Based Collaborative Filtering recommender.

    Attributes
    ----------
    user_movie_matrix  : DataFrame (userId × movieId), values = ratings
    user_similarity    : ndarray (n_users × n_users)
    user_index         : list of userId values (row order)
    movie_index        : list of movieId values (col order)
    movies_df          : reference movie metadata DataFrame
    """

    def __init__(self, k_neighbours: int = 20):
        """
        Parameters
        ----------
        k_neighbours : number of similar users to consider per recommendation
        """
        self.k_neighbours = k_neighbours
        self.user_movie_matrix = None
        self.user_similarity = None
        self.user_index = None
        self.movie_index = None
        self.movies_df = None

    # ─────────────────────────────────────
    # Fitting
    # ─────────────────────────────────────

    def fit(self, user_movie_matrix: pd.DataFrame,
            movies_df: pd.DataFrame) -> "CollaborativeFilter":
        """
        Build similarity matrix from user-movie interaction matrix.

        Parameters
        ----------
        user_movie_matrix : DataFrame pivoted from ratings
                            (rows=userId, cols=movieId, values=rating, NaN→0)
        movies_df         : movies metadata DataFrame
        """
        self.user_movie_matrix = user_movie_matrix.copy()
        self.user_index = list(user_movie_matrix.index)
        self.movie_index = list(user_movie_matrix.columns)
        self.movies_df = movies_df.copy()

        logger.info(
            f"Computing user-user similarity for "
            f"{len(self.user_index)} users × {len(self.movie_index)} movies…"
        )
        matrix_values = user_movie_matrix.values
        self.user_similarity = cosine_similarity(matrix_values)
        logger.info("CollaborativeFilter fitted.")
        return self

    # ─────────────────────────────────────
    # Recommendation
    # ─────────────────────────────────────

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """
        Recommend top-N movies for a user based on neighbour ratings.

        Parameters
        ----------
        user_id : target user
        n       : number of recommendations

        Returns
        -------
        DataFrame with [movieId, title, genres, predicted_rating]
        """
        self._check_fitted()

        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not found in training data.")

        user_pos = self.user_index.index(user_id)

        # ── find k most similar users (excluding self) ──
        sim_scores = self.user_similarity[user_pos]
        neighbour_positions = np.argsort(sim_scores)[::-1]
        neighbour_positions = [p for p in neighbour_positions if p != user_pos]
        neighbour_positions = neighbour_positions[:self.k_neighbours]

        # ── movies the target user has already rated ──
        user_row = self.user_movie_matrix.iloc[user_pos]
        rated_movies = set(user_row[user_row > 0].index)

        # ── aggregate weighted scores from neighbours ──
        movie_scores: dict = {}
        movie_weight_sum: dict = {}

        for n_pos in neighbour_positions:
            n_sim = sim_scores[n_pos]
            if n_sim <= 0:
                continue
            n_row = self.user_movie_matrix.iloc[n_pos]
            for movie_id, rating in n_row.items():
                if rating > 0 and movie_id not in rated_movies:
                    movie_scores[movie_id] = (
                        movie_scores.get(movie_id, 0) + n_sim * rating
                    )
                    movie_weight_sum[movie_id] = (
                        movie_weight_sum.get(movie_id, 0) + n_sim
                    )

        if not movie_scores:
            logger.warning(
                f"No neighbour-based candidates found for user {user_id}. "
                "Returning empty DataFrame."
            )
            return pd.DataFrame(
                columns=["movieId", "title", "genres", "predicted_rating"]
            )

        # ── normalise to predicted rating ──
        predicted = {
            mid: movie_scores[mid] / movie_weight_sum[mid]
            for mid in movie_scores
        }

        # ── sort and take top-N ──
        sorted_movies = sorted(predicted.items(), key=lambda x: x[1], reverse=True)[:n]

        result_ids   = [m for m, _ in sorted_movies]
        result_preds = [s for _, s in sorted_movies]

        meta = self.movies_df.set_index("movieId")[["title", "genres"]]
        result = pd.DataFrame({
            "movieId": result_ids,
            "predicted_rating": result_preds
        }).merge(meta, left_on="movieId", right_index=True, how="left")

        result = result[["movieId", "title", "genres", "predicted_rating"]]
        result = result.reset_index(drop=True)
        result.index = range(1, len(result) + 1)
        return result

    # ─────────────────────────────────────
    # User profiling helpers
    # ─────────────────────────────────────

    def get_user_top_rated(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """Return the N highest-rated movies for a given user."""
        self._check_fitted()
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not in training data.")

        user_pos = self.user_index.index(user_id)
        row = self.user_movie_matrix.iloc[user_pos]
        top = row[row > 0].sort_values(ascending=False).head(n)

        meta = self.movies_df.set_index("movieId")[["title", "genres"]]
        result = pd.DataFrame({"movieId": top.index, "rating": top.values})
        result = result.merge(meta, left_on="movieId", right_index=True, how="left")
        return result[["movieId", "title", "genres", "rating"]].reset_index(drop=True)

    def get_similar_users(self, user_id: int, k: int = 5) -> list:
        """Return (userId, similarity_score) list for the k most similar users."""
        self._check_fitted()
        if user_id not in self.user_index:
            raise ValueError(f"User {user_id} not in training data.")
        pos = self.user_index.index(user_id)
        sim = self.user_similarity[pos]
        sorted_pos = np.argsort(sim)[::-1]
        results = []
        for p in sorted_pos:
            if p != pos:
                results.append((self.user_index[p], float(sim[p])))
            if len(results) >= k:
                break
        return results

    def get_all_user_ids(self) -> list:
        """Return sorted list of all known user IDs."""
        return sorted(self.user_index)

    # ─────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"CollaborativeFilter saved to {path}")

    @classmethod
    def load(cls, path: str) -> "CollaborativeFilter":
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"CollaborativeFilter loaded from {path}")
        return model

    # ─────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────

    def _check_fitted(self):
        if self.user_similarity is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")


# ─────────────────────────────────────
# Standalone test
# ─────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_preprocessing import load_and_prepare

    data = load_and_prepare("../data")
    cf = CollaborativeFilter(k_neighbours=20).fit(
        data["user_movie_matrix"], data["movies"]
    )

    uid = data["ratings"]["userId"].value_counts().index[0]
    print(f"\n── CF Recommendations for User {uid} ──")
    recs = cf.recommend(uid, n=5)
    print(recs[["title", "genres", "predicted_rating"]].to_string())

    print(f"\n── Top rated by User {uid} ──")
    top = cf.get_user_top_rated(uid, n=5)
    print(top[["title", "rating"]].to_string())