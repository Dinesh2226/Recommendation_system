"""
hybrid_model.py
---------------
Hybrid Recommendation Model that combines Content-Based Filtering (CB)
and Collaborative Filtering (CF) results into a single ranked list.

Combination Strategy (weighted linear fusion):
  hybrid_score = α × cb_score  +  (1 − α) × cf_score

where α ∈ [0, 1] controls how much weight goes to content similarity.

When collaborative data for a user is sparse (cold-start), the model
automatically falls back to pure content-based recommendations.
"""

import pandas as pd
import numpy as np
import pickle
import os
import logging

from content_based import ContentBasedFilter
from collaborative_filtering import CollaborativeFilter

logger = logging.getLogger(__name__)


class HybridRecommender:
    """
    Hybrid recommender combining CB and CF signals.

    Parameters
    ----------
    content_weight  : float  weight for content-based scores  (α)
    cf_weight       : float  weight for collaborative scores  (1−α)
                      If not supplied, cf_weight = 1 − content_weight
    cold_start_threshold : int  minimum number of ratings a user must have
                           before CF is used; otherwise fall back to CB only
    """

    def __init__(
        self,
        content_weight: float = 0.4,
        cf_weight: float = None,
        cold_start_threshold: int = 5,
    ):
        if cf_weight is None:
            cf_weight = 1.0 - content_weight
        total = content_weight + cf_weight
        self.content_weight = content_weight / total   # normalise
        self.cf_weight      = cf_weight      / total
        self.cold_start_threshold = cold_start_threshold

        self.cb_model: ContentBasedFilter  = None
        self.cf_model: CollaborativeFilter = None
        self.movies_df: pd.DataFrame = None
        self.ratings_df: pd.DataFrame = None

    # ─────────────────────────────────────
    # Fitting
    # ─────────────────────────────────────

    def fit(
        self,
        movies_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
        user_movie_matrix: pd.DataFrame,
    ) -> "HybridRecommender":
        """
        Fit both sub-models.

        Parameters
        ----------
        movies_df         : cleaned movies DataFrame
        ratings_df        : cleaned ratings DataFrame
        user_movie_matrix : (userId × movieId) pivot table from preprocessing
        """
        self.movies_df  = movies_df.copy()
        self.ratings_df = ratings_df.copy()

        logger.info("Fitting Content-Based model…")
        self.cb_model = ContentBasedFilter().fit(movies_df)

        logger.info("Fitting Collaborative Filtering model…")
        self.cf_model = CollaborativeFilter(k_neighbours=20).fit(
            user_movie_matrix, movies_df
        )

        logger.info(
            f"HybridRecommender fitted "
            f"(content_weight={self.content_weight:.2f}, "
            f"cf_weight={self.cf_weight:.2f})"
        )
        return self

    # ─────────────────────────────────────
    # Recommendation
    # ─────────────────────────────────────

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        reference_movie: str = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Generate hybrid recommendations for *user_id*.

        Parameters
        ----------
        user_id         : target user
        n               : number of final recommendations
        reference_movie : optional seed movie for CB component;
                          if None, the user's top-rated movie is used
        verbose         : if True, include source columns in output

        Returns
        -------
        DataFrame sorted by hybrid_score with columns
            [rank, movieId, title, genres, hybrid_score, (cb_score, cf_score)]
        """
        self._check_fitted()

        # ── determine if user has enough ratings for CF ──
        user_rating_count = (
            self.ratings_df[self.ratings_df["userId"] == user_id].shape[0]
        )
        use_cf = (
            user_rating_count >= self.cold_start_threshold
            and user_id in self.cf_model.user_index
        )

        # ── movies the user has already rated (exclude from recs) ──
        rated_by_user = set(
            self.ratings_df[self.ratings_df["userId"] == user_id]["movieId"]
        )

        # ══ Content-Based component ══
        if reference_movie is None:
            reference_movie = self._infer_reference_movie(user_id)

        if reference_movie:
            try:
                cb_recs = self.cb_model.recommend(reference_movie, n=n * 3)
            except ValueError:
                cb_recs = pd.DataFrame()
        else:
            cb_recs = pd.DataFrame()

        # ══ Collaborative component ══
        if use_cf:
            cf_recs = self.cf_model.recommend(user_id, n=n * 3)
        else:
            logger.info(
                f"Cold-start detected for user {user_id} "
                f"({user_rating_count} ratings). Using CB only."
            )
            cf_recs = pd.DataFrame()

        # ══ Fusion ══
        combined = self._fuse(cb_recs, cf_recs, rated_by_user)

        if combined.empty:
            logger.warning("No recommendations generated.")
            return combined

        combined = combined.sort_values("hybrid_score", ascending=False).head(n)
        combined = combined.reset_index(drop=True)
        combined.insert(0, "rank", range(1, len(combined) + 1))

        if not verbose:
            combined = combined.drop(columns=["cb_score", "cf_score"],
                                     errors="ignore")
        return combined

    def recommend_cold_start(
        self, genre: str = None, n: int = 10
    ) -> pd.DataFrame:
        """
        Fallback for completely new users (no rating history).
        Returns top-rated movies in a genre (or overall).
        """
        self._check_fitted()
        if genre:
            pool = self.movies_df[
                self.movies_df["genres"].str.contains(genre, case=False, na=False)
            ].copy()
        else:
            pool = self.movies_df.copy()

        # merge with average ratings
        avg = (
            self.ratings_df.groupby("movieId")["rating"]
            .agg(rating_count="count", rating_mean="mean")
            .reset_index()
        )
        pool = pool.merge(avg, on="movieId", how="left")
        pool["rating_mean"] = pool["rating_mean"].fillna(0)
        pool["rating_count"] = pool["rating_count"].fillna(0)

        # weighted rating (Bayesian): WR = (v/(v+m)) * R + (m/(v+m)) * C
        m = pool["rating_count"].quantile(0.6)  # minimum votes threshold
        C = pool["rating_mean"].mean()          # mean rating across all
        pool["hybrid_score"] = (
            pool["rating_count"] / (pool["rating_count"] + m) * pool["rating_mean"]
            + m / (pool["rating_count"] + m) * C
        )
        top = pool.sort_values("hybrid_score", ascending=False).head(n)
        top = top[["movieId", "title", "genres", "hybrid_score"]].reset_index(drop=True)
        top.insert(0, "rank", range(1, len(top) + 1))
        return top

    # ─────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"HybridRecommender saved to {path}")

    @classmethod
    def load(cls, path: str) -> "HybridRecommender":
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"HybridRecommender loaded from {path}")
        return model

    # ─────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────

    def _infer_reference_movie(self, user_id: int) -> str:
        """Pick the user's highest-rated movie as CB seed."""
        user_ratings = self.ratings_df[self.ratings_df["userId"] == user_id]
        if user_ratings.empty:
            return None
        top_movie_id = (
            user_ratings.sort_values("rating", ascending=False)
            .iloc[0]["movieId"]
        )
        row = self.movies_df[self.movies_df["movieId"] == top_movie_id]
        if row.empty:
            return None
        return row.iloc[0]["title"]

    def _fuse(
        self,
        cb_recs: pd.DataFrame,
        cf_recs: pd.DataFrame,
        exclude_movie_ids: set,
    ) -> pd.DataFrame:
        """
        Merge CB and CF recommendation lists and compute hybrid scores.
        Scores are min-max normalised before weighting.
        """
        scores: dict = {}   # movieId → {cb_score, cf_score}

        # ── ingest CB scores ──
        if not cb_recs.empty and "similarity_score" in cb_recs.columns:
            cb_norm = _minmax(cb_recs["similarity_score"].values)
            for i, row in cb_recs.reset_index(drop=True).iterrows():
                mid = row["movieId"]
                if mid in exclude_movie_ids:
                    continue
                if mid not in scores:
                    scores[mid] = {"cb_score": 0.0, "cf_score": 0.0,
                                   "title": row["title"], "genres": row["genres"]}
                scores[mid]["cb_score"] = float(cb_norm[i])

        # ── ingest CF scores ──
        if not cf_recs.empty and "predicted_rating" in cf_recs.columns:
            cf_norm = _minmax(cf_recs["predicted_rating"].values)
            for i, row in cf_recs.reset_index(drop=True).iterrows():
                mid = row["movieId"]
                if mid in exclude_movie_ids:
                    continue
                if mid not in scores:
                    scores[mid] = {"cb_score": 0.0, "cf_score": 0.0,
                                   "title": row.get("title", ""),
                                   "genres": row.get("genres", "")}
                scores[mid]["cf_score"] = float(cf_norm[i])

        if not scores:
            return pd.DataFrame()

        rows = []
        for mid, v in scores.items():
            hybrid = (
                self.content_weight * v["cb_score"]
                + self.cf_weight * v["cf_score"]
            )
            rows.append({
                "movieId":      mid,
                "title":        v["title"],
                "genres":       v["genres"],
                "cb_score":     v["cb_score"],
                "cf_score":     v["cf_score"],
                "hybrid_score": hybrid,
            })
        return pd.DataFrame(rows)

    def _check_fitted(self):
        if self.cb_model is None or self.cf_model is None:
            raise RuntimeError("Model not fitted. Call .fit() first.")


# ─────────────────────────────────────
# Utility
# ─────────────────────────────────────

def _minmax(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise an array to [0, 1]. Returns zeros if flat."""
    mn, mx = arr.min(), arr.max()
    if mx == mn:
        return np.zeros_like(arr, dtype=float)
    return (arr - mn) / (mx - mn)


# ─────────────────────────────────────
# Standalone test
# ─────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_preprocessing import load_and_prepare

    data = load_and_prepare("../data")
    hybrid = HybridRecommender(content_weight=0.4).fit(
        data["movies"], data["ratings"], data["user_movie_matrix"]
    )

    uid = data["ratings"]["userId"].value_counts().index[0]
    print(f"\n══ Hybrid Recommendations for User {uid} ══")
    recs = hybrid.recommend(uid, n=10, verbose=True)
    print(recs.to_string(index=False))

    print("\n══ Cold-start (Action genre) ══")
    cold = hybrid.recommend_cold_start(genre="Action", n=5)
    print(cold[["rank", "title", "genres", "hybrid_score"]].to_string(index=False))