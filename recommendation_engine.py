"""
recommendation_engine.py
------------------------
High-level API and evaluation layer for the Hybrid Recommendation System.

This module:
  1. Orchestrates data loading, model training, and inference
  2. Provides evaluation metrics (Precision@K, Recall@K, RMSE, MAE)
  3. Exposes a clean interface ready for Flask / Streamlit integration
  4. Handles model persistence (save / load cycle)

Web-app integration example
----------------------------
    from recommendation_engine import RecommendationEngine

    engine = RecommendationEngine.load("../models/saved_models/engine.pkl")

    # Get recommendations for a user
    recs = engine.get_recommendations(user_id=42, n=10)

    # Get similar movies
    similar = engine.get_similar_movies("Inception (2010)", n=5)

    # Get top movies in a genre (new users)
    popular = engine.get_popular_by_genre("Sci-Fi", n=10)
"""

import os
import sys
import pickle
import logging
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from data_preprocessing import load_and_prepare
from combine_model import HybridRecommender
from content_based import ContentBasedFilter
from collaborative_filtering import CollaborativeFilter

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
# RecommendationEngine
# ══════════════════════════════════════════════════════════════

class RecommendationEngine:
    """
    Unified entry point for the Hybrid Recommendation System.

    Usage
    -----
    # Train from scratch
    engine = RecommendationEngine()
    engine.train(data_dir="../data")
    engine.save("../models/saved_models/engine.pkl")

    # Reload later (e.g. in a web app)
    engine = RecommendationEngine.load("../models/saved_models/engine.pkl")
    recs = engine.get_recommendations(user_id=1)
    """

    def __init__(self, content_weight: float = 0.4):
        self.content_weight = content_weight
        self.hybrid_model: HybridRecommender = None
        self.data: dict = None

    # ─────────────────────────────────────
    # Training
    # ─────────────────────────────────────

    def train(self, data_dir: str = "../data") -> "RecommendationEngine":
        """Load data and fit all models."""
        logger.info("═" * 50)
        logger.info("Starting training pipeline…")

        self.data = load_and_prepare(data_dir)

        self.hybrid_model = HybridRecommender(
            content_weight=self.content_weight
        ).fit(
            self.data["movies"],
            self.data["ratings"],
            self.data["user_movie_matrix"],
        )

        logger.info("Training complete.")
        logger.info("═" * 50)
        return self

    # ─────────────────────────────────────
    # Public API
    # ─────────────────────────────────────

    def get_recommendations(
        self,
        user_id: int,
        n: int = 10,
        reference_movie: str = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Return top-N hybrid recommendations for *user_id*.
        Falls back to popular movies for cold-start users.
        """
        self._check_trained()
        try:
            recs = self.hybrid_model.recommend(
                user_id=user_id, n=n,
                reference_movie=reference_movie, verbose=verbose
            )
            if recs.empty:
                logger.info("Falling back to cold-start recommendations.")
                recs = self.hybrid_model.recommend_cold_start(n=n)
        except ValueError as e:
            logger.warning(f"CF error: {e}. Using cold-start.")
            recs = self.hybrid_model.recommend_cold_start(n=n)
        return recs

    def get_similar_movies(self, movie_title: str, n: int = 10) -> pd.DataFrame:
        """Return N content-similar movies to *movie_title*."""
        self._check_trained()
        return self.hybrid_model.cb_model.recommend(movie_title, n=n)

    def get_popular_by_genre(self, genre: str = None, n: int = 10) -> pd.DataFrame:
        """Return popular movies optionally filtered by genre."""
        self._check_trained()
        return self.hybrid_model.recommend_cold_start(genre=genre, n=n)

    def get_user_history(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """Return the top-rated movies by *user_id*."""
        self._check_trained()
        return self.hybrid_model.cf_model.get_user_top_rated(user_id, n=n)

    def get_all_movies(self) -> pd.DataFrame:
        """Return all movie titles (for search bar population)."""
        self._check_trained()
        return self.data["movies"][["movieId", "title", "genres"]].copy()

    def get_all_genres(self) -> list:
        """Return sorted unique genre list."""
        self._check_trained()
        return self.data["genre_list"]

    def get_all_user_ids(self) -> list:
        """Return all known user IDs."""
        self._check_trained()
        return self.hybrid_model.cf_model.get_all_user_ids()

    def search_movies(self, query: str) -> pd.DataFrame:
        """Case-insensitive substring search on movie titles."""
        self._check_trained()
        movies = self.data["movies"]
        mask = movies["title"].str.contains(query, case=False, na=False)
        return movies[mask][["movieId", "title", "genres"]].reset_index(drop=True)

    # ─────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────

    def evaluate(
        self,
        test_ratio: float = 0.2,
        n: int = 10,
        rating_threshold: float = 3.5,
    ) -> dict:
        """
        Evaluate the hybrid recommender on a held-out test split.

        Metrics
        -------
        Precision@K  : fraction of recommended movies that are relevant
        Recall@K     : fraction of relevant movies that are recommended
        RMSE         : root mean squared error on predicted vs actual ratings
        MAE          : mean absolute error on predicted vs actual ratings

        Parameters
        ----------
        test_ratio       : fraction of ratings to hold out
        n                : recommendation list length (K)
        rating_threshold : minimum rating to count as 'relevant'

        Returns
        -------
        dict with keys: precision, recall, f1, rmse, mae, n_users_evaluated
        """
        self._check_trained()
        logger.info(f"Evaluating on {test_ratio:.0%} held-out data (K={n})…")

        ratings = self.data["ratings"].copy()
        ratings = ratings.sample(frac=1, random_state=42)

        split = int(len(ratings) * (1 - test_ratio))
        train_r = ratings.iloc[:split]
        test_r  = ratings.iloc[split:]

        # ── rebuild CF model on train split only ──
        from data_preprocessing import build_user_movie_matrix
        train_matrix = build_user_movie_matrix(train_r)
        cf_eval = CollaborativeFilter(k_neighbours=20).fit(
            train_matrix, self.data["movies"]
        )

        # ── per-user evaluation ──
        test_users = (
            test_r[test_r["rating"] >= rating_threshold]["userId"]
            .value_counts()
            .head(100)
            .index
        )

        precision_list, recall_list = [], []
        rmse_errors, mae_errors = [], []

        for uid in test_users:
            # ground truth: relevant movies in test set
            relevant = set(
                test_r[
                    (test_r["userId"] == uid) &
                    (test_r["rating"] >= rating_threshold)
                ]["movieId"]
            )
            if not relevant:
                continue

            # predicted: top-N CF recommendations
            try:
                recs = cf_eval.recommend(uid, n=n)
            except ValueError:
                continue

            if recs.empty:
                continue

            recommended = set(recs["movieId"])

            hits = len(recommended & relevant)
            precision_list.append(hits / n)
            recall_list.append(hits / len(relevant))

            # rating prediction error
            for _, row in test_r[test_r["userId"] == uid].iterrows():
                mid = row["movieId"]
                actual = row["rating"]
                if mid in cf_eval.movie_index:
                    uid_pos = cf_eval.user_index.index(uid)
                    predicted = float(cf_eval.user_movie_matrix.at[uid, mid]) \
                        if mid in cf_eval.user_movie_matrix.columns else 0
                    if predicted > 0:
                        rmse_errors.append((actual - predicted) ** 2)
                        mae_errors.append(abs(actual - predicted))

        precision = float(np.mean(precision_list)) if precision_list else 0.0
        recall    = float(np.mean(recall_list))    if recall_list    else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0.0)
        rmse = float(np.sqrt(np.mean(rmse_errors))) if rmse_errors else None
        mae  = float(np.mean(mae_errors))           if mae_errors  else None

        metrics = {
            "precision_at_k":    round(precision, 4),
            "recall_at_k":       round(recall, 4),
            "f1_at_k":           round(f1, 4),
            "rmse":              round(rmse, 4) if rmse is not None else "N/A",
            "mae":               round(mae,  4) if mae  is not None else "N/A",
            "k":                 n,
            "rating_threshold":  rating_threshold,
            "n_users_evaluated": len(precision_list),
        }
        logger.info("Evaluation results:")
        for k, v in metrics.items():
            logger.info(f"   {k}: {v}")
        return metrics

    # ─────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"RecommendationEngine saved to {path}")

    @classmethod
    def load(cls, path: str) -> "RecommendationEngine":
        with open(path, "rb") as f:
            engine = pickle.load(f)
        logger.info(f"RecommendationEngine loaded from {path}")
        return engine

    # ─────────────────────────────────────
    # Private
    # ─────────────────────────────────────

    def _check_trained(self):
        if self.hybrid_model is None:
            raise RuntimeError("Engine not trained. Call .train() first.")

    def __repr__(self):
        trained = self.hybrid_model is not None
        return (
            f"RecommendationEngine("
            f"trained={trained}, "
            f"content_weight={self.content_weight})"
        )


# ══════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Hybrid Movie Recommendation System"
    )
    parser.add_argument("--data-dir",  default="../data",
                        help="Path to data directory")
    parser.add_argument("--model-dir", default="../models/saved_models",
                        help="Path to save/load models")
    parser.add_argument("--train",  action="store_true",
                        help="Train and save the model")
    parser.add_argument("--eval",   action="store_true",
                        help="Evaluate the model")
    parser.add_argument("--user",   type=int, default=None,
                        help="Get recommendations for USER_ID")
    parser.add_argument("--movie",  type=str, default=None,
                        help="Get similar movies for MOVIE title")
    parser.add_argument("--n",      type=int, default=10,
                        help="Number of recommendations")
    args = parser.parse_args()

    model_path = os.path.join(args.model_dir, "engine.pkl")

    if args.train or not os.path.exists(model_path):
        engine = RecommendationEngine().train(args.data_dir)
        engine.save(model_path)
    else:
        engine = RecommendationEngine.load(model_path)

    if args.eval:
        metrics = engine.evaluate(n=args.n)
        print("\n── Evaluation Metrics ──")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

    if args.user:
        print(f"\n── Recommendations for User {args.user} ──")
        recs = engine.get_recommendations(args.user, n=args.n)
        print(recs.to_string(index=False))

    if args.movie:
        print(f"\n── Similar to '{args.movie}' ──")
        similar = engine.get_similar_movies(args.movie, n=args.n)
        print(similar.to_string(index=False))


if __name__ == "__main__":
    main()