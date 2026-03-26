"""
content_based.py
----------------
Content-Based Filtering using TF-IDF on movie genres.

Algorithm:
  1. Convert genres string (pipe-separated) into space-separated tokens
  2. Fit TF-IDF vectoriser over all movie genre documents
  3. Compute pairwise cosine similarity matrix
  4. For a query movie, return the N most similar titles
"""

import pandas as pd
import numpy as np
import pickle
import os
import logging

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def _pipe_tokenizer(text):
    """Module-level tokenizer so it can be pickled."""
    return text.split("|")


class ContentBasedFilter:
    """
    Recommend movies similar to a given movie title
    based on genre cosine similarity.

    Attributes
    ----------
    tfidf_matrix      : sparse TF-IDF feature matrix  (n_movies × vocab)
    similarity_matrix : dense cosine-similarity matrix (n_movies × n_movies)
    movie_indices     : pd.Series  title → positional index
    movies_df         : reference to the movies DataFrame
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(tokenizer=_pipe_tokenizer,
                                          token_pattern=None,
                                          lowercase=False)
        self.tfidf_matrix = None
        self.similarity_matrix = None
        self.movie_indices = None
        self.movies_df = None

    # ─────────────────────────────────────
    # Fitting
    # ─────────────────────────────────────

    def fit(self, movies_df: pd.DataFrame) -> "ContentBasedFilter":
        """
        Build TF-IDF vectors and cosine similarity matrix.

        Parameters
        ----------
        movies_df : DataFrame with at least ['movieId', 'title', 'genres']
        """
        self.movies_df = movies_df.copy().reset_index(drop=True)

        # Replace '(no genres listed)' with empty string
        genres = self.movies_df["genres"].fillna("").replace(
            "(no genres listed)", ""
        )

        logger.info("Fitting TF-IDF vectoriser on genres…")
        self.tfidf_matrix = self.vectorizer.fit_transform(genres)

        logger.info("Computing cosine similarity matrix…")
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix,
                                                   self.tfidf_matrix)

        # Map title → row index (use lower-case for robust lookup)
        self.movie_indices = pd.Series(
            self.movies_df.index,
            index=self.movies_df["title"].str.lower()
        )

        logger.info(
            f"ContentBasedFilter fitted on {len(self.movies_df)} movies "
            f"| vocab size: {len(self.vectorizer.vocabulary_)}"
        )
        return self

    # ─────────────────────────────────────
    # Recommendation
    # ─────────────────────────────────────

    def recommend(self, title: str, n: int = 10) -> pd.DataFrame:
        """
        Return the top-N most similar movies to *title*.

        Parameters
        ----------
        title : exact or case-insensitive movie title
        n     : number of recommendations

        Returns
        -------
        DataFrame with columns [movieId, title, genres, similarity_score]
        """
        self._check_fitted()
        key = title.lower()

        if key not in self.movie_indices:
            raise ValueError(
                f"Movie '{title}' not found. "
                "Check spelling or use get_available_titles()."
            )

        idx = self.movie_indices[key]
        # Handle duplicate titles (take first)
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        # Sort by score descending, skip the movie itself
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = [(i, s) for i, s in sim_scores if i != idx][:n]

        movie_indices = [i for i, _ in sim_scores]
        scores       = [s for _, s in sim_scores]

        result = self.movies_df.iloc[movie_indices][
            ["movieId", "title", "genres"]
        ].copy()
        result["similarity_score"] = scores
        result = result.reset_index(drop=True)
        result.index = range(1, len(result) + 1)  # 1-based ranking
        return result

    def recommend_by_genre(self, genre: str, n: int = 10) -> pd.DataFrame:
        """
        Return top-N movies that contain *genre* in their genre string,
        ranked by how many genres they share with movies of that genre.

        This is a convenience method for the web app's genre-browse feature.
        """
        self._check_fitted()
        mask = self.movies_df["genres"].str.contains(genre, case=False, na=False)
        subset = self.movies_df[mask].copy()
        if subset.empty:
            return pd.DataFrame()
        return subset.head(n)[["movieId", "title", "genres"]].reset_index(drop=True)

    # ─────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────

    def get_similarity_score(self, title1: str, title2: str) -> float:
        """Return similarity score between two movie titles."""
        self._check_fitted()
        idx1 = self._get_index(title1)
        idx2 = self._get_index(title2)
        return float(self.similarity_matrix[idx1, idx2])

    def get_available_titles(self) -> list:
        """Return sorted list of all movie titles in the model."""
        self._check_fitted()
        return sorted(self.movies_df["title"].tolist())

    def get_genre_vocabulary(self) -> list:
        """Return all genres known to the TF-IDF vectoriser."""
        self._check_fitted()
        return sorted(self.vectorizer.vocabulary_.keys())

    # ─────────────────────────────────────
    # Persistence
    # ─────────────────────────────────────

    def save(self, path: str) -> None:
        """Pickle the fitted model to *path*."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"ContentBasedFilter saved to {path}")

    @classmethod
    def load(cls, path: str) -> "ContentBasedFilter":
        """Load a pickled ContentBasedFilter from *path*."""
        with open(path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"ContentBasedFilter loaded from {path}")
        return model

    # ─────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────

    def _check_fitted(self):
        if self.similarity_matrix is None:
            raise RuntimeError("Model is not fitted. Call .fit() first.")

    def _get_index(self, title: str) -> int:
        key = title.lower()
        if key not in self.movie_indices:
            raise ValueError(f"Movie '{title}' not found.")
        idx = self.movie_indices[key]
        return int(idx.iloc[0]) if isinstance(idx, pd.Series) else int(idx)


# ─────────────────────────────────────
# Standalone test
# ─────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_preprocessing import load_and_prepare

    data = load_and_prepare("../data")
    cb = ContentBasedFilter().fit(data["movies"])

    print("\n── Content-Based Recommendations for 'The Matrix (1999)' ──")
    recs = cb.recommend("The Matrix (1999)", n=5)
    print(recs[["title", "genres", "similarity_score"]].to_string())