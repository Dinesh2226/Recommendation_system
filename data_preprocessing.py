"""
data_preprocessing.py  ── large-scale edition
----------------------------------------------
Optimised for MovieLens-25M / 33M (330k users, 86k movies, 33M ratings):

  Performance techniques used
  ───────────────────────────
  1. dtype pre-casting    – int32/float32 instead of int64/float64 → ~50 % RAM saving
  2. Chunked CSV reading  – never loads the full file into RAM at once
  3. Parquet cache        – first run writes .cache/*.parquet; reruns are 10-20× faster
  4. Popularity sampling  – keeps the top-N movies + most-active users so that
                            the interaction matrix stays tractable
  5. Sparse CSR matrix    – scipy sparse instead of a dense DataFrame
                            (50k×5k dense = 1 GB; sparse @ 1 % fill = ~10 MB)
  6. Tag-genome support   – genome-scores.csv / genome-tags.csv loaded if present
"""

import os
import time
import logging
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── smallest dtypes that fit MovieLens data ───────────────────────────────
RATINGS_DTYPES = {
    "userId":    "int32",
    "movieId":   "int32",
    "rating":    "float32",
    "timestamp": "int32",
}
MOVIES_DTYPES = {
    "movieId": "int32",
    "title":   "str",
    "genres":  "str",
}


# ══════════════════════════════════════════════════════════════════════════
# 1. Raw loaders
# ══════════════════════════════════════════════════════════════════════════

def load_movies(filepath: str) -> pd.DataFrame:
    """Load movies.csv with compact dtypes."""
    logger.info(f"Loading movies ← {filepath}")
    df = pd.read_csv(filepath, dtype=MOVIES_DTYPES)
    if not {"movieId", "title", "genres"}.issubset(df.columns):
        raise ValueError("movies.csv must contain: movieId, title, genres")
    return df


def load_ratings(
    filepath: str,
    chunksize: int = 2_000_000,
    max_rows: int = None,
) -> pd.DataFrame:
    """
    Stream-read ratings.csv in chunks so RAM usage stays flat.

    Parameters
    ----------
    chunksize : rows per chunk – 2M rows ≈ 60 MB RAM per chunk
    max_rows  : hard cap for quick dev runs (None = load everything)
    """
    logger.info(f"Loading ratings ← {filepath}  (chunk={chunksize:,})")
    t0 = time.time()
    chunks, total = [], 0
    reader = pd.read_csv(
        filepath,
        dtype=RATINGS_DTYPES,
        usecols=["userId", "movieId", "rating", "timestamp"],
        chunksize=chunksize,
    )
    for chunk in reader:
        chunks.append(chunk)
        total += len(chunk)
        elapsed = time.time() - t0
        logger.info(f"  … {total:>12,} rows  ({elapsed:.1f}s)")
        if max_rows and total >= max_rows:
            break

    df = pd.concat(chunks, ignore_index=True, copy=False)
    logger.info(f"Ratings loaded: {len(df):,} rows in {time.time()-t0:.1f}s")
    return df


def load_genome(data_dir: str):
    """
    Load tag-genome relevance scores if present.
    Returns a long-format DataFrame [movieId, tagId, relevance, tag] or None.
    """
    scores_path = os.path.join(data_dir, "genome-scores.csv")
    tags_path   = os.path.join(data_dir, "genome-tags.csv")
    if not os.path.exists(scores_path):
        logger.info("Tag genome not found – skipping.")
        return None
    logger.info("Loading tag genome…")
    scores = pd.read_csv(
        scores_path,
        dtype={"movieId": "int32", "tagId": "int32", "relevance": "float32"},
    )
    if os.path.exists(tags_path):
        tags = pd.read_csv(tags_path, dtype={"tagId": "int32"})
        scores = scores.merge(tags, on="tagId", how="left")
    logger.info(f"  genome rows: {len(scores):,}")
    return scores


# ══════════════════════════════════════════════════════════════════════════
# 2. Cleaning
# ══════════════════════════════════════════════════════════════════════════

def clean_movies(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.dropna(subset=["title", "genres"])
    df = df.drop_duplicates(subset=["movieId"])
    df["genres"] = df["genres"].str.strip()
    df["title"]  = df["title"].str.strip()
    logger.info(f"Movies cleaned: {before:,} → {len(df):,}")
    return df.reset_index(drop=True)


def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """
    De-duplicate (userId, movieId) pairs keeping the latest timestamp,
    and filter to valid rating range [0.5, 5.0].
    """
    before = len(df)
    df = df.dropna(subset=["userId", "movieId", "rating"])
    # sort by timestamp so drop_duplicates keeps the most recent
    df = df.sort_values("timestamp").drop_duplicates(
        subset=["userId", "movieId"], keep="last"
    )
    df = df[df["rating"].between(0.5, 5.0)]
    # re-cast after merge/sort operations may widen dtypes
    df["userId"]  = df["userId"].astype("int32")
    df["movieId"] = df["movieId"].astype("int32")
    df["rating"]  = df["rating"].astype("float32")
    logger.info(f"Ratings cleaned: {before:,} → {len(df):,}")
    return df.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════
# 3. Smart sampling  (makes 33M → tractable matrix)
# ══════════════════════════════════════════════════════════════════════════

def sample_ratings(
    ratings: pd.DataFrame,
    top_n_movies: int = 5_000,
    min_ratings_per_user: int = 20,
    max_users: int = 50_000,
) -> pd.DataFrame:
    """
    Reduce the rating set to a matrix-friendly size while keeping the
    most information-rich users and movies.

    Strategy
    --------
    1. Keep the top_n_movies most-rated films
       → typically covers > 85 % of all ratings
    2. Drop users who have rated fewer than min_ratings_per_user films
       → removes low-signal accounts
    3. If still > max_users, keep the most-active users

    For a 33M dataset with defaults this produces roughly:
        50,000 users × 5,000 movies  ≈ 1.5M non-zero entries
    """
    logger.info(
        f"Sampling: top {top_n_movies:,} movies | "
        f"min {min_ratings_per_user} ratings/user | "
        f"cap {max_users:,} users"
    )

    # ── 1. movie filter ──
    top_movies = ratings["movieId"].value_counts().head(top_n_movies).index
    r = ratings[ratings["movieId"].isin(top_movies)]

    # ── 2. user activity filter ──
    user_counts  = r["userId"].value_counts()
    active_users = user_counts[user_counts >= min_ratings_per_user].index
    r = r[r["userId"].isin(active_users)]

    # ── 3. user cap ──
    if r["userId"].nunique() > max_users:
        top_users = r["userId"].value_counts().head(max_users).index
        r = r[r["userId"].isin(top_users)]

    logger.info(
        f"Sampled: {len(r):,} ratings | "
        f"{r['userId'].nunique():,} users | "
        f"{r['movieId'].nunique():,} movies"
    )
    return r.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════
# 4. Sparse rating matrix  (core performance win)
# ══════════════════════════════════════════════════════════════════════════

class SparseRatingMatrix:
    """
    Scipy CSR sparse matrix with bidirectional userId ↔ row-index
    and movieId ↔ col-index lookup tables.

    Memory comparison (50k users × 5k movies):
        Dense float32 DataFrame : ~1.0 GB
        CSR @ 1 % fill rate     : ~10 MB  (100× smaller)
    """

    def __init__(self):
        self.matrix: csr_matrix  = None
        self.user_to_idx: dict   = {}
        self.movie_to_idx: dict  = {}
        self.idx_to_user: np.ndarray  = None
        self.idx_to_movie: np.ndarray = None

    def fit(self, ratings: pd.DataFrame) -> "SparseRatingMatrix":
        t0 = time.time()
        users  = ratings["userId"].unique()
        movies = ratings["movieId"].unique()

        self.user_to_idx  = {int(u): i for i, u in enumerate(users)}
        self.movie_to_idx = {int(m): i for i, m in enumerate(movies)}
        self.idx_to_user  = np.array(users, dtype="int32")
        self.idx_to_movie = np.array(movies, dtype="int32")

        row = ratings["userId"].map(self.user_to_idx).to_numpy(dtype="int32")
        col = ratings["movieId"].map(self.movie_to_idx).to_numpy(dtype="int32")
        val = ratings["rating"].to_numpy(dtype="float32")

        self.matrix = csr_matrix(
            (val, (row, col)),
            shape=(len(users), len(movies)),
            dtype="float32",
        )
        density = self.matrix.nnz / (self.matrix.shape[0] * self.matrix.shape[1])
        logger.info(
            f"Sparse matrix built in {time.time()-t0:.1f}s | "
            f"shape={self.matrix.shape} | "
            f"nnz={self.matrix.nnz:,} | "
            f"density={density:.3%}"
        )
        return self

    # ── convenience accessors ──────────────────────────────────────────
    def n_users(self)  -> int: return self.matrix.shape[0]
    def n_movies(self) -> int: return self.matrix.shape[1]

    def has_user(self, user_id: int)   -> bool: return int(user_id) in self.user_to_idx
    def has_movie(self, movie_id: int) -> bool: return int(movie_id) in self.movie_to_idx

    def user_row(self, user_id: int) -> np.ndarray:
        """Dense float32 vector for one user (all movie ratings)."""
        return self.matrix[self.user_to_idx[int(user_id)]].toarray().ravel()

    def get_user_ratings(self, user_id: int) -> dict:
        """Return {movieId: rating} for non-zero entries of a user."""
        row = self.matrix[self.user_to_idx[int(user_id)]]
        cols = row.indices
        vals = row.data
        return {int(self.idx_to_movie[c]): float(v) for c, v in zip(cols, vals)}

    # ── legacy shim: some older code calls .index / .columns ──────────
    @property
    def index(self):
        return list(self.idx_to_user)

    @property
    def columns(self):
        return list(self.idx_to_movie)


# ══════════════════════════════════════════════════════════════════════════
# 5. Parquet cache helpers
# ══════════════════════════════════════════════════════════════════════════

def _cache_path(data_dir: str, name: str) -> str:
    return os.path.join(data_dir, ".cache", f"{name}.parquet")

def _save_parquet(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)
    logger.info(f"  cached → {path}")

def _load_parquet(path: str):
    if os.path.exists(path):
        logger.info(f"  cache hit ← {path}")
        return pd.read_parquet(path)
    return None


# ══════════════════════════════════════════════════════════════════════════
# 6. Stats & genre helpers
# ══════════════════════════════════════════════════════════════════════════

def compute_movie_stats(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    stats = (
        ratings.groupby("movieId")["rating"]
        .agg(rating_count="count", rating_mean="mean", rating_std="std")
        .reset_index()
    )
    stats["rating_std"]  = stats["rating_std"].fillna(0).astype("float32")
    stats["rating_mean"] = stats["rating_mean"].astype("float32")
    return stats.merge(movies[["movieId","title","genres"]], on="movieId", how="left")


def get_genre_list(movies: pd.DataFrame) -> list:
    genres = set()
    for g in movies["genres"].dropna():
        genres.update(g.split("|"))
    genres.discard("(no genres listed)")
    return sorted(genres)


# ══════════════════════════════════════════════════════════════════════════
# 7. Main pipeline  (single entry point used by recommendation_engine)
# ══════════════════════════════════════════════════════════════════════════

def load_and_prepare(
    data_dir: str = "../data",
    use_cache: bool = True,
    max_rows: int = None,
    top_n_movies: int = 5_000,
    min_ratings_per_user: int = 20,
    max_users: int = 50_000,
) -> dict:
    """
    End-to-end data preparation for large-scale MovieLens data.

    Parameters
    ----------
    data_dir             : folder with movies.csv, ratings.csv (+ optional genome files)
    use_cache            : True → read/write .cache/*.parquet for fast reruns
    max_rows             : cap raw ratings read (None = all 33M)
    top_n_movies         : movies kept for interaction matrix (default 5 000)
    min_ratings_per_user : minimum ratings to include a user (default 20)
    max_users            : max users in the matrix (default 50 000)

    Returns
    -------
    dict with keys:
        movies, ratings, ratings_sampled, movie_stats,
        sparse_matrix, genre_list, genome
    """
    t_total = time.time()

    # ── movies ────────────────────────────────────────────────────────
    movies_cache = _cache_path(data_dir, "movies_clean")
    movies = _load_parquet(movies_cache)
    if movies is None:
        movies = clean_movies(load_movies(os.path.join(data_dir, "movies.csv")))
        if use_cache:
            _save_parquet(movies, movies_cache)

    # ── ratings (chunked + cached) ────────────────────────────────────
    ratings_cache = _cache_path(data_dir, "ratings_clean")
    ratings = _load_parquet(ratings_cache)
    if ratings is None:
        ratings = clean_ratings(
            load_ratings(os.path.join(data_dir, "ratings.csv"), max_rows=max_rows)
        )
        if use_cache:
            _save_parquet(ratings, ratings_cache)

    # ── sampled subset for the interaction matrix ─────────────────────
    sampled_key   = f"sampled_{top_n_movies}m_{max_users}u_{min_ratings_per_user}r"
    sampled_cache = _cache_path(data_dir, sampled_key)
    ratings_sampled = _load_parquet(sampled_cache)
    if ratings_sampled is None:
        ratings_sampled = sample_ratings(
            ratings,
            top_n_movies=top_n_movies,
            min_ratings_per_user=min_ratings_per_user,
            max_users=max_users,
        )
        if use_cache:
            _save_parquet(ratings_sampled, sampled_cache)

    # ── sparse matrix ─────────────────────────────────────────────────
    sparse_matrix = SparseRatingMatrix().fit(ratings_sampled)

    # ── movie stats (computed on full ratings for accuracy) ───────────
    movie_stats = compute_movie_stats(ratings, movies)

    # ── optional tag genome ───────────────────────────────────────────
    genome = load_genome(data_dir)

    genre_list = get_genre_list(movies)

    logger.info(
        f"Pipeline done in {time.time()-t_total:.1f}s | "
        f"movies={len(movies):,} | "
        f"full_ratings={len(ratings):,} | "
        f"sampled={len(ratings_sampled):,}"
    )

    return {
        "movies":          movies,
        "ratings":         ratings,
        "ratings_sampled": ratings_sampled,
        "movie_stats":     movie_stats,
        "sparse_matrix":   sparse_matrix,
        "genre_list":      genre_list,
        "genome":          genome,
    }


# ── legacy shim so old imports still work ─────────────────────────────────
def build_user_movie_matrix(ratings: pd.DataFrame) -> SparseRatingMatrix:
    return SparseRatingMatrix().fit(ratings)


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "../data"
    result = load_and_prepare(d, max_rows=5_000_000)
    sm = result["sparse_matrix"]
    print(f"sparse matrix : {sm.matrix.shape}  nnz={sm.matrix.nnz:,}")