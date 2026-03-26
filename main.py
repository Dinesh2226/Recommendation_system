"""
main.py
-------
Interactive entry point for the Hybrid Movie Recommendation System.

Run modes
---------
  python main.py                  # interactive menu (default)
  python main.py --train          # (re)train and save the model
  python main.py --user 42        # recommendations for user 42
  python main.py --movie "Inception (2010)"  # similar movies
  python main.py --genre Sci-Fi   # top movies in a genre
  python main.py --search "dark"  # search movie titles
  python main.py --eval           # print evaluation metrics
  python main.py --demo           # run a full showcase demo
"""

import os
import sys
import time
import argparse
import textwrap

# Avoid UnicodeEncodeError on Windows terminals using legacy code pages.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── make src/ importable no matter where the script is invoked from ──
ROOT_DIR  = os.path.dirname(os.path.abspath(__file__))
SRC_DIR   = os.path.join(ROOT_DIR, "src")
DATA_DIR  = os.path.join(ROOT_DIR, "data")
MODEL_DIR = os.path.join(ROOT_DIR, "models", "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "engine.pkl")

sys.path.insert(0, SRC_DIR)

from recommendation_engine import RecommendationEngine  # noqa: E402

# ══════════════════════════════════════════════════════════════
# Terminal colour helpers  (graceful fallback if no ANSI support)
# ══════════════════════════════════════════════════════════════

def _c(code: str, text: str) -> str:
    """Wrap *text* in an ANSI escape code if stdout is a tty."""
    if sys.stdout.isatty():
        return f"\033[{code}m{text}\033[0m"
    return text

def bold(t):    return _c("1",     t)
def cyan(t):    return _c("1;36",  t)
def green(t):   return _c("1;32",  t)
def yellow(t):  return _c("1;33",  t)
def magenta(t): return _c("1;35",  t)
def red(t):     return _c("1;31",  t)
def dim(t):     return _c("2",     t)


# ══════════════════════════════════════════════════════════════
# Banner & helpers
# ══════════════════════════════════════════════════════════════

BANNER = r"""
  ╔═══════════════════════════════════════════════════════╗
  ║   🎬  Hybrid Movie Recommendation System              ║
  ║       Content-Based  ×  Collaborative Filtering       ║
  ╚═══════════════════════════════════════════════════════╝
"""

MENU = """
  ┌─────────────────────────────────────────────────────┐
  │  {r}  Recommend movies for a user                     │
  │  {s}  Find similar movies (content-based)             │
  │  {g}  Browse top movies by genre                      │
  │  {f}  Search movie titles                             │
  │  {h}  View a user's rating history                    │
  │  {e}  Evaluate model (Precision / Recall / F1)        │
  │  {t}  Re-train model from scratch                     │
  │  {d}  Run full demo showcase                          │
  │  {q}  Quit                                            │
  └─────────────────────────────────────────────────────┘
"""

def print_banner():
    print(cyan(BANNER))

def print_menu():
    print(MENU.format(
        r=green("[r]"), s=green("[s]"), g=green("[g]"), f=green("[f]"),
        h=green("[h]"), e=green("[e]"), t=yellow("[t]"), d=magenta("[d]"),
        q=red("[q]"),
    ))

def separator(char="─", width=58):
    print(dim(char * width))

def section(title: str):
    separator()
    print(f"  {bold(title)}")
    separator()

def print_table(df, max_title=48):
    """Pretty-print a recommendations DataFrame to the terminal."""
    if df is None or df.empty:
        print(yellow("  (no results)"))
        return

    # Determine columns to show
    cols = list(df.columns)
    show = ["rank"] if "rank" in cols else []
    show += ["title"] if "title" in cols else []
    show += ["genres"] if "genres" in cols else []
    for c in ("hybrid_score", "similarity_score", "predicted_rating",
              "rating", "rating_mean"):
        if c in cols:
            show.append(c)
            break

    for _, row in df.iterrows():
        rank_str  = f"  {int(row['rank']):>2}." if "rank" in cols else "   •"
        title_str = str(row.get("title",""))
        if len(title_str) > max_title:
            title_str = title_str[:max_title - 1] + "…"
        title_str = f"{cyan(title_str):<{max_title + 12}}"   # pad with colour codes

        score_col = next((c for c in ("hybrid_score","similarity_score",
                                       "predicted_rating","rating","rating_mean")
                          if c in row.index), None)
        score_str = ""
        if score_col:
            val = row[score_col]
            try:
                score_str = green(f"{float(val):.3f}")
            except (ValueError, TypeError):
                score_str = str(val)

        genres_str = dim(str(row.get("genres",""))[:35])
        print(f"{rank_str} {title_str}  {score_str}  {genres_str}")


def prompt(msg: str, default: str = "") -> str:
    try:
        val = input(f"\n  {bold('▶')} {msg} ").strip()
        return val if val else default
    except (EOFError, KeyboardInterrupt):
        print()
        return default


# ══════════════════════════════════════════════════════════════
# Engine loader  (train if no saved model exists)
# ══════════════════════════════════════════════════════════════

def load_or_train_engine(force_train: bool = False) -> RecommendationEngine:
    """Load persisted engine or train from scratch if needed."""
    if not force_train and os.path.exists(MODEL_PATH):
        print(f"\n  {green('✔')} Loading saved model from  {dim(MODEL_PATH)}")
        engine = RecommendationEngine.load(MODEL_PATH)
    else:
        print(f"\n  {yellow('⚙')}  No saved model found – training now…\n")
        engine = _train_engine()
    return engine


def _train_engine() -> RecommendationEngine:
    """Train the hybrid engine and save it."""
    if not os.path.isdir(DATA_DIR) or not os.path.exists(
        os.path.join(DATA_DIR, "movies.csv")
    ):
        print(red(f"\n  ✗  Data directory not found: {DATA_DIR}"))
        print(f"     Make sure movies.csv and ratings.csv are in {DATA_DIR}\n")
        sys.exit(1)

    t0 = time.time()
    engine = RecommendationEngine(content_weight=0.4)
    engine.train(DATA_DIR)
    os.makedirs(MODEL_DIR, exist_ok=True)
    engine.save(MODEL_PATH)
    elapsed = time.time() - t0
    print(f"\n  {green('✔')}  Training complete in {elapsed:.1f}s")
    print(f"     Model saved → {dim(MODEL_PATH)}\n")
    return engine


# ══════════════════════════════════════════════════════════════
# Action handlers
# ══════════════════════════════════════════════════════════════

def action_recommend(engine: RecommendationEngine):
    section("Personalised Recommendations")
    ids = engine.get_all_user_ids()
    print(f"  Known users: {dim(str(ids[:10])[1:-1])} … ({len(ids)} total)")

    raw = prompt("Enter User ID:", default="")
    if not raw:
        return
    try:
        uid = int(raw)
    except ValueError:
        print(red("  ✗  Please enter a valid integer user ID."))
        return

    n_raw = prompt("How many recommendations? [10]:", default="10")
    n = int(n_raw) if n_raw.isdigit() else 10

    print()
    recs = engine.get_recommendations(uid, n=n)
    print(f"\n  {bold('Recommended movies for User')} {cyan(str(uid))}:\n")
    print_table(recs)


def action_similar(engine: RecommendationEngine):
    section("Content-Based Similar Movies")
    movies = engine.get_all_movies()
    print(f"  {len(movies)} movies in catalogue. Example titles:")
    for t in movies["title"].sample(5, random_state=1).tolist():
        print(f"    {dim('•')} {t}")

    title = prompt("Enter movie title (or part of it):", default="")
    if not title:
        return

    # Auto-complete: if not exact, show matches and let user pick
    hits = engine.search_movies(title)
    if hits.empty:
        print(red(f"  ✗  No movies matching '{title}'."))
        return
    if len(hits) > 1:
        print(f"\n  {bold('Matching titles')}:")
        for i, row in hits.head(10).iterrows():
            print(f"    {dim(str(i+1)+'.'):>5} {row['title']}")
        choice = prompt(f"Choose number [1–{min(10, len(hits))}]:", default="1")
        idx = int(choice) - 1 if choice.isdigit() else 0
        chosen_title = hits.iloc[idx]["title"]
    else:
        chosen_title = hits.iloc[0]["title"]

    n_raw = prompt("How many similar movies? [8]:", default="8")
    n = int(n_raw) if n_raw.isdigit() else 8

    recs = engine.get_similar_movies(chosen_title, n=n)
    print(f"\n  {bold('Movies similar to')} {cyan(chosen_title)}:\n")
    print_table(recs)


def action_genre(engine: RecommendationEngine):
    section("Top Movies by Genre")
    genres = engine.get_all_genres()
    print("  Available genres:")
    for i, g in enumerate(genres, 1):
        end = "\n" if i % 5 == 0 else "   "
        print(f"    {green(g)}", end=end)
    print()

    genre = prompt("Enter genre:", default="")
    if not genre:
        return

    # case-insensitive match
    matched = next((g for g in genres if g.lower() == genre.lower()), None)
    if not matched:
        close = [g for g in genres if genre.lower() in g.lower()]
        if close:
            matched = close[0]
            print(f"  {dim(f'Using closest match: {matched}')}")
        else:
            print(red(f"  ✗  Genre '{genre}' not found."))
            return

    n_raw = prompt("How many movies? [10]:", default="10")
    n = int(n_raw) if n_raw.isdigit() else 10

    recs = engine.get_popular_by_genre(matched, n=n)
    print(f"\n  {bold('Top')} {cyan(matched)} {bold('movies')}:\n")
    print_table(recs)


def action_search(engine: RecommendationEngine):
    section("Movie Title Search")
    query = prompt("Enter search query:", default="")
    if not query:
        return

    results = engine.search_movies(query)
    if results.empty:
        print(yellow(f"  No titles matching '{query}'."))
        return

    print(f"\n  {bold(str(len(results)))} match(es) for {cyan(repr(query))}:\n")
    for i, row in results.iterrows():
        print(f"    {dim(str(i+1)+'.'):>5} {cyan(row['title'])}  "
              f"{dim(row['genres'])}")


def action_history(engine: RecommendationEngine):
    section("User Rating History")
    raw = prompt("Enter User ID:", default="")
    if not raw:
        return
    try:
        uid = int(raw)
    except ValueError:
        print(red("  ✗  Please enter a valid integer user ID."))
        return

    n_raw = prompt("How many top-rated movies to show? [10]:", default="10")
    n = int(n_raw) if n_raw.isdigit() else 10

    try:
        history = engine.get_user_history(uid, n=n)
    except ValueError as exc:
        print(red(f"  ✗  {exc}"))
        return

    print(f"\n  {bold('Top-rated movies by User')} {cyan(str(uid))}:\n")
    # add a rank column for display
    history.insert(0, "rank", range(1, len(history) + 1))
    print_table(history)


def action_evaluate(engine: RecommendationEngine):
    section("Model Evaluation")
    print("  This runs a held-out evaluation split.")
    print("  It may take a few seconds…\n")

    n_raw = prompt("Recommendation list length K [10]:", default="10")
    k = int(n_raw) if n_raw.isdigit() else 10

    thr_raw = prompt("Relevance threshold (min rating) [3.5]:", default="3.5")
    try:
        threshold = float(thr_raw)
    except ValueError:
        threshold = 3.5

    metrics = engine.evaluate(test_ratio=0.2, n=k, rating_threshold=threshold)

    separator()
    print(f"  {'Metric':<25} {'Value':>10}")
    separator()
    labels = {
        "precision_at_k":    f"Precision @ {k}",
        "recall_at_k":       f"Recall    @ {k}",
        "f1_at_k":           f"F1        @ {k}",
        "rmse":              "RMSE",
        "mae":               "MAE",
        "n_users_evaluated": "Users evaluated",
    }
    for key, label in labels.items():
        val = metrics.get(key, "—")
        val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
        colour = green if isinstance(val, float) and val > 0 else dim
        print(f"  {label:<25} {colour(val_str):>10}")
    separator()


def action_train(engine_ref: list):
    """Re-train and replace the in-memory engine reference."""
    section("Re-train Model")
    confirm = prompt("This will overwrite the saved model. Continue? [y/N]:",
                     default="n")
    if confirm.lower() != "y":
        print(dim("  Cancelled."))
        return

    new_engine = _train_engine()
    engine_ref[0] = new_engine   # mutate the list so caller sees the update
    print(green("  ✔  Active engine updated.\n"))


def action_demo(engine: RecommendationEngine):
    """End-to-end showcase printed automatically."""
    section("Full Demo Showcase")

    # ── pick a representative active user ──
    ratings = engine.data["ratings"]
    uid = int(ratings["userId"].value_counts().index[0])

    # 1. User history
    print(f"\n  {bold('① User')} {cyan(str(uid))} {bold('rating history')}:")
    history = engine.get_user_history(uid, n=5)
    history.insert(0, "rank", range(1, len(history) + 1))
    print_table(history)
    time.sleep(0.3)

    # 2. Hybrid recommendations
    print(f"\n  {bold('② Hybrid recommendations for User')} {cyan(str(uid))} {bold('(top 8)')}:")
    recs = engine.get_recommendations(uid, n=8)
    print_table(recs)
    time.sleep(0.3)

    # 3. Content-based
    seed = "The Matrix (1999)"
    print(f"\n  {bold('③ Movies similar to')} {cyan(seed)}:")
    similar = engine.get_similar_movies(seed, n=5)
    print_table(similar)
    time.sleep(0.3)

    # 4. Genre browse
    genre = "Sci-Fi"
    print(f"\n  {bold('④ Popular')} {cyan(genre)} {bold('movies (cold-start)')}:")
    popular = engine.get_popular_by_genre(genre, n=5)
    print_table(popular)
    time.sleep(0.3)

    # 5. Search
    query = "dark"
    print(f"\n  {bold('⑤ Title search for')} {cyan(repr(query))}:")
    results = engine.search_movies(query)
    for i, row in results.head(5).iterrows():
        print(f"    {dim('•')} {cyan(row['title'])}  {dim(row['genres'])}")

    separator()
    print(f"  {green('✔')}  Demo complete.\n")


# ══════════════════════════════════════════════════════════════
# Interactive menu loop
# ══════════════════════════════════════════════════════════════

def interactive_loop(engine: RecommendationEngine):
    # wrap in a list so action_train can swap it out
    engine_ref = [engine]

    print_banner()
    print(f"  {dim('Model:')} {dim(MODEL_PATH)}")
    print(f"  {dim('Movies:')} {len(engine.get_all_movies())}  "
          f"{dim('Users:')} {len(engine.get_all_user_ids())}  "
          f"{dim('Ratings:')} {len(engine.data['ratings'])}")

    while True:
        print()
        print_menu()
        choice = prompt("Choose an option:", default="").lower()

        try:
            if   choice in ("r", "recommend"): action_recommend(engine_ref[0])
            elif choice in ("s", "similar"):    action_similar(engine_ref[0])
            elif choice in ("g", "genre"):      action_genre(engine_ref[0])
            elif choice in ("f", "search"):     action_search(engine_ref[0])
            elif choice in ("h", "history"):    action_history(engine_ref[0])
            elif choice in ("e", "eval"):       action_evaluate(engine_ref[0])
            elif choice in ("t", "train"):      action_train(engine_ref)
            elif choice in ("d", "demo"):       action_demo(engine_ref[0])
            elif choice in ("q", "quit", "exit"):
                print(f"\n  {cyan('Goodbye! 🎬')}\n")
                break
            else:
                print(yellow("  Unknown option — please choose from the menu."))
        except KeyboardInterrupt:
            print(dim("\n  (interrupted — returning to menu)"))


# ══════════════════════════════════════════════════════════════
# CLI (non-interactive) mode
# ══════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Hybrid Movie Recommendation System
            ───────────────────────────────────
            Run without arguments for the interactive menu, or pass flags
            for non-interactive / scripted use.
        """),
        epilog=textwrap.dedent("""\
            Examples
            ────────
              python main.py                         # interactive menu
              python main.py --train                 # force re-train
              python main.py --user 42               # recs for user 42
              python main.py --user 42 --n 5         # top-5 recs
              python main.py --movie "Inception (2010)"
              python main.py --genre "Sci-Fi" --n 8
              python main.py --search "star"
              python main.py --history 42
              python main.py --eval
              python main.py --demo
        """),
    )
    p.add_argument("--train",   action="store_true",
                   help="Force (re)train the model from scratch")
    p.add_argument("--user",    type=int, metavar="USER_ID",
                   help="Print hybrid recommendations for USER_ID")
    p.add_argument("--movie",   type=str, metavar="TITLE",
                   help="Print content-similar movies for TITLE")
    p.add_argument("--genre",   type=str, metavar="GENRE",
                   help="Print top movies in GENRE")
    p.add_argument("--search",  type=str, metavar="QUERY",
                   help="Search movie titles matching QUERY")
    p.add_argument("--history", type=int, metavar="USER_ID",
                   help="Show top-rated movies by USER_ID")
    p.add_argument("--eval",    action="store_true",
                   help="Run evaluation and print metrics")
    p.add_argument("--demo",    action="store_true",
                   help="Run a full end-to-end demo showcase")
    p.add_argument("--n",       type=int, default=10, metavar="N",
                   help="Number of results to return (default: 10)")
    return p


def run_cli(args, engine: RecommendationEngine):
    """Execute one-shot CLI commands (non-interactive)."""
    print_banner()

    if args.user:
        section(f"Recommendations for User {args.user}")
        recs = engine.get_recommendations(args.user, n=args.n)
        print_table(recs)

    if args.movie:
        section(f"Similar to '{args.movie}'")
        try:
            recs = engine.get_similar_movies(args.movie, n=args.n)
            print_table(recs)
        except ValueError as e:
            print(red(f"  ✗  {e}"))

    if args.genre:
        section(f"Top {args.genre} movies")
        recs = engine.get_popular_by_genre(args.genre, n=args.n)
        print_table(recs)

    if args.search:
        section(f"Search: '{args.search}'")
        results = engine.search_movies(args.search)
        if results.empty:
            print(yellow("  No matches found."))
        else:
            for i, row in results.head(args.n).iterrows():
                print(f"    {dim(str(i+1)+'.'):>5} {cyan(row['title'])}  "
                      f"{dim(row['genres'])}")

    if args.history:
        section(f"Rating history for User {args.history}")
        try:
            history = engine.get_user_history(args.history, n=args.n)
            history.insert(0, "rank", range(1, len(history) + 1))
            print_table(history)
        except ValueError as e:
            print(red(f"  ✗  {e}"))

    if args.eval:
        action_evaluate(engine)

    if args.demo:
        action_demo(engine)


# ══════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════

def main():
    parser = build_parser()
    args   = parser.parse_args()

    # ── load / train engine ──
    engine = load_or_train_engine(force_train=args.train)

    # ── decide: non-interactive CLI or interactive menu ──
    cli_flags = (args.user or args.movie or args.genre or args.search
                 or args.history or args.eval or args.demo)

    if cli_flags:
        run_cli(args, engine)
    else:
        interactive_loop(engine)


if __name__ == "__main__":
    main()
