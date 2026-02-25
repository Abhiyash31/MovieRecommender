from db import init_db
from utils.ingest_data import ingest_data
from utils.similarity import recompute_user_neighbors, recompute_item_neighbors


# full rebuild from empty or already db
# run from backend/app/:
#   python -m utils.jobs


def run_pipeline():
    print("=== Step 1: init db ===")
    init_db()
    print("done\n")

    print("=== Step 2: ingest data ===")
    counts = ingest_data()
    for table, count in counts.items():
        print(f"{table}: {count:,} rows")
    print("done\n")

    print("=== Step 3: recompute user neighbors ===")
    user_neighbors_df = recompute_user_neighbors()
    print(f"neighbor pairs: {len(user_neighbors_df):,}")
    print(f"users with neighbors: {user_neighbors_df['user_id'].nunique():,}")
    print("done\n")

    print("=== Step 4: recompute item neighbors ===")
    item_neighbors_df = recompute_item_neighbors()
    print(f"neighbor pairs: {len(item_neighbors_df):,}")
    print(f"items with neighbors: {item_neighbors_df['movie_id'].nunique():,}")
    print("done\n")

    print("=== pipeline complete ===")


if __name__ == "__main__":
    run_pipeline()
