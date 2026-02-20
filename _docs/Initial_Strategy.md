## 1) Project Topic
The project topic is a **web-based recommender system for movies**. The system will support:
- user login/logout,
- viewing movies a user has already rated,
- recommending movies the user has not rated,
- recommending similar users with shared preferences.

To match the project instructions, we will implement and compare:
- **User-based collaborative filtering** (top-\(k\) similar users), and
- **Item-based collaborative filtering** (top-\(k\) similar movies).

## 2) Collecting and Storing the Data (Target Domain Decision)
### Target domain
I chose the **movie domain** because it has mature public rating datasets and rich metadata (genre, year, tags) that can improve recommendation quality.

### Data sources
- **Primary ratings data**: MovieLens (`ml-latest-small`) from GroupLens.
- **Auxiliary item information**: movie title/year/genres from MovieLens metadata files (`movies.csv`, `links.csv`, `tags.csv`).

### Data size and format
Using `ml-latest-small`:
- ~610 users
- ~9,742 movies
- ~100,836 ratings
- ~3,683 tag records
- File format: CSV (comma-separated), UTF-8 text.

Core files:
- `ratings.csv`: `userId,movieId,rating,timestamp`
- `movies.csv`: `movieId,title,genres`
- `tags.csv`: `userId,movieId,tag,timestamp`
- `links.csv`: `movieId,imdbId,tmdbId`

### Database storage plan
Store cleaned data in a relational database (PostgreSQL) with tables:
- `users(user_id)`
- `movies(movie_id, title, release_year)`
- `movie_genres(movie_id, genre)`
- `ratings(user_id, movie_id, rating, rated_at)`
- `tags(user_id, movie_id, tag, tagged_at)`
- `movie_links(movie_id, imdb_id, tmdb_id)`

Key constraints/indexes:
- Primary keys on IDs.
- Unique key on `(user_id, movie_id)` in `ratings` after deduplication.
- Indexes on `ratings.user_id`, `ratings.movie_id`, and `ratings.rated_at` for neighbor lookup and train/test slicing.

## 3) Data Preprocessing
### Original data quality
- **Strong sparsity**: each user rates only a tiny fraction of all movies.
- **Long-tail effects**: many movies have very few ratings.
- **Inconsistent metadata fields**: titles contain release year in text; some movies have `(no genres listed)`.
- **Potential duplicates/noise**: repeated user-movie interactions can occur over time.

### Strategies used to improve quality
- Remove exact duplicate rows.
- For repeated `(user_id, movie_id)` ratings, keep the latest by timestamp.
- Filter very low-activity users/items (for example, fewer than 5 ratings) to reduce unstable similarity scores.
- Parse `title` to extract `release_year`.
- Normalize genre text and map missing genre values to `Unknown`.
- Convert Unix timestamps to datetime for chronological splitting.
- Build train/test split per user (time-aware) so the test set represents future behavior.

### Additional calculations / feature engineering
- User mean rating and item mean rating.
- Centered ratings (`rating - user_mean`) for similarity and prediction stability.
- User-user and item-item similarity matrices (Pearson/cosine).
- Top-\(k\) nearest neighbors for each user/item.
- Weighted rating prediction with neighbor similarities.
- Optional baseline correction: global mean + user bias + item bias.

## 4) Report (What to include)
The report will include:
1. **Project topic**: movie recommender website and required user features.
2. **Data collection**: MovieLens source, download procedure, and imported files.
3. **Data details**: number of users/movies/ratings/tags, CSV schema, and database schema.
4. **Preprocessing**: cleaning, deduplication, filtering, normalization, and train/test strategy.
5. **Modeling approach**: user-based vs item-based collaborative filtering with top-\(k\) neighbors.
6. **Evaluation plan**: compare both methods on test data using accuracy metrics (e.g., RMSE/MAE and ranking metrics like Precision@K).
7. **System integration**: how recommendations are exposed through the web backend/frontend.
