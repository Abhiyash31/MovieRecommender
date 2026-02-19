# Development of a Recommender System Website

There are many user ratings datasets available online. This includes:

1. **MovieLens movie ratings**: <https://grouplens.org/datasets/movielens/>
2. **lastFM million song dataset**: <http://labrosa.ee.columbia.edu/millionsong/lastfm>
3. **Other data sets**: <https://gist.github.com/entaroadun/1653794>

In addition to the ratings data, you should try to incorporate other information as well to improve the recommendation (e.g., in movie recommendation, add information about movie genre, actors, directors, etc).

Below is a summary of the tasks you need to perform to complete the project.

## 1. Apply User-Based and Item-Based Recommendation Algorithms

- For each user, calculate its top-`k` nearest neighbors (i.e., other users who share the most similar item preferences). Use the weighted average ratings of the neighbors to estimate whether the user likes an item he/she has not rated.
- For each item, calculate its top-`k` nearest neighbors (i.e., other items whose ratings are most correlated to it). Use the weighted average ratings of the user on the most similar items to estimate whether the user likes an item he/she has not rated.

## 2. Create Training and Test Sets and Compare Performance

- Create training and test sets from the data.
- Compare the performance of the two approaches described above in terms of their accuracy on the test set.
- You are free to consider other approaches as well (e.g., Mahout's recommender system).

## 3. Develop a Web-Based Interface

Provide the following functionalities:

- Allows a user to login and logout from the system.
- Displays items the user has rated.
- Provide recommendation to items the user has not rated.
- Provide recommendation of other users who share similar preference.
