import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds

#Part 1
file_path = 'ratings.csv'
df = pd.read_csv(file_path)
ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')

ratings_matrix = ratings_matrix.dropna(thresh=100, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=50, axis=1)

ratings_matrix_filled = ratings_matrix.fillna(2.5)
R = ratings_matrix_filled.values
user_ratings_mean = np.mean(R, axis=1)
R_demeaned = R - user_ratings_mean.reshape(-1, 1)

U, sigma, Vt = svds(R_demeaned, k=3)
S = np.diag(sigma)

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

limit = 20
x = U[:limit, 0]
y = U[:limit, 1]
z = U[:limit, 2]

ax.scatter(x, y, z, color = 'red', marker='o')
plt.show()

fig2 = plt.figure(figsize=(10, 7))
ax2 = fig2.add_subplot(111, projection='3d')

x_v = Vt[0, :limit]
y_v = Vt[1, :limit]
z_v = Vt[2, :limit]

ax2.scatter(x_v, y_v, z_v, color = 'blue' , marker='^')
plt.show()

#Part 2
file_path_2 = 'movies.csv'
movies_df = pd.read_csv(file_path_2)

all_user_predicted_ratings = np.dot (np.dot (U, S), Vt) + user_ratings_mean.reshape(-1, 1)
preds_df = pd.DataFrame(all_user_predicted_ratings, columns=ratings_matrix.columns, index=ratings_matrix.index)

def recommend_movies(user_id):
    if user_id not in preds_df.index:
        print("There is no such user")
        return

    user_predictions = preds_df.loc[user_id]
    already_rated = ratings_matrix.loc[user_id].dropna().index
    sorted_user_predictions = user_predictions.drop(already_rated).sort_values(ascending=False)

    top_10_preds = sorted_user_predictions.head(10)
    top_movies = movies_df.set_index('movieId').loc[top_10_preds.index]
    top_movies['predicted_rating'] = top_10_preds

    print(f"Top 10 recommendations for users {user_id}:")
    print(top_movies[['title', 'genres', 'predicted_rating']])

user = preds_df.index[0]
recommend_movies(user)
