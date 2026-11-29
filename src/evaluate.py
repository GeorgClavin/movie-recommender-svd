import numpy as np

def split_ratings(ratings, test_frac=0.10, seed=0):
    """Hide ratings without removing a user's or movie's last training rating."""
    rng = np.random.default_rng(seed)
    is_test = np.zeros(len(ratings), dtype=bool)

    # Count ratings for each user and movie
    user_left = ratings.groupby("user").size().to_dict()
    item_left = ratings.groupby("item").size().to_dict()
    
    # Random select 10% for testing
    for pos in rng.permutation(len(ratings)):
        row = ratings.iloc[pos]
        user, item = row["user"], row["item"]

        if (rng.random() < test_frac
                and user_left[user] > 1
                and item_left[item] > 1):
            is_test[pos] = True
            user_left[user] -= 1
            item_left[item] -= 1

    # seperate into two groups (testing and training groups)
    return ratings.iloc[~is_test].copy(), ratings.iloc[is_test].copy()

N_USERS, N_ITEMS = 943, 1682

def to_matrix(df):
    """Return a user-by-movie matrix; missing ratings are np.nan."""
    # Creating empty matrix containing NaN values
    R = np.full((N_USERS, N_ITEMS), np.nan)
    # Place each known rating into its user and movie position
    R[df["user"].to_numpy() - 1,
      df["item"].to_numpy() - 1] = df["rating"].to_numpy()
    return R

def rmse(pred, truth):
    """Root mean squared error, measured in stars."""
    # Finding difference btwn predictions and actual ratings, then square it
    squared_errors = (pred - truth)**2

    # Avg the squared errors and take the square root
    return np.sqrt(np.mean(squared_errors))
