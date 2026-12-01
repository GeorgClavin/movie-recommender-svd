import numpy as np

def bias_baseline(R):
    """Overall mean plus one user effect and one movie effect."""
    known = ~np.isnan(R)
    mu = np.nanmean(R)

    # Finding how each user's average differs from overall average
    b_user = np.nanmean(R - mu, axis=1)
    residual = R - mu - b_user[:, None]

    # Count known ratings for each movie
    n_item = known.sum(axis=0)
    b_item = np.zeros(R.shape[1])
    has_rating = n_item > 0
    # Find each movie's avg remaining effect
    b_item[has_rating] = (
        np.nansum(residual, axis=0)[has_rating] / n_item[has_rating]
    )

    return mu, b_user, b_item



def baseline_matrix(R):
    """Full matrix of baseline predictions."""
    mu, b_user, b_item = bias_baseline(R)
    return mu + b_user[:, None] + b_item[None, :]

def rank_k(U, s, Vt, k):
  """Rank-k matrix from an SVD that was already computed."""
  return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]

def iterative_svd_predict(R, k, n_iter=15):
    """Model 2, then repeatedly refill gaps with the rank-k approximation."""
    # Identify the known ratings and calculate baseline predictions
    known = ~np.isnan(R)
    B = baseline_matrix(R)
    X = np.where(known, R - B, 0.0)
    # Repeatedly calculate SVD and find a rank-k approximation
    for _ in range(n_iter):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        L = rank_k(U, s, Vt, k)
        # Keep known ratings fixed and update missing residuals
        X = np.where(known, R - B, L)
    return L + B
