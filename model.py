"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    x_copy = X.copy()
    means = np.nanmean(x_copy, axis=0)

    nans = np.isnan(x_copy)
    nans_means = np.isnan(means)

    col = np.where(nans_means, 0, means)

    new_matrix = np.where(nans, col, x_copy)

    return new_matrix

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    q1 = np.percentile(X, 25, axis=0)
    q3 = np.percentile(X, 75, axis=0)

    iqr = q3 - q1

    lower = q1 - (k * iqr)
    upper = q3 + (k * iqr)

    return (lower, upper)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    

    return np.clip(X, lower, upper)

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    ri = numerator / (denominator + eps)

    return ri

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    col_2d = col.reshape(-1, 1)

    return np.concatenate([X, col_2d], axis=1)

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    uniq = np.unique(labels)
    labels_2d = labels.reshape(-1, 1)

    bool_mask = labels_2d == uniq

    return bool_mask.astype(float)

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    std = np.where(std == 0, 1.0, std)

    return (mean, std)

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    transform = (X - mean) / std

    return transform

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    N = X.shape[0]
    ones_matrix = np.ones((N, 1))

    return np.concatenate([ones_matrix, X], axis=1)

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.RandomState(seed)

    return rng.permutation(n_samples)

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    n = len(indices)
    n_train = int(n * train_ratio)
    n_validation = int(n * val_ratio)

    train = indices[0: n_train]
    validation = indices[n_train: n_train + n_validation]
    test = indices[n_train + n_validation:]

    return (train, validation, test)

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    x_sub = X[indices]
    y_sub = y[indices]

    return (x_sub, y_sub)

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.

    theta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    y_hat = X @ theta

    return y_hat

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    val = np.abs(y_true - y_pred)
    mae = np.mean(val)

    return float(mae)

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    residual = y_true - y_pred
    squared = residual ** 2
    mean = np.mean(squared)

    root = np.sqrt(mean)

    return float(root)

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)

    if ss_tot == 0:
        return 0.0
    else:
        return 1.0 - ss_res / ss_tot

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    r = y_true - y_pred
    r_mean = float(np.mean(r))
    r_std = float(np.std(r))
    abso = np.abs(r)
    median_abs = float(np.median(abso))

    return {
        "mean": r_mean,
        "std": r_std,
        "median_abs": median_abs
    }

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    mean_nan = impute_nan_with_mean(X)
    lower, upper = compute_iqr_bounds(mean_nan, iqr_k)
    clip = clip_columns(mean_nan, lower, upper)

    return clip

# Step 20 - assemble_feature_matrix
import numpy as np
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...
    num = X_num[:, ratio_num_idx]
    den = X_num[:, ratio_den_idx]

    ratio = make_ratio_feature(num, den)
    col_2d = append_column(X_num, ratio)

    if cat_labels is not None:
        encode = one_hot_encode(cat_labels)
        col_2d = np.hstack((col_2d, encode))
    
    return col_2d

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    n_samples = X.shape[0]

    shuffled = make_shuffled_indices(n_samples, seed)
    train, validation, test = partition_indices(shuffled, train_ratio, val_ratio)
    
    x_train, y_train = subset_xy(X, y, train)
    x_val, y_val = subset_xy(X, y, validation)
    x_test, y_test = subset_xy(X, y, test)

    return {
        'X_train': x_train,
        'y_train': y_train,
        'X_val': x_val,
        'y_val': y_val,
        'X_test': x_test,
        'y_test': y_test
    }

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # TODO: Fit standardizer on train, transform all splits, prepend bias...
    x_train = splits['X_train']
    mean, std = fit_standardizer(x_train)

    std_splits = splits.copy()

    for key in ['X_train', 'X_val', 'X_test']:
        mtx = splits[key]
        new_mtx = apply_standardizer(mtx, mean, std)

        ones_mtx = add_bias_column(new_mtx)

        std_splits[key] = ones_mtx

    return (std_splits, mean, std)

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r_squared(y_true, y_pred)
    rsdsmm = residual_summary(y_true, y_pred)

    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'residual_summary': rsdsmm
    }

# Step 24 - house_price_pipeline
def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    # TODO: Run full clean->featurize->split->standardize->OLS->evaluate pipeline...
    pass
    X_clean = prepare_cleaned_features(X, iqr_k=iqr_k)
    X_feat = assemble_feature_matrix(X_clean, ratio_num_idx, ratio_den_idx, cat_labels=cat_labels)
    splits = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)
    std_splits, _, _ = standardize_and_add_bias(splits)

    theta = ols_fit(std_splits['X_train'], std_splits['y_train'])
    y_val_hat = ols_predict(std_splits['X_val'], theta)
    y_test_hat = ols_predict(std_splits['X_test'], theta)

    val_metric = evaluate_predictions(std_splits['y_val'], y_val_hat)
    test_metric = evaluate_predictions(std_splits['y_test'], y_test_hat)

    return {
        'theta': theta,
        'y_test': std_splits['y_test'],
        'y_test_pred': y_test_hat,
        'test_metrics': test_metric,
        'val_metrics': val_metric
    }

