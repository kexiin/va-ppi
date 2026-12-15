# Correctly specified Gaussian MI for Simulation I.
# Usage: Rscript mi_gaussian_sim1.R STAN_FILE CHAINS ITER_WARMUP ITER_SAMPLING INPUT_CSV OUTPUT_CSV M SEED
# The observed-data likelihood N(D beta, sigma_w^2 I + tau_b^2 J) is sampled in Stan
# (subjects with >= 1 observed outcome); for M posterior draws spaced across the
# chains, missing outcomes are drawn from their conditional Gaussian distribution
# (all-missing subjects from the marginal). Output: imputation, row_index, Y_imp.
args <- commandArgs(trailingOnly = TRUE)
stan_file <- args[[1]]; chains <- as.integer(args[[2]])
iter_warmup <- as.integer(args[[3]]); iter_sampling <- as.integer(args[[4]])
input_csv <- args[[5]]; output_csv <- args[[6]]
m <- as.integer(args[[7]]); seed <- as.integer(args[[8]])
if (nzchar(Sys.getenv("CMDSTAN"))) cmdstanr::set_cmdstan_path(Sys.getenv("CMDSTAN"))

df <- read.csv(input_csv, check.names = FALSE)
df <- df[order(df$id, df$time), ]
id_levels <- sort(unique(df$id))
df$id_index <- match(df$id, id_levels)
X <- cbind(1, df$time, df$x1, df$x2)
T <- length(unique(df$time))
mis_idx <- which(is.na(df$Y))
y_mat <- matrix(df$Y, nrow = length(id_levels), ncol = T, byrow = TRUE)
likelihood_subject <- rowSums(!is.na(y_mat)) > 0
likelihood_ids <- id_levels[likelihood_subject]

mod <- cmdstanr::cmdstan_model(stan_file, quiet = TRUE)
fit_df <- df[df$id %in% likelihood_ids, ]
X_fit <- cbind(1, fit_df$time, fit_df$x1, fit_df$x2)
obs_time <- matrix(0L, nrow = length(likelihood_ids), ncol = T)
mis_time <- matrix(0L, nrow = length(likelihood_ids), ncol = T)
y_obs <- matrix(0, nrow = length(likelihood_ids), ncol = T)
n_obs <- integer(length(likelihood_ids))
n_mis <- integer(length(likelihood_ids))
for (i in seq_along(likelihood_ids)) {
  subj <- df[df$id == likelihood_ids[i], ]
  obs_t <- which(!is.na(subj$Y))
  mis_t <- which(is.na(subj$Y))
  n_obs[i] <- length(obs_t)
  n_mis[i] <- length(mis_t)
  obs_time[i, seq_along(obs_t)] <- obs_t
  mis_time[i, seq_along(mis_t)] <- mis_t
  y_obs[i, seq_along(obs_t)] <- subj$Y[obs_t]
}
fit <- mod$sample(
  data = list(
    N_id = length(likelihood_ids),
    T = T,
    P = ncol(X_fit),
    X = X_fit,
    n_obs = n_obs,
    n_mis = n_mis,
    obs_time = obs_time,
    mis_time = mis_time,
    y_obs = y_obs,
    N_mis_total = sum(n_mis)
  ),
  seed = seed,
  chains = chains,
  parallel_chains = 1,
  iter_warmup = iter_warmup,
  iter_sampling = iter_sampling,
  adapt_delta = 0.95,
  refresh = 0
)

draws <- fit$draws(
  variables = c("beta", "sigma_within", "tau_between"),
  format = "matrix"
)
draws <- draws[apply(draws, 1, function(x) all(is.finite(x))), , drop = FALSE]
beta_columns <- paste0("beta[", seq_len(ncol(X)), "]")
sigma_within_column <- "sigma_within"
tau_between_column <- "tau_between"
draw_ids <- round(seq(1, nrow(draws), length.out = m))
missing_position <- integer(nrow(df))
missing_position[mis_idx] <- seq_along(mis_idx)
pattern_key <- apply(!is.na(y_mat), 1, paste0, collapse = "")
pattern_ids <- split(seq_along(id_levels), pattern_key)
imputed_values <- matrix(NA_real_, nrow = length(mis_idx), ncol = m)
set.seed(seed + 104729L)

for (draw_number in seq_along(draw_ids)) {
  draw_id <- draw_ids[draw_number]
  beta_draw <- as.numeric(draws[draw_id, beta_columns])
  sigma_within_draw <- as.numeric(draws[draw_id, sigma_within_column])
  tau_between_draw <- as.numeric(draws[draw_id, tau_between_column])
  a <- sigma_within_draw^2
  b <- tau_between_draw^2
  mu_mat <- matrix(X %*% beta_draw, nrow = length(id_levels), ncol = T, byrow = TRUE)

  for (ids in pattern_ids) {
    obs_t <- which(!is.na(y_mat[ids[1], ]))
    mis_t <- which(is.na(y_mat[ids[1], ]))
    if (length(mis_t) == 0) {
      next
    }
    # For Sigma_Y = a I + b J and q observed outcomes, the exact
    # conditional-regression matrix is b / (a + q b) times an all-ones
    # matrix.  This avoids an unnecessary numerical matrix inverse.
    q <- length(obs_t)
    r <- length(mis_t)
    conditional_mean <- mu_mat[ids, mis_t, drop = FALSE]
    if (q > 0) {
      A <- matrix(b / (a + q * b), nrow = r, ncol = q)
      conditional_mean <- conditional_mean +
        (y_mat[ids, obs_t, drop = FALSE] - mu_mat[ids, obs_t, drop = FALSE]) %*% t(A)
    }
    conditional_cov <- a * diag(r) +
      (a * b / (a + q * b)) * matrix(1, r, r)
    conditional_draw <- conditional_mean +
      matrix(rnorm(length(ids) * length(mis_t)), nrow = length(ids)) %*% chol(conditional_cov)
    target_rows <- unlist(lapply(ids, function(i) (i - 1) * T + mis_t), use.names = FALSE)
    imputed_values[missing_position[target_rows], draw_number] <- as.vector(t(conditional_draw))
  }
}

out <- do.call(rbind, lapply(seq_len(m), function(k) {
  data.frame(imputation = k, row_index = mis_idx, Y_imp = imputed_values[, k])
}))
write.csv(out, output_csv, row.names = FALSE)
