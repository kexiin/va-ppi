data {
  int<lower=1> N_id;
  int<lower=1> T;
  int<lower=1> P;
  matrix[N_id * T, P] X;
  array[N_id] int<lower=1, upper=T> n_obs;
  array[N_id] int<lower=0, upper=T> n_mis;
  array[N_id, T] int<lower=0, upper=T> obs_time;
  array[N_id, T] int<lower=0, upper=T> mis_time;
  matrix[N_id, T] y_obs;
  int<lower=0> N_mis_total;
}

parameters {
  vector[P] beta;
  real<lower=0.05, upper=5> sigma_within;
  real<lower=0.05, upper=5> tau_between;
}

model {
  real a = square(sigma_within);
  real b = square(tau_between);

  beta ~ normal(0, 5);
  sigma_within ~ normal(0, 1);
  tau_between ~ normal(0, 1);

  for (i in 1:N_id) {
    int O = n_obs[i];
    real residual_sum = 0;
    real residual_sum_sq = 0;

    // For an O-dimensional observed subvector with covariance a I + b J,
    // use its closed-form MVN log density. This is algebraically identical to
    // multi_normal but avoids repeated covariance allocations and factorizations.
    for (j in 1:O) {
      int t_j = obs_time[i, j];
      real residual = y_obs[i, j] - X[(i - 1) * T + t_j] * beta;
      residual_sum += residual;
      residual_sum_sq += square(residual);
    }
    target += -0.5 * (
      O * log(2 * pi())
      + (O - 1) * log(a)
      + log(a + O * b)
      + residual_sum_sq / a
      - b * square(residual_sum) / (a * (a + O * b))
    );
  }
}
