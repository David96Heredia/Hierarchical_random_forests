rm(list = ls())

setwd("C:/Users/pc/Documents/Postdoc/R/hierarchical_alone")

# ==============================================================================
# SETUP
# ==============================================================================
repo_root <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
if (!file.exists(file.path(repo_root, "ranger", "DESCRIPTION"))) {
  stop("Open the hierarchical_alone repository as the working directory before running this script.")
}
pkg_path <- file.path(repo_root, "ranger")
devtools::load_all(pkg_path)

library(ggplot2)

# ==============================================================================
# Helper functions
# ==============================================================================
source(file.path(repo_root, "support_functions.R"))

alpha_val <- 1.5
beta_val  <- 1.0

# Full 5x5 correlation matrix for (X1, X2, X3, X4, X5) with unit variances:
# - Strong within-regime dependence: rho_12 = 0.9, rho_45 = 0.6
# - Dependence of X3 (which defines Z = 1_{X3 > 0}) on all X's, plus cross-regime correlation
Sigma <- matrix(c(
  1.0, 0.9, 0.5, 0.3, 0.2,
  0.9, 1.0, 0.4, 0.2, 0.3,
  0.5, 0.4, 1.0, 0.5, 0.4,
  0.3, 0.2, 0.5, 1.0, 0.6,
  0.2, 0.3, 0.4, 0.6, 1.0
), nrow = 5, byrow = TRUE)
colnames(Sigma) <- rownames(Sigma) <- c("X1", "X2", "X3", "X4", "X5")
chol_Sigma <- chol(Sigma)

eval_g <- function(X) {
  z_is_1 <- as.character(X[, "Z"]) == "1"
  g1 <- alpha_val * as.numeric(X[, "X1"]) * as.numeric(X[, "X2"])
  g2 <- beta_val  * as.numeric(X[, "X4"]) * as.numeric(X[, "X5"])
  ifelse(z_is_1, g1, g2)
}

make_hierarchical_data <- function(n, seed) {
  set.seed(seed)
  X_mat <- matrix(rnorm(n * 5), nrow = n, ncol = 5) %*% chol_Sigma
  colnames(X_mat) <- c("X1", "X2", "X3", "X4", "X5")
  
  # Z = 1_{X3 > 0} depends on (X1, X2, X4, X5) through Sigma
  Z <- factor(ifelse(X_mat[, "X3"] > 0, "1", "2"), levels = c("1", "2"))
  
  df <- data.frame(
    Z  = Z,
    X1 = X_mat[, "X1"],
    X2 = X_mat[, "X2"],
    X4 = X_mat[, "X4"],
    X5 = X_mat[, "X5"]
  )
  df$y <- eval_g(df) # + rnorm(n, sd = 0.2)
  df
}

add_irrelevant_nas <- function(data) {
  data$X4[data$Z == "1"] <- NA
  data$X5[data$Z == "1"] <- NA
  data$X1[data$Z == "2"] <- NA
  data$X2[data$Z == "2"] <- NA
  data
}

fill_na_with_bootstrap <- function(data, ref = data, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  out <- data
  num_cols <- setdiff(names(out)[sapply(out, is.numeric)], "y") # Filter the names of the variables X_1,...,X_d
  for (col in num_cols) { # For each X_i
    obs <- ref[[col]][!is.na(ref[[col]])] # Filter only the X_i which are not NA
    na_idx <- which(is.na(out[[col]])) # Samples for which X_i = NA
    if (length(obs) > 0 && length(na_idx) > 0) { # If we have at least element in each one of these two lists
      out[[col]][na_idx] <- sample(obs, size = length(na_idx), replace = TRUE) # Fill the NA's with the filtered values which are not NA, at random
    }
  }
  out
}

fill_na_with_joint_bootstrap <- function(data, ref = data, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  out <- data
  predictors <- setdiff(names(out)[vapply(out, is.numeric, logical(1))], "y")
  missing <- is.na(out[, predictors, drop = FALSE])
  rows_with_missing <- which(rowSums(missing) > 0L)
  if (length(rows_with_missing) == 0L) {
    return(out)
  }

  patterns <- apply(missing[rows_with_missing, , drop = FALSE], 1, function(row) {
    paste(which(row), collapse = ",")
  })
  for (pattern in unique(patterns)) {
    rows <- rows_with_missing[patterns == pattern]
    missing_predictors <- predictors[which(missing[rows[1], ])]
    donor_rows <- which(rowSums(is.na(ref[, missing_predictors, drop = FALSE])) == 0L)
    if (length(donor_rows) == 0L) {
      stop("No reference rows have observed values for an inactive predictor block.")
    }

    donors <- sample(donor_rows, length(rows), replace = TRUE)
    for (predictor in missing_predictors) {
      out[[predictor]][rows] <- ref[[predictor]][donors]
    }
  }
  out
}

fit_classical_forest <- function(data, seed, M = 100, importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_hierarchical_model <- function(data, seed, M = 100,
                                   importance = "permutation") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    activation.var = "Z",
    always.split.variables = "Z",
    hierarchical.variable.groups = list(
      "1" = c("X1", "X2"),
      "2" = c("X4", "X5")
    ),
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_separate_classical_models <- function(data, seed, M = 100,
                                          importance = "permutation",
                                          specific_predictors = list(
                                            "1" = c("X1", "X2"),
                                            "2" = c("X4", "X5")
                                          )) {
  models <- lapply(seq_along(specific_predictors), function(i) {
    level <- names(specific_predictors)[i]
    predictors <- specific_predictors[[i]]
    training_data <- data[data$Z == level, c("y", predictors), drop = FALSE]
    ranger(
      y ~ ., data = training_data, num.trees = M,
      importance = importance,
      seed = seed + i - 1L, num.threads = 1, verbose = FALSE
    )
  })
  names(models) <- names(specific_predictors)
  list(
    models = models,
    specific_predictors = specific_predictors,
    importance = importance
  )
}

predict_separate_classical_models <- function(fit, data) {
  predictions <- rep(NA_real_, nrow(data))
  for (level in names(fit$models)) {
    rows <- which(data$Z == level)
    if (length(rows) > 0L) {
      predictors <- fit$specific_predictors[[level]]
      predictions[rows] <- predict(
        fit$models[[level]], data = data[rows, predictors, drop = FALSE]
      )$predictions
    }
  }
  predictions
}

extract_separate_oob_mda <- function(fit, data, vars = c("Z", "X1", "X2", "X4", "X5")) {
  mda <- setNames(rep(NA_real_, length(vars)), vars)
  n_by_level <- sapply(fit$models, function(m) m$num.samples)
  n_total <- sum(n_by_level)
  var_y_total <- var(data$y)
  
  for (v in setdiff(vars, "Z")) {
    val <- 0
    for (level in names(fit$models)) {
      imp <- fit$models[[level]]$variable.importance
      if (v %in% names(imp)) {
        w <- n_by_level[[level]] / n_total
        if (identical(fit$importance, "sobolMDA")) {
          var_y_level <- var(data$y[data$Z == level])
          val <- val + w * imp[[v]] * (var_y_level / var_y_total)
        } else {
          val <- val + w * (imp[[v]] / (2 * var_y_total))
        }
      }
    }
    mda[[v]] <- val
  }
  mda
}

# ==============================================================================
# Exact Reference Total Sobol Indices when (X1, X2, X3, X4, X5) ~ N(0, Sigma)
# and Z = 1_{X3 > 0}:
#   S_{T_j} = E[Var(Y | X_{-j}, Z)] / Var(Y)
#   S_{T_Z} = E[Var(Y | X_1, X_2, X_4, X_5)] / Var(Y)
# ==============================================================================
set.seed(2026)
N_mc <- 2e6
X_mc <- matrix(rnorm(N_mc * 5), nrow = N_mc, ncol = 5) %*% chol_Sigma
colnames(X_mc) <- c("X1", "X2", "X3", "X4", "X5")
Z_mc <- ifelse(X_mc[, "X3"] > 0, "1", "2")
g1_mc <- alpha_val * X_mc[, "X1"] * X_mc[, "X2"]
g2_mc <- beta_val  * X_mc[, "X4"] * X_mc[, "X5"]
y_mc  <- ifelse(Z_mc == "1", g1_mc, g2_mc)
var_Y <- var(y_mc)

# 1. Exact conditional variance for Z given X_obs = (X1, X2, X4, X5):
#    X3 | X_obs ~ N(mu_{3|obs}, sd_{3|obs}^2)
obs_idx <- c(1, 2, 4, 5)
beta_3_obs <- solve(Sigma[obs_idx, obs_idx], Sigma[obs_idx, 3])
sd_3_obs   <- sqrt(as.numeric(Sigma[3, 3] - t(Sigma[obs_idx, 3]) %*% beta_3_obs))
mu_3_obs   <- as.numeric(X_mc[, obs_idx] %*% beta_3_obs)
p1_given_X <- pnorm(mu_3_obs / sd_3_obs)
S_T_Z      <- mean(p1_given_X * (1 - p1_given_X) * (g1_mc - g2_mc)^2) / var_Y

# 2. Exact conditional variance for X_j given (X_{-j}, Z = 1_{X3 > 0}):
#    Using bivariate normal conditioning for (X_j, X_3) | X_{-j, -3}:
#    Given X_{-j, -3}, (X_j, X_3) is bivariate normal with mean (mu_j, mu_3),
#    variances (v_j, v_3), and correlation r.
#    For a standard bivariate normal (U, V) with corr r:
#      Var(U | V > 0) = 1 - r^2 * (2 / pi)
#      Var(U | V <= 0) = 1 - r^2 * (2 / pi)
#    More generally, with nonzero conditional mean m3 = mu_3 / sqrt(v_3):
#      lambda_pos = dnorm(m3) / pnorm(m3)
#      Var(U | V > 0) = 1 - r^2 * lambda_pos * (lambda_pos + m3)
#      lambda_neg = dnorm(m3) / pnorm(-m3)
#      Var(U | V <= 0) = 1 - r^2 * lambda_neg * (lambda_neg - m3)
cond_var_Xj_given_Xminus_Z <- function(j_idx) {
  rem_idx <- setdiff(obs_idx, j_idx)
  sub_idx <- c(j_idx, 3L)
  S_aa <- Sigma[sub_idx, sub_idx]
  S_ab <- Sigma[sub_idx, rem_idx, drop = FALSE]
  S_bb <- Sigma[rem_idx, rem_idx]
  
  B <- S_ab %*% solve(S_bb)
  S_cond <- S_aa - B %*% t(S_ab)
  v_j <- S_cond[1, 1]
  v_3 <- S_cond[2, 2]
  r   <- S_cond[1, 2] / sqrt(v_j * v_3)
  
  mu_cond <- X_mc[, rem_idx] %*% t(B)
  m3 <- mu_cond[, 2] / sqrt(v_3)
  
  is_z1 <- Z_mc == "1"
  var_xj <- numeric(N_mc)
  
  m3_pos <- m3[is_z1]
  lam_pos <- exp(dnorm(m3_pos, log = TRUE) - pnorm(m3_pos, log.p = TRUE))
  var_xj[is_z1] <- v_j * (1 - r^2 * lam_pos * (lam_pos + m3_pos))
  
  m3_neg <- m3[!is_z1]
  lam_neg <- exp(dnorm(m3_neg, log = TRUE) - pnorm(-m3_neg, log.p = TRUE))
  var_xj[!is_z1] <- v_j * (1 - r^2 * lam_neg * (lam_neg - m3_neg))
  
  var_xj
}

var_X1_cond <- cond_var_Xj_given_Xminus_Z(1L)
var_X2_cond <- cond_var_Xj_given_Xminus_Z(2L)
var_X4_cond <- cond_var_Xj_given_Xminus_Z(4L)
var_X5_cond <- cond_var_Xj_given_Xminus_Z(5L)

is_z1 <- Z_mc == "1"
S_T_X1 <- mean(ifelse(is_z1, (alpha_val * X_mc[, "X2"])^2 * var_X1_cond, 0)) / var_Y
S_T_X2 <- mean(ifelse(is_z1, (alpha_val * X_mc[, "X1"])^2 * var_X2_cond, 0)) / var_Y
S_T_X4 <- mean(ifelse(!is_z1, (beta_val * X_mc[, "X5"])^2 * var_X4_cond, 0)) / var_Y
S_T_X5 <- mean(ifelse(!is_z1, (beta_val * X_mc[, "X4"])^2 * var_X5_cond, 0)) / var_Y

indiv_Stot <- c(
  Z  = S_T_Z,
  X1 = S_T_X1,
  X2 = S_T_X2,
  X4 = S_T_X4,
  X5 = S_T_X5
)
print(round(indiv_Stot, 5))

# ==============================================================================
# CONVERGENCE (NMSE + MDA)
# ==============================================================================
n_repeats <- 30
EDsizes   <- c(40, 80, 120, 320, 640, 1280)
n_test    <- 400
vars      <- c("Z", "X1", "X2", "X4", "X5")

results <- data.frame(
  EDsize = integer(),
  Repeat = integer(),
  Model  = character(),
  NMSE   = numeric(),
  stringsAsFactors = FALSE
)

mda_results <- data.frame(
  EDsize    = integer(),
  Repeat    = integer(),
  Model     = character(),
  Variable  = character(),
  S_hat_OOB = numeric(),
  stringsAsFactors = FALSE
)

for (n_train in EDsizes) {
  cat("Current EDsize:", n_train, "\n")
  for (i in seq_len(n_repeats)) {
    train_complete <- make_hierarchical_data(n_train, seed = 1000 + i)
    test_complete  <- make_hierarchical_data(n_test, seed = 2000 + i)
    
    train_with_nas <- add_irrelevant_nas(train_complete)
    test_with_nas  <- add_irrelevant_nas(test_complete)
    
    train_boot_imp <- fill_na_with_bootstrap(train_with_nas, ref = train_with_nas, seed = 4000 + i)
    test_boot_imp  <- fill_na_with_bootstrap(test_with_nas, ref = train_with_nas, seed = 5000 + i)
    train_joint_imp <- fill_na_with_joint_bootstrap(
      train_with_nas, ref = train_with_nas, seed = 6000 + i
    )
    test_joint_imp <- fill_na_with_joint_bootstrap(
      test_with_nas, ref = train_with_nas, seed = 7000 + i
    )
    
    model_seed <- 3000 + i
    
    classical_proj_boot_fit <- fit_classical_forest(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    classical_proj_joint_fit <- fit_classical_forest(
      train_joint_imp, seed = model_seed, importance = "sobolMDA"
    )
    hier_boot_fit <- fit_hierarchical_model(
      train_boot_imp, seed = model_seed, importance = "permutation"
    )
    hier_joint_fit <- fit_hierarchical_model(
      train_joint_imp, seed = model_seed, importance = "permutation"
    )
    hier_proj_boot_fit <- fit_hierarchical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    hier_proj_joint_fit <- fit_hierarchical_model(
      train_joint_imp, seed = model_seed, importance = "sobolMDA"
    )
    hier_na_aware_proj_fit <- fit_hierarchical_model(
      train_with_nas, seed = model_seed, importance = "hierarchical_sobolMDA"
    )
    separate_perm_fit <- fit_separate_classical_models(
      train_with_nas, seed = model_seed, importance = "permutation"
    )
    separate_proj_fit <- fit_separate_classical_models(
      train_with_nas, seed = model_seed, importance = "sobolMDA"
    )
    
    predictions <- list(
      "Classical (variable-wise fill)" =
        predict(classical_proj_boot_fit, data = test_boot_imp)$predictions,
      "Classical (joint-block fill)" =
        predict(classical_proj_joint_fit, data = test_joint_imp)$predictions,
      "Hierarchical (boot imp.)"   = predict(hier_boot_fit, data = test_boot_imp)$predictions,
      "Hierarchical (joint imp.)"  = predict(hier_joint_fit, data = test_joint_imp)$predictions,
      "Separate classical forests" = predict_separate_classical_models(separate_perm_fit, test_with_nas)
    )
    
    results <- rbind(results, data.frame(
      EDsize = n_train,
      Repeat = i,
      Model  = names(predictions),
      NMSE   = compute_nmse(predictions, test_complete$y),
      stringsAsFactors = FALSE
    ))
    
    var_y_train <- var(train_complete$y)
    sobol_oob_list <- list(
      "Classical forest (variable-wise fill, Sobol-MDA)" =
        classical_proj_boot_fit$variable.importance[vars],
      "Classical forest (joint-block fill, Sobol-MDA)" =
        classical_proj_joint_fit$variable.importance[vars],
      "Hierarchical (variable-wise fill, permutation)" =
        hier_boot_fit$variable.importance[vars] /
        (2 * var_y_train),
      "Hierarchical (joint-block fill, permutation)" =
        hier_joint_fit$variable.importance[vars] /
        (2 * var_y_train),
      "Hierarchical (variable-wise fill, Sobol-MDA)" =
        hier_proj_boot_fit$variable.importance[vars],
      "Hierarchical (joint-block fill, Sobol-MDA)" =
        hier_proj_joint_fit$variable.importance[vars],
      "Hierarchical (structural NA, NA-aware Sobol-MDA)" =
        hier_na_aware_proj_fit$variable.importance[vars],
      "Separate forests (perm. MDA)" = extract_separate_oob_mda(separate_perm_fit, train_with_nas, vars),
      "Separate forests (Sobol-MDA)" = extract_separate_oob_mda(separate_proj_fit, train_with_nas, vars)
    )
    
    for (m_name in names(sobol_oob_list)) {
      mda_results <- rbind(mda_results, data.frame(
        EDsize    = n_train,
        Repeat    = i,
        Model     = m_name,
        Variable  = vars,
        S_hat_OOB = as.numeric(sobol_oob_list[[m_name]]),
        stringsAsFactors = FALSE
      ))
    }
  }
}

out_dir <- file.path(repo_root, "results", "dependent_benard_model")
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# ==============================================================================
# Plot 1: NMSE convergence
# ==============================================================================
graphics.off()
plot_nmse_convergence(results, n_repeats, "Forest convergence (full dependence)")

pdf_nmse_file <- file.path(out_dir, "nmse_convergence_dependent_benard_multiple_methods.pdf")
pdf(file = pdf_nmse_file, width = 9, height = 6)
tryCatch(
  plot_nmse_convergence(results, n_repeats, "Forest convergence (full dependence)"),
  finally = dev.off()
)

# ==============================================================================
# Plot 2: Total Sobol index convergence
# ==============================================================================
graphics.off()
plot_sobol_convergence(mda_results, indiv_Stot, n_repeats, "Total Sobol index convergence")

pdf_sobol_file <- file.path(out_dir, "sobol_convergence_multiple_results.pdf")
pdf(file = pdf_sobol_file, width = 12, height = 6.5)
plot_sobol_convergence(mda_results, indiv_Stot, n_repeats, "Total Sobol index convergence")
dev.off()

# ==============================================================================
# Save
# ==============================================================================
save.image(file = file.path(out_dir, "dependent_benard_model_multiple_methods.RData"))
