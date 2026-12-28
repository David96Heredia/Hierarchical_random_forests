rm(list = ls())

# ==============================================================================
# SETUP
# ==============================================================================
repo_root <- normalizePath(getwd(), winslash = "/", mustWork = TRUE)
if (!file.exists(file.path(repo_root, "ranger", "DESCRIPTION"))) {
  stop("Open the hierarchical_alone repository as the working directory before running this script.")
}
results_root <- Sys.getenv("HRF_RESULTS_ROOT", file.path(repo_root, "results"))
pkg_path <- file.path(repo_root, "ranger")
devtools::load_all(pkg_path)

library(ggplot2)

# ==============================================================================
# Helper functions
# ==============================================================================
source(file.path(repo_root, "support_functions.R"))

alpha_val <- 1.5
beta_val  <- 1.0

# Pairwise correlations for (X1, X2, X3, X4, X5) with unit variances
rho_vec <- c(
  rho12 = 0.9,
  rho13 = 0.0,
  rho14 = 0.0,
  rho15 = 0.0,
  rho23 = 0.0,
  rho24 = 0.0,
  rho25 = 0.0,
  rho34 = 0.0,
  rho35 = 0.0,
  rho45 = 0.6
)
rho_tag <- paste0(
  "rho_",
  paste(gsub("\\.", "p", format(unname(rho_vec), trim = TRUE)), collapse = "_")
)

Sigma <- matrix(c(
  1.0,              rho_vec["rho12"], rho_vec["rho13"], rho_vec["rho14"], rho_vec["rho15"],
  rho_vec["rho12"], 1.0,              rho_vec["rho23"], rho_vec["rho24"], rho_vec["rho25"],
  rho_vec["rho13"], rho_vec["rho23"], 1.0,              rho_vec["rho34"], rho_vec["rho35"],
  rho_vec["rho14"], rho_vec["rho24"], rho_vec["rho34"], 1.0,              rho_vec["rho45"],
  rho_vec["rho15"], rho_vec["rho25"], rho_vec["rho35"], rho_vec["rho45"], 1.0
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
  
  # Z = 1_{X3 > 0}
  Z <- factor(ifelse(X_mat[, "X3"] > 0, "1", "2"), levels = c("1", "2"))
  
  df <- data.frame(
    Z  = Z,
    X1 = X_mat[, "X1"],
    X2 = X_mat[, "X2"],
    X4 = X_mat[, "X4"],
    X5 = X_mat[, "X5"]
  )
  df$y <- eval_g(df)
  df
}

add_irrelevant_nas <- function(data) {
  data$X4[data$Z == "1"] <- NA
  data$X5[data$Z == "1"] <- NA
  data$X1[data$Z == "2"] <- NA
  data$X2[data$Z == "2"] <- NA
  data
}

# fill_na_with_mean <- function(data, ref = data) {
#   out <- data
#   num_cols <- setdiff(names(out)[sapply(out, is.numeric)], "y")
#   for (col in num_cols) {
#     obs <- ref[[col]][!is.na(ref[[col]])]
#     if (length(obs) > 0) {
#       out[[col]][is.na(out[[col]])] <- mean(obs)
#     }
#   }
#   out
# }

fill_na_with_bootstrap <- function(data, ref = data, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  out <- data
  num_cols <- setdiff(names(out)[sapply(out, is.numeric)], "y")
  for (col in num_cols) {
    obs <- ref[[col]][!is.na(ref[[col]])]
    na_idx <- which(is.na(out[[col]]))
    if (length(obs) > 0 && length(na_idx) > 0) {
      out[[col]][na_idx] <- sample(obs, size = length(na_idx), replace = TRUE)
    }
  }
  out
}

num_trees <- as.integer(Sys.getenv("HRF_NUM_TREES", "100"))

fit_classical_model <- function(data, seed, M = num_trees,
                                importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_hierarchical_model <- function(data, seed, M = num_trees,
                                   importance = "sobolMDA_oob_imputed"#,
                                   # split_lookahead = FALSE
) {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    activation.var = "Z",
    always.split.variables = "Z",
    hierarchical.variable.groups = list(
      "1" = c("X1", "X2"),
      "2" = c("X4", "X5")
    ),
    # hierarchical.split.lookahead = split_lookahead,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_projected_hierarchical_model <- function(data, seed, M = num_trees,
                                             importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    activation.var = "Z",
    always.split.variables = "Z",
    hierarchical.variable.groups = list(
      "1" = c("X1", "X2"),
      "2" = c("X4", "X5")
    ),
    hierarchical.projected.splitting = TRUE,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_separate_classical_models <- function(data, seed, M = num_trees,
                                          importance = "sobolMDA",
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

# ==============================================================================
# Exact Reference Total Sobol Indices when (X1, X2, X3, X4, X5) ~ N(0, Sigma)
# and Z = 1_{X3 > 0}:
#   S_{T_j} = E[Var(Y | X_{-j}, Z)] / Var(Y)
#   S_{T_Z} = E[Var(Y | X_1, X_2, X_4, X_5)] / Var(Y)
# ==============================================================================
set.seed(2026)
N_mc <- as.numeric(Sys.getenv("HRF_MC_SIZE", "2e6"))
X_mc <- matrix(rnorm(N_mc * 5), nrow = N_mc, ncol = 5) %*% chol_Sigma
colnames(X_mc) <- c("X1", "X2", "X3", "X4", "X5")
Z_mc <- ifelse(X_mc[, "X3"] > 0, "1", "2")
g1_mc <- alpha_val * X_mc[, "X1"] * X_mc[, "X2"]
g2_mc <- beta_val  * X_mc[, "X4"] * X_mc[, "X5"]
y_mc  <- ifelse(Z_mc == "1", g1_mc, g2_mc)
var_Y <- var(y_mc)

obs_idx <- c(1, 2, 4, 5)
beta_3_obs <- solve(Sigma[obs_idx, obs_idx], Sigma[obs_idx, 3])
sd_3_obs   <- sqrt(as.numeric(Sigma[3, 3] - t(Sigma[obs_idx, 3]) %*% beta_3_obs))
mu_3_obs   <- as.numeric(X_mc[, obs_idx] %*% beta_3_obs)
p1_given_X <- pnorm(mu_3_obs / sd_3_obs)
S_T_Z      <- mean(p1_given_X * (1 - p1_given_X) * (g1_mc - g2_mc)^2) / var_Y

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
n_repeats <- as.integer(Sys.getenv("HRF_REPEATS", "10"))
EDsizes <- as.integer(strsplit(
  Sys.getenv("HRF_EDSIZES", "40,80,120,320,640,1280"),
  ",", fixed = TRUE
)[[1]])
n_test    <- as.integer(Sys.getenv("HRF_N_TEST", "400"))
# M_lookahead <- 100L # Lower for faster exploratory runs; default matches the other forests.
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

last_fits_by_edsize <- list()
last_fit_repeats_by_edsize <- integer()

for (n_train in EDsizes) {
  cat("Current EDsize:", n_train, "\n")
  for (i in seq_len(n_repeats)) {
    train_complete <- make_hierarchical_data(n_train, seed = 1000 + i)
    test_complete  <- make_hierarchical_data(n_test, seed = 2000 + i)
    
    train_with_nas <- add_irrelevant_nas(train_complete)
    test_with_nas  <- add_irrelevant_nas(test_complete)
    
    # train_mean_imp <- fill_na_with_mean(train_with_nas, ref = train_with_nas)
    # test_mean_imp  <- fill_na_with_mean(test_with_nas, ref = train_with_nas)
    
    train_boot_imp <- fill_na_with_bootstrap(train_with_nas, ref = train_with_nas, seed = 4000 + i)
    test_boot_imp  <- fill_na_with_bootstrap(test_with_nas, ref = train_with_nas, seed = 5000 + i)
    
    model_seed <- 3000 + i
    
    # Previous alternative: ordinary permutation MDA after imputation.
    # classical_perm_fit <- fit_classical_model(
    #   train_boot_imp, seed = model_seed, importance = "permutation"
    # )
    classical_proj_boot_fit <- fit_classical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    
    # Previous alternative: hierarchical Sobol-MDA with per-tree OOB imputation.
    # hier_oob_imputed_fit <- fit_hierarchical_model(
    #   train_with_nas, seed = model_seed, importance = "sobolMDA_oob_imputed"
    # )
    hier_proj_boot_fit <- fit_hierarchical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    # hier_lookahead_fit <- fit_hierarchical_model(
    #   train_with_nas, seed = model_seed, M = M_lookahead,
    #   importance = "sobolMDA_oob_imputed",
    #   split_lookahead = TRUE
    # )
    hier_projected_fit <- fit_projected_hierarchical_model(
      train_with_nas, seed = model_seed, importance = "sobolMDA"
    )
    
    separate_fit <- fit_separate_classical_models(
      train_with_nas, seed = model_seed, importance = "sobolMDA"
    )
    last_fits <- list(
      classical_proj_boot_fit = classical_proj_boot_fit,
      hier_proj_boot_fit = hier_proj_boot_fit,
      hier_projected_fit = hier_projected_fit,
      separate_fit = separate_fit
    )
    
    predictions <- list(
      "Classical (bootstrap imputed)" =
        predict(classical_proj_boot_fit, data = test_boot_imp)$predictions,
      "Hierarchical (bootstrap imputed)" =
        predict(hier_proj_boot_fit, data = test_boot_imp)$predictions,
      "Hierarchical (projected)" =
        predict(hier_projected_fit, data = test_with_nas)$predictions,
      # "Hierarchical (lookahead)" =
      #   predict(hier_lookahead_fit, data = test_with_nas)$predictions,
      "Separate forests" =
        predict_separate_classical_models(separate_fit, test_with_nas)
    )
    
    results <- rbind(results, data.frame(
      EDsize = n_train,
      Repeat = i,
      Model  = names(predictions),
      NMSE   = compute_nmse(predictions, test_complete$y),
      stringsAsFactors = FALSE
    ))
    
    sobol_oob_list <- list(
      "Classical (bootstrap imputed)" =
        classical_proj_boot_fit$variable.importance[vars],
      "Hierarchical (bootstrap imputed)" =
        hier_proj_boot_fit$variable.importance[vars],
      "Hierarchical (projected)" =
        hier_projected_fit$variable.importance[vars],
      # "Hierarchical (lookahead, sobolMDA_oob_imputed)" =
      #   hier_lookahead_fit$variable.importance[vars],
      "Separate forests" =
        extract_separate_oob_mda(separate_fit, train_with_nas, vars)
    )
    
    for (m_name in names(sobol_oob_list)) {
      sobol_oob <- as.numeric(sobol_oob_list[[m_name]])
      
      mda_results <- rbind(mda_results, data.frame(
        EDsize    = n_train,
        Repeat    = i,
        Model     = m_name,
        Variable  = vars,
        S_hat_OOB = sobol_oob,
        stringsAsFactors = FALSE
      ))
    }
  }
  last_fits_by_edsize[[as.character(n_train)]] <- last_fits
  last_fit_repeats_by_edsize[as.character(n_train)] <- n_repeats
}

batch_name <- Sys.getenv("HRF_BATCH", "all_ed_sizes")
result_tag <- paste0(batch_name, "_repeats_1_", n_repeats)
out_dir <- file.path(results_root, "dependent_benard_model", batch_name)
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# ==============================================================================
# Plot 1: NMSE convergence
# ==============================================================================


plot_title_nmse <- "Forest convergence"

graphics.off()
plot_nmse_convergence(results, n_repeats, plot_title_nmse)

pdf_nmse_file <- file.path(out_dir, paste0("nmse_convergence_", result_tag, ".pdf"))
pdf(file = pdf_nmse_file, width = 9, height = 6)
tryCatch(
  plot_nmse_convergence(results, n_repeats, plot_title_nmse),
  finally = dev.off()
)


# ==============================================================================
# Plot 2: Total Sobol index convergence
# ==============================================================================
graphics.off()
p_sobol <- plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence"
)
print(p_sobol)

pdf_sobol_file <- file.path(out_dir, paste0("sobol_convergence_", result_tag, ".pdf"))
pdf(file = pdf_sobol_file, width = 12, height = 6.5)
print(p_sobol)
dev.off()

# ==============================================================================
# First split proportions
# ==============================================================================
split_proportions(hier_proj_boot_fit, splits = 1:5)
split_proportions(hier_projected_fit, splits = 1:5)
split_proportions(classical_proj_boot_fit, splits = 1:5)

# ==============================================================================
# Save and load
# ==============================================================================
write.csv(results, file.path(out_dir, paste0("nmse_results_", result_tag, ".csv")),
          row.names = FALSE)
write.csv(mda_results, file.path(out_dir, paste0("sobol_mda_results_", result_tag, ".csv")),
          row.names = FALSE)
save(results, mda_results, indiv_Stot, EDsizes, n_repeats, n_test, num_trees, N_mc,
     last_fits_by_edsize, last_fit_repeats_by_edsize, rho_vec, rho_tag,
     file = file.path(out_dir, paste0("dependent_benard_model_", result_tag, ".RData")))

