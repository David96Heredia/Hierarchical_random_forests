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
source(file.path(repo_root, "support_functions.R"))

# ==============================================================================
# DGP: 3 activation levels ("1", "2", "3"), shared variable X1, independent X's
# All correlations set to 0 for independence across X1..X5 and U (and thus Z)
# ==============================================================================
alpha_1 <- 1.5
alpha_2 <- 1.2
alpha_3 <- 1.0

# Pairwise correlations for (X1, X2, X3, X4, X5, U) with unit variances:
# 15 pairs total, all set to 0 for full independence
rho_vec <- c(
  rho12 = 0.7,
  rho13 = 0.5,
  rho14 = 0.4,
  rho15 = 0.3,
  rho1U = 0.0,
  rho23 = 0.0,
  rho24 = 0.0,
  rho25 = 0.0,
  rho2U = 0.0,
  rho34 = 0.0,
  rho35 = 0.0,
  rho3U = 0.0,
  rho45 = 0.6,
  rho4U = 0.0,
  rho5U = 0.0
)


Sigma <- matrix(c(
  1.0,              rho_vec["rho12"], rho_vec["rho13"], rho_vec["rho14"], rho_vec["rho15"], rho_vec["rho1U"],
  rho_vec["rho12"], 1.0,              rho_vec["rho23"], rho_vec["rho24"], rho_vec["rho25"], rho_vec["rho2U"],
  rho_vec["rho13"], rho_vec["rho23"], 1.0,              rho_vec["rho34"], rho_vec["rho35"], rho_vec["rho3U"],
  rho_vec["rho14"], rho_vec["rho24"], rho_vec["rho34"], 1.0,              rho_vec["rho45"], rho_vec["rho4U"],
  rho_vec["rho15"], rho_vec["rho25"], rho_vec["rho35"], rho_vec["rho45"], 1.0,              rho_vec["rho5U"],
  rho_vec["rho1U"], rho_vec["rho2U"], rho_vec["rho3U"], rho_vec["rho4U"], rho_vec["rho5U"], 1.0
), nrow = 6, byrow = TRUE)
colnames(Sigma) <- rownames(Sigma) <- c("X1", "X2", "X3", "X4", "X5", "U")
chol_Sigma <- chol(Sigma)

cut1 <- qnorm(1 / 3)
cut2 <- qnorm(2 / 3)

u_to_z <- function(u) {
  factor(
    ifelse(u <= cut1, "1", ifelse(u <= cut2, "2", "3")),
    levels = c("1", "2", "3")
  )
}

eval_g <- function(X) {
  z_chr <- as.character(X[, "Z"])
  x1 <- as.numeric(X[, "X1"])
  x2 <- as.numeric(X[, "X2"])
  x3 <- as.numeric(X[, "X3"])
  x4 <- as.numeric(X[, "X4"])
  x5 <- as.numeric(X[, "X5"])
  
  g1 <- alpha_1 * x1 * x2
  g2 <- alpha_2 * x1 * x3
  g3 <- alpha_3 * x1 * (x4 + x5)
  
  ifelse(z_chr == "1", g1, ifelse(z_chr == "2", g2, g3))
}

make_hierarchical_data <- function(n, seed) {
  set.seed(seed)
  mat <- matrix(rnorm(n * 6), nrow = n, ncol = 6) %*% chol_Sigma
  colnames(mat) <- c("X1", "X2", "X3", "X4", "X5", "U")
  
  df <- data.frame(
    Z  = u_to_z(mat[, "U"]),
    X1 = mat[, "X1"],
    X2 = mat[, "X2"],
    X3 = mat[, "X3"],
    X4 = mat[, "X4"],
    X5 = mat[, "X5"]
  )
  df$y <- eval_g(df)
  df
}

add_irrelevant_nas <- function(data) {
  data$X3[data$Z == "1"] <- NA
  data$X4[data$Z == "1"] <- NA
  data$X5[data$Z == "1"] <- NA
  
  data$X2[data$Z == "2"] <- NA
  data$X4[data$Z == "2"] <- NA
  data$X5[data$Z == "2"] <- NA
  
  data$X2[data$Z == "3"] <- NA
  data$X3[data$Z == "3"] <- NA
  data
}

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

fit_hierarchical_model <- function(data, seed, M = num_trees,
                                   importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    activation.var = "Z",
    always.split.variables = "Z",
    hierarchical.variable.groups = list(
      "1" = c("X1", "X2"),
      "2" = c("X1", "X3"),
      "3" = c("X1", "X4", "X5")
    ),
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
      "2" = c("X1", "X3"),
      "3" = c("X1", "X4", "X5")
    ),
    hierarchical.projected.splitting = TRUE,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_separate_classical_models <- function(data, seed, M = num_trees,
                                          importance = "sobolMDA",
                                          shared_predictors = "X1",
                                          specific_predictors = list(
                                            "1" = "X2",
                                            "2" = "X3",
                                            "3" = c("X4", "X5")
                                          )) {
  models <- lapply(seq_along(specific_predictors), function(i) {
    level <- names(specific_predictors)[i]
    predictors <- unique(c(shared_predictors, specific_predictors[[i]]))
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
    shared_predictors = shared_predictors,
    specific_predictors = specific_predictors,
    importance = importance
  )
}

# ==============================================================================
# Reference Total Sobol Indices via conditional Gaussian expectation of U
# S_{T_j} = E[Var(Y | X_{-j}, Z)] / Var(Y)
# S_{T_Z} = E[Var(Y | X_1, X_2, X_3, X_4, X_5)] / Var(Y)
# ==============================================================================
set.seed(2026)
N_mc <- as.numeric(Sys.getenv("HRF_MC_SIZE", "2e6"))
mc_mat <- matrix(rnorm(N_mc * 6), nrow = N_mc, ncol = 6) %*% chol_Sigma
colnames(mc_mat) <- c("X1", "X2", "X3", "X4", "X5", "U")
Z_mc <- u_to_z(mc_mat[, "U"])

g1_mc <- alpha_1 * mc_mat[, "X1"] * mc_mat[, "X2"]
g2_mc <- alpha_2 * mc_mat[, "X1"] * mc_mat[, "X3"]
g3_mc <- alpha_3 * mc_mat[, "X1"] * (mc_mat[, "X4"] + mc_mat[, "X5"])
y_mc  <- ifelse(Z_mc == "1", g1_mc, ifelse(Z_mc == "2", g2_mc, g3_mc))
var_Y <- var(y_mc)

# Conditional law of U given X_obs = (X1, X2, X3, X4, X5)
obs_idx <- 1:5
beta_u_obs <- solve(Sigma[obs_idx, obs_idx], Sigma[obs_idx, 6])
sd_u_obs   <- sqrt(as.numeric(Sigma[6, 6] - t(Sigma[obs_idx, 6]) %*% beta_u_obs))
mu_u_obs   <- as.numeric(mc_mat[, obs_idx] %*% beta_u_obs)

p1_x <- pnorm((cut1 - mu_u_obs) / sd_u_obs)
p2_x <- pnorm((cut2 - mu_u_obs) / sd_u_obs) - p1_x
p3_x <- 1 - pnorm((cut2 - mu_u_obs) / sd_u_obs)

mean_g_given_x <- p1_x * g1_mc + p2_x * g2_mc + p3_x * g3_mc
var_y_given_x  <- p1_x * (g1_mc - mean_g_given_x)^2 +
  p2_x * (g2_mc - mean_g_given_x)^2 +
  p3_x * (g3_mc - mean_g_given_x)^2
S_T_Z <- mean(var_y_given_x) / var_Y

# Conditional law of (X_j, U) given X_{-j} for each j in 1:5
cond_var_Xj_given_Xminus_Z <- function(j_idx) {
  rem_idx <- setdiff(obs_idx, j_idx)
  sub_idx <- c(j_idx, 6L)
  S_aa <- Sigma[sub_idx, sub_idx]
  S_ab <- Sigma[sub_idx, rem_idx, drop = FALSE]
  S_bb <- Sigma[rem_idx, rem_idx]
  
  B <- S_ab %*% solve(S_bb)
  S_cond <- S_aa - B %*% t(S_ab)
  v_j <- S_cond[1, 1]
  v_u <- S_cond[2, 2]
  sd_u <- sqrt(v_u)
  r   <- S_cond[1, 2] / sqrt(v_j * v_u)
  
  mu_cond <- mc_mat[, rem_idx, drop = FALSE] %*% t(B)
  mu_j <- mu_cond[, 1]
  mu_u <- mu_cond[, 2]
  
  z1 <- (cut1 - mu_u) / sd_u
  z2 <- (cut2 - mu_u) / sd_u
  
  trunc_norm_moments <- function(a, b, is_low, is_high) {
    if (is_low) {
      pr <- pnorm(b)
      ez <- ifelse(pr > 0, -exp(dnorm(b, log = TRUE) - pnorm(b, log.p = TRUE)), 0)
      t_b <- ifelse(is.finite(b), b * exp(dnorm(b, log = TRUE) - pnorm(b, log.p = TRUE)), 0)
      varz <- ifelse(pr > 0, pmax(0, 1 - t_b - ez^2), 0)
    } else if (is_high) {
      pr <- pnorm(-a)
      ez <- ifelse(pr > 0, exp(dnorm(a, log = TRUE) - pnorm(-a, log.p = TRUE)), 0)
      t_a <- ifelse(is.finite(a), a * exp(dnorm(a, log = TRUE) - pnorm(-a, log.p = TRUE)), 0)
      varz <- ifelse(pr > 0, pmax(0, 1 + t_a - ez^2), 0)
    } else {
      pr <- pmax(0, pnorm(b) - pnorm(a))
      fa <- dnorm(a)
      fb <- dnorm(b)
      ez <- ifelse(pr > 1e-15, (fa - fb) / pr, 0.5 * (a + b))
      ta <- ifelse(is.finite(a), a * fa, 0)
      tb <- ifelse(is.finite(b), b * fb, 0)
      varz <- ifelse(pr > 1e-15, pmax(0, 1 + (ta - tb) / pr - ez^2), 0)
    }
    list(pr = pr, ez = ez, varz = varz)
  }
  
  m1 <- trunc_norm_moments(-Inf, z1, is_low = TRUE, is_high = FALSE)
  m2 <- trunc_norm_moments(z1, z2, is_low = FALSE, is_high = FALSE)
  m3 <- trunc_norm_moments(z2, Inf, is_low = FALSE, is_high = TRUE)
  
  var_k1 <- v_j * (1 - r^2) + (r^2) * v_j * m1$varz
  var_k2 <- v_j * (1 - r^2) + (r^2) * v_j * m2$varz
  var_k3 <- v_j * (1 - r^2) + (r^2) * v_j * m3$varz
  
  mean_xj_k1 <- mu_j + sqrt(v_j) * r * m1$ez
  mean_xj_k2 <- mu_j + sqrt(v_j) * r * m2$ez
  mean_xj_k3 <- mu_j + sqrt(v_j) * r * m3$ez
  
  list(
    p1 = m1$pr, p2 = m2$pr, p3 = m3$pr,
    v1 = var_k1, v2 = var_k2, v3 = var_k3,
    e1 = mean_xj_k1, e2 = mean_xj_k2, e3 = mean_xj_k3
  )
}

c1 <- cond_var_Xj_given_Xminus_Z(1L)
c2 <- cond_var_Xj_given_Xminus_Z(2L)
c3 <- cond_var_Xj_given_Xminus_Z(3L)
c4 <- cond_var_Xj_given_Xminus_Z(4L)
c5 <- cond_var_Xj_given_Xminus_Z(5L)

S_T_X1 <- mean(
  c1$p1 * (alpha_1 * mc_mat[, "X2"])^2 * c1$v1 +
    c1$p2 * (alpha_2 * mc_mat[, "X3"])^2 * c1$v2 +
    c1$p3 * (alpha_3 * (mc_mat[, "X4"] + mc_mat[, "X5"]))^2 * c1$v3
) / var_Y

S_T_X2 <- mean(c2$p1 * (alpha_1 * mc_mat[, "X1"])^2 * c2$v1) / var_Y
S_T_X3 <- mean(c3$p2 * (alpha_2 * mc_mat[, "X1"])^2 * c3$v2) / var_Y
S_T_X4 <- mean(c4$p3 * (alpha_3 * mc_mat[, "X1"])^2 * c4$v3) / var_Y
S_T_X5 <- mean(c5$p3 * (alpha_3 * mc_mat[, "X1"])^2 * c5$v3) / var_Y

indiv_Stot <- c(
  Z  = S_T_Z,
  X1 = S_T_X1,
  X2 = S_T_X2,
  X3 = S_T_X3,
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
n_test <- as.integer(Sys.getenv("HRF_N_TEST", "400"))
vars      <- c("Z", "X1", "X2", "X3", "X4", "X5")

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
    
    model_seed <- 3000 + i
    
    classical_proj_boot_fit <- fit_classical_forest(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    hier_proj_boot_fit <- fit_hierarchical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    hier_projected_fit <- fit_projected_hierarchical_model( # importance is sobolMDA by default
      train_with_nas, seed = model_seed
    )
    separate_proj_fit <- fit_separate_classical_models(
      train_with_nas, seed = model_seed, importance = "sobolMDA"
    )
    
    predictions <- list(
      "Classical (variable-wise fill)" =
        predict(classical_proj_boot_fit, data = test_boot_imp)$predictions,
      "Hierarchical (variable-wise fill)" =
        predict(hier_proj_boot_fit, data = test_boot_imp)$predictions,
      "Hierarchical (projected)" =
        predict(hier_projected_fit, data = test_with_nas)$predictions,
      "Separate forests" =
        predict_separate_classical_models(separate_proj_fit, test_with_nas)
    )
    
    results <- rbind(results, data.frame(
      EDsize = n_train,
      Repeat = i,
      Model  = names(predictions),
      NMSE   = compute_nmse(predictions, test_complete$y),
      stringsAsFactors = FALSE
    ))
    
    sobol_oob_list <- list(
      "Classical forest (variable-wise fill, Sobol-MDA)" =
        classical_proj_boot_fit$variable.importance[vars],
      "Hierarchical (variable-wise fill, Sobol-MDA)" =
        hier_proj_boot_fit$variable.importance[vars],
      "Hierarchical (projected, Sobol-MDA)" =
        hier_projected_fit$variable.importance[vars],
      "Separate forests (Sobol-MDA)" =
        extract_separate_oob_mda(separate_proj_fit, train_with_nas, vars)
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

out_dir <- file.path(results_root, "three_regime_shared_x1")
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# ==============================================================================
# Plot 1: NMSE convergence
# ==============================================================================
graphics.off()
plot_nmse_convergence(results, n_repeats, "Forest convergence (3 regimes, shared X1)")

pdf_nmse_file <- file.path(out_dir, paste0("nmse_convergence_selected_sobol__indepZ_withinblock_x1corr.pdf"))
pdf(file = pdf_nmse_file, width = 9, height = 6)
plot_nmse_convergence(results, n_repeats, "Forest convergence (3 regimes, shared X1)")
dev.off()

# ==============================================================================
# Plot 2: Total Sobol index convergence
# ==============================================================================
graphics.off()
p_sobol <- plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence (3 regimes, shared X1)"
)
print(p_sobol)

pdf_sobol_file <- file.path(out_dir, paste0("sobol_convergence_selected_sobol_indepZ_withinblock_x1corr.pdf"))
pdf(file = pdf_sobol_file, width = 12, height = 6.5)
print(p_sobol)
dev.off()

# ==============================================================================
# First split proportions
# ==============================================================================

split_proportions(hier_projected_fit, splits = 1:11)
split_proportions(hier_proj_boot_fit, splits = 1:11)
split_proportions(classical_proj_boot_fit, splits = 1:11)

# ==============================================================================
# Save
# ==============================================================================

save.image(file = file.path(out_dir, paste0("three_regime_shared_x1_selected_sobol_indepZ_withinblock_x1corr.RData")))

#setwd("C:/Users/pc/Documents/Postdoc/R/hierarchical_alone")
#out_dir <- file.path(repo_root, "results", "three_regime_shared_x1")

#load(file = file.path(out_dir, paste0("three_regime_shared_x1_selected_sobol_indepZ_withinblock_x1corr.RData")))
