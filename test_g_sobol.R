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

library(sensitivity)
library(ggplot2)

# ==============================================================================
# Helper functions
# ==============================================================================

source(file.path(repo_root, "support_functions.R"))

simplified <- 0L
no_perturb <- 1L

tag_suffix <- if (simplified == 1L) "_simplified" else ""
tag_suffix2 <- if (no_perturb == 1L) "_no_perturb" else ""

if (simplified == 1L) {
  a_vec <- c(0, 0, 1, 2)
  b_vec <- c(0, 0, 1, 2)
  vars_1 <- c("X1", "X2", "X3", "X4")
  vars_2 <- c("X1", "X2", "X5", "X6")
  x_names <- paste0("X", 1:6)
  g2_offset <- 0.5
  shared_preds <- c("X1", "X2")
  specific_preds <- list(
    "1" = c("X3", "X4"),
    "2" = c("X5", "X6")
  )
  plot_title_nmse <- "Forest convergence (g-Sobol 2 regimes, 6 vars)"
} else {
  a_vec <- c(0, 1, 9, 99)
  b_vec <- c(0, 1, 9, 99, 0, 1, 9, 99)
  vars_1 <- paste0("X", 1:4)
  vars_2 <- paste0("X", 1:8)
  x_names <- paste0("X", 1:8)
  g2_offset <- 0.0
  shared_preds <- paste0("X", 1:4)
  specific_preds <- list(
    "1" = character(0),
    "2" = paste0("X", 5:8)
  )
  plot_title_nmse <- "Forest convergence (g-Sobol 2 regimes, 8 vars)"
}

eval_g1 <- function(X) {
  out <- rep(1, nrow(X))
  for (j in seq_along(vars_1)) {
    xj <- X[, vars_1[j]]
    out <- out * ((abs(4 * xj - 2) + a_vec[j]) / (1 + a_vec[j]))
  }
  out
}

eval_g2 <- function(X) {
  out <- rep(1, nrow(X))
  for (j in seq_along(vars_2)) {
    xj <- X[, vars_2[j]]
    out <- out * ((abs(4 * xj - 2) + b_vec[j]) / (1 + b_vec[j]))
  }
  out
}

eval_g_noiseless <- function(X) {
  z_is_1 <- as.character(X[, "Z"]) == "1"
  g1 <- eval_g1(X)
  g2 <- eval_g2(X)
  ifelse(z_is_1, g1, g2 + g2_offset)
}

make_hierarchical_data <- function(n, seed) {
  set.seed(seed)
  x_mat <- matrix(runif(n * length(x_names)), nrow = n, ncol = length(x_names))
  colnames(x_mat) <- x_names
  df <- cbind(
    data.frame(Z = factor(sample(c("1", "2"), n, replace = TRUE), levels = c("1", "2"))),
    as.data.frame(x_mat)
  )
  df$y <- eval_g_noiseless(df) + (1L-no_perturb) * rnorm(n, sd = 0.2)
  df
}

add_irrelevant_nas <- function(data) {
  inactive_1 <- setdiff(x_names, vars_1)
  inactive_2 <- setdiff(x_names, vars_2)
  if (length(inactive_1) > 0) {
    data[data$Z == "1", inactive_1] <- NA
  }
  if (length(inactive_2) > 0) {
    data[data$Z == "2", inactive_2] <- NA
  }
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
      "1" = vars_1,
      "2" = vars_2
    ),
    # hierarchical.split.lookahead = split_lookahead,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

compute_hierarchical_z_per_tree_permutation_mda <- function(data, seed, M = num_trees) {
  z_importance <- numeric(M)
  
  for (tree in seq_len(M)) {
    tree_data <- fill_na_with_bootstrap(
      data, ref = data, seed = seed + 100000L + tree
    )
    tree_fit <- fit_hierarchical_model(
      tree_data, seed = seed + tree, M = 1, importance = "permutation"
    )
    z_importance[tree] <- tree_fit$variable.importance[["Z"]]
  }
  
  mean(z_importance)
}

fit_separate_classical_models <- function(data, seed, M = num_trees,
                                          importance = "sobolMDA",
                                          shared_predictors = shared_preds,
                                          specific_predictors = specific_preds) {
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
# Total Sobol indices via sensitivity::soboljansen
# ==============================================================================

sample_X_matrix <- function(n) {
  m <- cbind(
    Z = sample(c(1, 2), n, replace = TRUE)
  )
  x_cols <- matrix(runif(n * length(x_names)), nrow = n, ncol = length(x_names))
  colnames(x_cols) <- x_names
  cbind(m, x_cols)
}

set.seed(2026)
N_mc <- as.numeric(Sys.getenv("HRF_MC_SIZE", "1e6"))
X1_mat <- sample_X_matrix(N_mc)
X2_mat <- sample_X_matrix(N_mc)

sj <- soboljansen(model = eval_g_noiseless, X1 = X1_mat, X2 = X2_mat, nboot = 0)

var_Y <- sj$V[1, 1]
indiv_Stot <- setNames(sj$T$original, colnames(X1_mat))

# ==============================================================================
# CONVERGENCE (NMSE + MDA)
# ==============================================================================

n_repeats <- as.integer(Sys.getenv("HRF_REPEATS", "30"))
EDsizes <- as.integer(strsplit(
  Sys.getenv("HRF_EDSIZES", "20,40,80,120,320,640,1280,2560"),
  ",", fixed = TRUE
)[[1]])
n_test <- as.integer(Sys.getenv("HRF_N_TEST", "400"))
# M_lookahead <- 100L # Lower for faster exploratory runs; default matches the other forests.
vars      <- c("Z", x_names)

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
    
    # train_mean_imp <- fill_na_with_mean(train_with_nas, ref = train_with_nas)
    # test_mean_imp  <- fill_na_with_mean(test_with_nas, ref = train_with_nas)
    
    train_boot_imp <- fill_na_with_bootstrap(train_with_nas, ref = train_with_nas, seed = 4000 + i)
    test_boot_imp  <- fill_na_with_bootstrap(test_with_nas, ref = train_with_nas, seed = 5000 + i)
    
    model_seed <- 3000 + i
    
    # Classical baseline on complete data (before removing NAs)
    classical_complete_sobol_fit <- fit_classical_model(
      train_complete, seed = model_seed, importance = "sobolMDA"
    )
    classical_complete_perm_fit <- fit_classical_model(
      train_complete, seed = model_seed, importance = "permutation"
    )
    
    # Classical baseline with bootstrap imputation before MDA
    classical_boot_fit <- fit_classical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    classical_perm_fit <- fit_classical_model(
      train_boot_imp, seed = model_seed, importance = "permutation"
    )
    
    # Hierarchical Sobol-MDA with per-tree OOB imputation
    hier_oob_imputed_fit <- fit_hierarchical_model(
      train_with_nas, seed = model_seed, importance = "sobolMDA_oob_imputed"
    )
    # hier_lookahead_fit <- fit_hierarchical_model(
    #   train_with_nas, seed = model_seed, M = M_lookahead,
    #   importance = "sobolMDA_oob_imputed",
    #   split_lookahead = TRUE
    # )
    z_per_tree_perm_mda <- compute_hierarchical_z_per_tree_permutation_mda(
      train_with_nas, seed = model_seed
    )
    
    # Separate classical forests with Sobol-MDA
    separate_proj_fit <- fit_separate_classical_models(
      train_with_nas, seed = model_seed, importance = "sobolMDA"
    )
    
    predictions <- list(
      "Classical (complete)" =
        predict(classical_complete_sobol_fit, data = test_complete)$predictions,
      "Classical (boot imp.)" =
        predict(classical_boot_fit, data = test_boot_imp)$predictions,
      "Hierarchical (sobolMDA_oob_imputed)" =
        predict(hier_oob_imputed_fit, data = test_with_nas)$predictions,
      # "Hierarchical (lookahead)" =
      #   predict(hier_lookahead_fit, data = test_with_nas)$predictions,
      "Separate forests (Sobol-MDA)" =
        predict_separate_classical_models(separate_proj_fit, test_with_nas)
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
      "Classical (complete, Sobol-MDA)" =
        classical_complete_sobol_fit$variable.importance[vars],
      "Classical (complete, perm. MDA)" =
        classical_complete_perm_fit$variable.importance[vars] / (2 * var_y_train),
      "Classical (boot imp., Sobol-MDA)" =
        classical_boot_fit$variable.importance[vars],
      "Classical (boot imp., perm. MDA)" =
        classical_perm_fit$variable.importance[vars] / (2 * var_y_train),
      "Hierarchical (sobolMDA_oob_imputed)" =
        hier_oob_imputed_fit$variable.importance[vars],
      # "Hierarchical (lookahead, sobolMDA_oob_imputed)" =
      #   hier_lookahead_fit$variable.importance[vars],
      "Separate forests (Sobol-MDA)" =
        extract_separate_oob_mda(separate_proj_fit, train_with_nas, vars)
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
    
    mda_results <- rbind(mda_results, data.frame(
      EDsize    = n_train,
      Repeat    = i,
      Model     = "Hierarchical (per-tree impute, Z permutation MDA)",
      Variable  = "Z",
      S_hat_OOB = z_per_tree_perm_mda / (2 * var_y_train),
      stringsAsFactors = FALSE
    ))
  }
}

out_dir <- file.path(results_root, "g_sobol_model")
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# ==============================================================================
# Plot 1: NMSE convergence
# ==============================================================================

graphics.off()
plot_nmse_convergence(results, n_repeats, plot_title_nmse)

pdf_nmse_file <- file.path(out_dir, paste0("nmse_convergence_g_sobol_model_NAimp", tag_suffix, tag_suffix2, ".pdf"))
pdf(file = pdf_nmse_file, width = 9, height = 6)
tryCatch(
  plot_nmse_convergence(results, n_repeats, plot_title_nmse),
  finally = dev.off()
)

# ==============================================================================
# Plot 2: Total Sobol index convergence
# ==============================================================================

graphics.off()

plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence",
  include_models = c("Classical (complete, Sobol-MDA)","Classical (complete, perm. MDA)","Hierarchical (sobolMDA_oob_imputed)",
                     "Hierarchical (per-tree impute, Z permutation MDA)")
)

plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence"
)

pdf_sobol_file <- file.path(out_dir, paste0("sobol_convergence_g_sobol_model_NAimp", tag_suffix, tag_suffix2, ".pdf"))
pdf(file = pdf_sobol_file, width = 12, height = 6.5)
plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence"
)
dev.off()

# ==============================================================================
# First split proportions
# ==============================================================================

split_proportions(hier_oob_imputed_fit, splits = 1:5)
split_proportions(classical_boot_fit, splits = 1:5)
split_proportions(classical_complete_sobol_fit, splits = 1:5)

# ==============================================================================
# Save and load
# ==============================================================================

save.image(file = file.path(out_dir, paste0("g_sobol_model_NAimp", tag_suffix , tag_suffix2, ".RData")))
