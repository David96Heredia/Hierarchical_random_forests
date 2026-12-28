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

eval_g <- function(X) {
  g1 <- X[, "X1"] + X[, "X2"] + X[, "X5"] + X[, "X6"] - 1
  g2 <- X[, "X3"] * X[, "X4"] + X[, "X5"] * X[, "X6"]
  ifelse(as.character(X[, "Z"]) == "1", g1, g2)
}

make_hierarchical_data <- function(n, seed) {
  set.seed(seed)
  df <- data.frame(
    Z  = factor(sample(c("1", "2"), n, replace = TRUE), levels = c("1", "2")),
    X1 = runif(n),
    X2 = runif(n),
    X3 = runif(n),
    X4 = runif(n),
    X5 = runif(n),
    X6 = runif(n)
  )
  df$y <- eval_g(df) # + rnorm(n, sd = 0.2)
  df
}

add_irrelevant_nas <- function(data) {
  data$X3[data$Z == "1"] <- NA
  data$X4[data$Z == "1"] <- NA
  data$X1[data$Z == "2"] <- NA
  data$X2[data$Z == "2"] <- NA
  data
}

fill_na_with_mean <- function(data, ref = data) {
  out <- data
  num_cols <- setdiff(names(out)[sapply(out, is.numeric)], "y")
  for (col in num_cols) {
    obs <- ref[[col]][!is.na(ref[[col]])]
    if (length(obs) > 0) {
      out[[col]][is.na(out[[col]])] <- mean(obs)
    }
  }
  out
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
                                   importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    activation.var = "Z",
    always.split.variables = "Z",
    hierarchical.variable.groups = list(
      "1" = c("X1", "X2", "X5", "X6"),
      "2" = c("X3", "X4", "X5", "X6")
    ),
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

# Previous approach: estimate Z permutation importance by imputing the
# hierarchical predictors separately before fitting one tree at a time.
# compute_hierarchical_z_per_tree_permutation_mda <- function(data, seed, M = num_trees) {
#   z_importance <- numeric(M)
#   for (tree in seq_len(M)) {
#     tree_data <- fill_na_with_bootstrap(
#       data, ref = data, seed = seed + 100000L + tree
#     )
#     tree_fit <- fit_hierarchical_model(
#       tree_data, seed = seed + tree, M = 1, importance = "permutation"
#     )
#     z_importance[tree] <- tree_fit$variable.importance[["Z"]]
#   }
#   mean(z_importance)
# }

fit_projected_hierarchical_model <- function(data, seed, M = num_trees,
                                             importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    activation.var = "Z",
    always.split.variables = "Z",
    hierarchical.variable.groups = list(
      "1" = c("X1", "X2", "X5", "X6"),
      "2" = c("X3", "X4", "X5", "X6")
    ),
    hierarchical.projected.splitting = TRUE,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

fit_separate_classical_models <- function(data, seed, M = num_trees,
                                          importance = "sobolMDA",
                                          shared_predictors = c("X5", "X6"),
                                          specific_predictors = list(
                                            "1" = c("X1", "X2"),
                                            "2" = c("X3", "X4")
                                          )) {
  models <- lapply(seq_along(specific_predictors), function(i) {
    level <- names(specific_predictors)[i]
    predictors <- c(shared_predictors, specific_predictors[[i]])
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
  cbind(
    Z  = sample(c(1, 2), n, replace = TRUE),
    X1 = runif(n),
    X2 = runif(n),
    X3 = runif(n),
    X4 = runif(n),
    X5 = runif(n),
    X6 = runif(n)
  )
}

set.seed(2026)
N_mc <- as.numeric(Sys.getenv("HRF_MC_SIZE", "1e6"))
X1_mat <- sample_X_matrix(N_mc)
X2_mat <- sample_X_matrix(N_mc)

sj <- soboljansen(model = eval_g, X1 = X1_mat, X2 = X2_mat, nboot = 0)

var_Y <- sj$V[1, 1]
indiv_Stot <- setNames(sj$T$original, colnames(X1_mat))

# ==============================================================================
# CONVERGENCE (NMSE + MDA)
# ==============================================================================

n_repeats <- as.integer(Sys.getenv("HRF_REPEATS", "10"))
repeat_ids <- seq_len(n_repeats)
EDsizes <- as.integer(strsplit(
  Sys.getenv("HRF_EDSIZES", "20,40,80,120,320,640,1280"),
  ",", fixed = TRUE
)[[1]])
n_test <- as.integer(Sys.getenv("HRF_N_TEST", "400"))
vars      <- c("Z", paste0("X", 1:6))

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
  for (i in repeat_ids) {
    train_complete <- make_hierarchical_data(n_train, seed = 1000 + i)
    test_complete  <- make_hierarchical_data(n_test, seed = 2000 + i)
    
    train_with_nas <- add_irrelevant_nas(train_complete)
    test_with_nas  <- add_irrelevant_nas(test_complete)
    
    train_boot_imp <- fill_na_with_bootstrap(train_with_nas, ref = train_with_nas, seed = 4000 + i)
    test_boot_imp  <- fill_na_with_bootstrap(test_with_nas, ref = train_with_nas, seed = 5000 + i)
    
    model_seed <- 3000 + i
    
    # Previous alternative: ordinary permutation MDA after bootstrap imputation.
    # classical_perm_fit <- fit_classical_model(
    #   train_boot_imp, seed = model_seed, importance = "permutation"
    # )
    classical_proj_boot_fit <- fit_classical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )

    # Previous alternatives using complete or mean-imputed data:
    # hier_gen_fit <- fit_hierarchical_model(train_complete, seed = model_seed)
    # hier_mean_fit <- fit_hierarchical_model(
    #   fill_na_with_mean(train_with_nas), seed = model_seed
    # )
    # hier_oob_imputed_fit <- fit_hierarchical_model(
    #   train_with_nas, seed = model_seed, importance = "sobolMDA_oob_imputed"
    # )
    hier_proj_boot_fit <- fit_hierarchical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )

    # Previous alternatives: projected splitting with complete or mean-imputed data.
    # hier_proj_gen_fit <- fit_projected_hierarchical_model(
    #   train_complete, seed = model_seed, importance = "sobolMDA"
    # )
    # hier_proj_mean_fit <- fit_projected_hierarchical_model(
    #   fill_na_with_mean(train_with_nas), seed = model_seed, importance = "sobolMDA"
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
      "Separate forests" =
        predict_separate_classical_models(separate_fit, test_with_nas)
      # Previous alternatives:
      # "Classical (bootstrap imputed, permutation MDA)" =
      #   predict(classical_perm_fit, data = test_boot_imp)$predictions,
      # "Hierarchical (OOB-imputed)" =
      #   predict(hier_oob_imputed_fit, data = test_with_nas)$predictions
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
      "Separate forests" =
        extract_separate_oob_mda(separate_fit, train_with_nas, vars)
      # Previous alternatives:
      # "Classical (bootstrap imputed, permutation MDA)" =
      #   classical_perm_fit$variable.importance[vars] / (2 * var(train_complete$y)),
      # "Hierarchical (OOB-imputed)" =
      #   hier_oob_imputed_fit$variable.importance[vars]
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

    # Previous standalone Z-permutation result:
    # z_per_tree_perm_mda <- compute_hierarchical_z_per_tree_permutation_mda(
    #   train_with_nas, seed = model_seed
    # )
    # mda_results <- rbind(mda_results, data.frame(
    #   EDsize = n_train, Repeat = i,
    #   Model = "Hierarchical (per-tree impute, Z permutation MDA)",
    #   Variable = "Z", S_hat_OOB = z_per_tree_perm_mda / (2 * var(train_complete$y)),
    #   stringsAsFactors = FALSE
    # ))
  }
  last_fits_by_edsize[[as.character(n_train)]] <- last_fits
  last_fit_repeats_by_edsize[as.character(n_train)] <- tail(repeat_ids, 1)
}

batch_name <- Sys.getenv("HRF_BATCH", "all")
result_tag <- paste0(batch_name, "_repeats_", min(repeat_ids), "_", max(repeat_ids))
out_dir <- file.path(results_root, "ad_hoc_model_1", batch_name)
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

# ==============================================================================
# Plot 1: NMSE convergence
# ==============================================================================

graphics.off()
plot_nmse_convergence(results, n_repeats, "Forest convergence")

pdf_nmse_file <- file.path(out_dir, paste0("nmse_convergence_", result_tag, ".pdf"))
pdf(file = pdf_nmse_file, width = 9, height = 6)
plot_nmse_convergence(results, n_repeats, "Forest convergence")
dev.off()

# ==============================================================================
# Plot 2: Total Sobol index convergence
# ==============================================================================

graphics.off()
plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence"
)

pdf_sobol_file <- file.path(out_dir, paste0("sobol_convergence_", result_tag, ".pdf"))
pdf(file = pdf_sobol_file, width = 12, height = 6.5)
plot_sobol_convergence(
  mda_results, indiv_Stot, n_repeats,
  "Total Sobol index convergence"
)
dev.off()

# ==============================================================================
# Save and load
# ==============================================================================

write.csv(results, file.path(out_dir, paste0("nmse_results_", result_tag, ".csv")),
          row.names = FALSE)
write.csv(mda_results, file.path(out_dir, paste0("sobol_mda_results_", result_tag, ".csv")),
          row.names = FALSE)
save(results, mda_results, indiv_Stot, EDsizes, n_repeats, repeat_ids,
     n_test, num_trees, N_mc, last_fits_by_edsize, last_fit_repeats_by_edsize,
     file = file.path(out_dir, paste0("ad_hoc_model_1_", result_tag, ".RData")))