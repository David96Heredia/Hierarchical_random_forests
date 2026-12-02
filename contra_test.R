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

library(sensitivity)
library(ggplot2)

# ==============================================================================
# Helper functions
# ==============================================================================
source(file.path(repo_root, "support_functions.R"))

eval_g_noiseless <- function(X) {
  z_chr <- as.character(X[, "Z"])
  xs1 <- as.numeric(X[, "XS1"])
  xs2 <- as.numeric(X[, "XS2"])
  xa1 <- as.numeric(X[, "XA1"])
  xa2 <- as.numeric(X[, "XA2"])
  xb1 <- as.numeric(X[, "XB1"])
  xb2 <- as.numeric(X[, "XB2"])
  
  shared_signal <- 10 * sin(2 * pi * xs1) + 10 * xs2^2
  gA <- shared_signal + 0.5 * xa1 + 0.5 * xa2
  gB <- shared_signal + 0.5 * xb1 * xb2
  ifelse(z_chr %in% c("1", "2", "3"), gA, gB)
}

make_hierarchical_data <- function(n, seed) {
  set.seed(seed)
  Z   <- factor(sample(c("1", "2", "3", "4"), n, replace = TRUE), levels = c("1", "2", "3", "4"))
  XS1 <- runif(n)
  XS2 <- runif(n)
  XA1 <- runif(n)
  XA2 <- runif(n)
  XB1 <- runif(n)
  XB2 <- runif(n)
  
  df <- data.frame(
    Z = Z,
    XS1 = XS1, XS2 = XS2,
    XA1 = XA1, XA2 = XA2,
    XB1 = XB1, XB2 = XB2
  )
  df$y <- eval_g_noiseless(df) + rnorm(n, sd = 0.2)
  df
}

add_irrelevant_nas <- function(data) {
  data$XB1[data$Z %in% c("1", "2", "3")] <- NA
  data$XB2[data$Z %in% c("1", "2", "3")] <- NA
  data$XA1[data$Z == "4"] <- NA
  data$XA2[data$Z == "4"] <- NA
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

fit_classical_model <- function(data, seed, M = 100) {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = "permutation",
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
      "1" = c("XA1", "XA2", "XS1", "XS2"),
      "2" = c("XA1", "XA2", "XS1", "XS2"),
      "3" = c("XA1", "XA2", "XS1", "XS2"),
      "4" = c("XB1", "XB2", "XS1", "XS2")
    ),
    seed = seed, num.threads = 1, verbose = FALSE
  )
}

# Fits one separate classical forest per level of Z (illustrating over-partitioning)
fit_separate_classical_models <- function(data, seed, M = 100,
                                          shared_predictors = c("XS1", "XS2"),
                                          specific_predictors = list(
                                            "1" = c("XA1", "XA2"),
                                            "2" = c("XA1", "XA2"),
                                            "3" = c("XA1", "XA2"),
                                            "4" = c("XB1", "XB2")
                                          )) {
  models <- lapply(seq_along(specific_predictors), function(i) {
    level <- names(specific_predictors)[i]
    predictors <- c(shared_predictors, specific_predictors[[i]])
    training_data <- data[data$Z == level, c("y", predictors), drop = FALSE]
    ranger(
      y ~ ., data = training_data, num.trees = M,
      importance = "permutation",
      seed = seed + i - 1L, num.threads = 1, verbose = FALSE
    )
  })
  names(models) <- names(specific_predictors)
  list(
    models = models,
    shared_predictors = shared_predictors,
    specific_predictors = specific_predictors
  )
}


# ==============================================================================
# Total Sobol indices via sensitivity::soboljansen
# ==============================================================================
sample_X_matrix <- function(n) {
  cbind(
    Z   = sample(1:4, n, replace = TRUE),
    XS1 = runif(n),
    XS2 = runif(n),
    XA1 = runif(n),
    XA2 = runif(n),
    XB1 = runif(n),
    XB2 = runif(n)
  )
}

set.seed(2026)
N_mc <- 1e6
X1_mat <- sample_X_matrix(N_mc)
X2_mat <- sample_X_matrix(N_mc)

sj <- soboljansen(model = eval_g_noiseless, X1 = X1_mat, X2 = X2_mat, nboot = 0)
var_Y <- sj$V[1, 1]
indiv_Stot <- setNames(sj$T$original, colnames(X1_mat))

# ==============================================================================
# CONVERGENCE (NMSE + MDA)
# ==============================================================================
n_repeats <- 30
EDsizes   <- c(40, 80, 120, 320, 640, 1280)
n_test    <- 400
vars      <- c("Z", "XS1", "XS2", "XA1", "XA2", "XB1", "XB2")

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
    
    classical_fit      <- fit_classical_model(train_with_nas, seed = model_seed)
    hierarchical_fit   <- fit_hierarchical_model(train_boot_imp, seed = model_seed)
    hier_proj_boot_fit <- fit_hierarchical_model(
      train_boot_imp, seed = model_seed, importance = "sobolMDA"
    )
    separate_fit       <- fit_separate_classical_models(train_with_nas, seed = model_seed)
    
    # Single Hierarchical prediction (predictions are identical across importance modes)
    predictions <- list(
      "Classical"                  = predict(classical_fit, data = test_with_nas)$predictions,
      "Hierarchical"               = predict(hierarchical_fit, data = test_boot_imp)$predictions,
      "Separate classical forests" = predict_separate_classical_models(separate_fit, test_with_nas)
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
      "Classical"                   = classical_fit$variable.importance[vars] /
        (2 * var_y_train),
      "Hierarchical (boot imp.)"    = hierarchical_fit$variable.importance[vars] /
        (2 * var_y_train),
      "Hier. projected (boot imp.)" = hier_proj_boot_fit$variable.importance[vars],
      "Separate classical forests"  = extract_separate_oob_mda(separate_fit, vars) /
        (2 * var_y_train)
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

out_dir <- file.path(repo_root, "results", "shared_nonlinear_4levels")
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

saveRDS(results, file = file.path(out_dir, "nmse_convergence_shared_nonlinear_4levels.rds"))
saveRDS(mda_results, file = file.path(out_dir, "sobol_convergence_shared_nonlinear_4levels.rds"))

# Plot 1: NMSE convergence
graphics.off()
plot_nmse_convergence(results, n_repeats, "Forest convergence (shared nonlinear, 4 levels)")

pdf_nmse_file <- file.path(out_dir, "nmse_convergence_shared_nonlinear_4levels.pdf")
pdf(file = pdf_nmse_file, width = 9, height = 6)
tryCatch(
  plot_nmse_convergence(results, n_repeats, "Forest convergence (shared nonlinear, 4 levels)"),
  finally = dev.off()
)

# Plot 2: Total Sobol index convergence

graphics.off()
plot_sobol_convergence(mda_results, indiv_Stot, n_repeats, "Total Sobol index convergence", exclude_models = c("Classical"))

pdf_sobol_file <- file.path(out_dir, "sobol_convergence_shared_nonlinear_4levels.pdf")
pdf(file = pdf_sobol_file, width = 12, height = 6.5)
plot_sobol_convergence(mda_results, indiv_Stot, n_repeats, "Total Sobol index convergence", exclude_models = c("Classical"))
dev.off()


# ==============================================================================
# Save and load
# ==============================================================================

out_dir <- file.path(repo_root, "results", "shared_nonlinear_4levels")

#save.image(file = file.path(out_dir, "shared_nonlinear_4levels.RData"))

load(file = file.path(out_dir, "shared_nonlinear_4levels.RData"))

