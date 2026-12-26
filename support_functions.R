# ============================================================
# For testing random forests
# ============================================================


# Normalized Mean Squared Error: MSE / Var(y_true)
compute_nmse <- function(predictions, y_true) {
  y_var <- var(y_true)
  vapply(predictions, function(prediction) {
    mean((prediction - y_true)^2) / y_var
  }, numeric(1))
}

# Boxplot helper for single-EDsize comparisons (Tests 2 & 3)
plot_nmse_single <- function(df, main_title) {
  par(mar = c(8, 4, 4, 2) + 0.1)
  df$Model <- factor(df$Model)
  colors <- hcl.colors(nlevels(df$Model), palette = "Pastel 1")
  
  boxplot(
    NMSE ~ Model, data = df,
    main = main_title,
    xlab = "", ylab = "NMSE (MSE / Var(Y))",
    xaxt = "n",
    col = colors
  )
  
  labels <- levels(df$Model)
  text(
    x = seq_along(labels),
    y = par("usr")[3] - 0.05 * diff(par("usr")[3:4]),
    labels = labels,
    srt = 45,
    adj = 1,
    cex = 0.8,
    xpd = TRUE
  )
}

# Boxplot helper across EDsize values (Test 4)
plot_nmse_convergence <- function(df, n_repeats, message = "nothing") {
  par(mar = c(8, 4, 4, 2) + 0.1)
  
  df$Model  <- factor(df$Model)
  df$EDsize <- factor(df$EDsize)
  
  n_models <- nlevels(df$Model)
  n_sizes  <- nlevels(df$EDsize)
  colors   <- hcl.colors(n_models, palette = "Pastel 1")
  grp      <- interaction(df$Model, df$EDsize, sep = " - ")
  
  if(message == "nothing"){
  main_title = paste("Held-out NMSE across", n_repeats, "repeated datasets")
  }
  else{
    main_title = message
  }
  
  boxplot(
    NMSE ~ Model + EDsize, data = df,
    main = main_title,
    xlab = "", ylab = "NMSE (MSE / Var(Y))",
    xaxt = "n",
    col = rep(colors, times = n_sizes)
  )
  
  if (n_sizes > 1) {
    abline(
      v = seq(n_models + 0.5, by = n_models, length.out = n_sizes - 1),
      lty = 2, col = "gray70"
    )
  }
  
  labels <- levels(grp)
  text(
    x = seq_along(labels),
    y = par("usr")[3] - 0.05 * diff(par("usr")[3:4]),
    labels = labels,
    srt = 45,
    adj = 1,
    cex = 0.8,
    xpd = TRUE
  )
  
  legend("topright", legend = levels(df$Model), fill = colors, bty = "n")
}

# To see the tree
plot_tree_txt <- function(fit, data = NULL, tree = 1, max_depth = 3) {
  forest <- fit$forest
  
  if (is.null(forest)) stop("The fit has no saved forest.")
  if (tree < 1 || tree > forest$num.trees) stop("Invalid tree number.")
  if (!is.null(data) &&
      !all(forest$independent.variable.names %in% names(data))) {
    stop("data must contain all predictors used to fit the forest.")
  }
  
  children <- forest$child.nodeIDs[[tree]]
  split_ids <- forest$split.varIDs[[tree]]
  split_values <- forest$split.values[[tree]]
  
  split_membership <- function(node, var_id, raw_value, values) {
    is_ordered <- forest$is.ordered[var_id]
    missing <- is.na(values)
    
    if (is_ordered) {
      split_values_for_rows <- if (is.factor(values)) as.numeric(values) else values
      left <- !missing & split_values_for_rows <= raw_value
      if (any(missing)) {
        default_child <- if (length(children) >= 3) children[[3]][node + 1] else 0
        left[missing] <- default_child == 0 || default_child == children[[1]][node + 1]
      }
      return(left)
    }
    
    levels <- NULL
    if (!is.null(forest$covariate.levels)) {
      levels <- forest$covariate.levels[[var_id]]
    }
    if (is.null(levels) && is.factor(values)) levels <- base::levels(values)
    if (is.null(levels)) {
      stop("Cannot decode an unordered split without its factor levels.")
    }
    if (any(missing)) {
      stop("Missing values at unordered-factor splits cannot be traced reliably.")
    }
    
    level_id <- match(as.character(values), levels)
    if (anyNA(level_id)) {
      stop("data contains factor levels not used when fitting the forest.")
    }
    mask <- floor(raw_value)
    goes_right <- floor(mask / (2 ^ (level_id - 1))) %% 2 == 1
    !goes_right
  }
  
  walk <- function(node, idx, prefix = "", is_left = TRUE, depth = 0) {
    left <- children[[1]][node + 1]
    right <- children[[2]][node + 1]
    n_str  <- if (!is.null(data)) sprintf(" (n=%d)", length(idx)) else ""
    branch <- if (depth == 0) "" else if (is_left) "├── " else "└── "
    
    if (left == 0) {
      cat(sprintf("%s%s[N%d] Leaf%s\n", prefix, branch, node, n_str))
    } else {
      var_id <- split_ids[node + 1] + 1
      var <- forest$independent.variable.names[var_id]
      raw_value <- split_values[node + 1]
      is_ordered <- forest$is.ordered[var_id]
      
      if (is_ordered) {
        split_label <- sprintf("%s <= %s", var, round(raw_value, 3))
      } else {
        levels <- forest$covariate.levels[[var_id]]
        right_levels <- levels[
          floor(raw_value / (2 ^ (seq_along(levels) - 1))) %% 2 == 1
        ]
        split_label <- sprintf("%s in {%s} goes right", var,
                               paste(right_levels, collapse = ", "))
      }
      cat(sprintf("%s%s[N%d] %s%s\n", prefix, branch, node, split_label, n_str))
      
      if (depth < max_depth) {
        if (!is.null(data)) {
          values <- data[[var]][idx]
          goes_left <- split_membership(node, var_id, raw_value, values)
          idx_l <- idx[goes_left]
          idx_r <- idx[!goes_left]
        } else {
          idx_l <- idx_r <- NULL
        }
        next_prefix <- if (depth == 0) "" else paste0(prefix, if (is_left) "│   " else "    ")
        walk(left,  idx_l, next_prefix, TRUE,  depth + 1)
        walk(right, idx_r, next_prefix, FALSE, depth + 1)
      }
    }
  }
  
  init_idx <- if (!is.null(data)) seq_len(nrow(data)) else NULL
  walk(0, init_idx)
}





# Proportion of times that the trees have chosen each variable at selected splits

split_proportions <- function(fit,
                              splits = 1L:3L,
                              by = c("depth", "node"),
                              include_leaf = TRUE,
                              combine = FALSE) {
  by <- match.arg(by)
  forest <- fit$forest
  if (is.null(forest)) stop("The fit has no saved forest.")
  
  splits <- sort(unique(as.integer(splits)))
  if (length(splits) == 0L || any(is.na(splits)) || any(splits < 1L)) {
    stop("splits must contain positive integers.")
  }
  max_s <- max(splits)
  
  var_names <- forest$independent.variable.names
  n_trees <- forest$num.trees
  
  # Matrix: rows = variables (+ <leaf>), cols = requested splits
  row_labels <- if (include_leaf) c(var_names, "<leaf>") else var_names
  counts <- matrix(0L, nrow = length(row_labels), ncol = length(splits),
                   dimnames = list(row_labels, paste0("split_", splits)))
  denom <- integer(length(splits))
  
  for (tree in seq_len(n_trees)) {
    left_children  <- forest$child.nodeIDs[[tree]][[1]]
    right_children <- forest$child.nodeIDs[[tree]][[2]]
    split_vars     <- forest$split.varIDs[[tree]]
    n_nodes        <- length(left_children)
    
    if (by == "node") {
      for (idx in seq_along(splits)) {
        k <- splits[idx]
        if (k > n_nodes) break
        denom[idx] <- denom[idx] + 1L
        if (left_children[k] != 0L) {
          var_id <- split_vars[k] + 1L
          counts[var_id, idx] <- counts[var_id, idx] + 1L
        } else if (include_leaf) {
          counts["<leaf>", idx] <- counts["<leaf>", idx] + 1L
        }
      }
    } else {
      # Traverse level by level up to max_s (depth 1 = root)
      current_nodes <- 1L
      for (d in seq_len(max_s)) {
        if (length(current_nodes) == 0L) break
        idx <- match(d, splits)
        record <- !is.na(idx)
        next_nodes <- integer(0)
        
        for (node in current_nodes) {
          if (record) denom[idx] <- denom[idx] + 1L
          if (left_children[node] != 0L) {
            if (record) {
              var_id <- split_vars[node] + 1L
              counts[var_id, idx] <- counts[var_id, idx] + 1L
            }
            next_nodes <- c(next_nodes, left_children[node] + 1L, right_children[node] + 1L)
          } else if (record && include_leaf) {
            counts["<leaf>", idx] <- counts["<leaf>", idx] + 1L
          }
        }
        current_nodes <- next_nodes
      }
    }
  }
  
  if (include_leaf && all(counts["<leaf>", ] == 0L)) {
    counts <- counts[var_names, , drop = FALSE]
  }
  
  if (combine) {
    total_denom <- sum(denom)
    if (total_denom == 0L) return(setNames(rep(0, nrow(counts)), rownames(counts)))
    return(rowSums(counts) / total_denom)
  }
  
  props <- sweep(counts, 2L, pmax(denom, 1L), "/")
  props[, denom == 0L] <- NA_real_
  props
}

# ============================================================
# Sobol indices
# ============================================================

plot_sobol_convergence <- function(df,
                                   true_values = NULL,
                                   n_repeats = NULL,
                                   title = "Total Sobol index convergence",
                                   log_x = TRUE,
                                   include_models = NULL,
                                   exclude_models = NULL,
                                   show_labels = TRUE) {
  req_cols <- c("EDsize", "Model", "Variable", "S_hat_OOB")
  missing_cols <- setdiff(req_cols, names(df))
  if (length(missing_cols) > 0L) {
    stop("Missing columns in df: ", paste(missing_cols, collapse = ", "))
  }
  
  if (!is.null(include_models)) {
    df <- df[df$Model %in% include_models, , drop = FALSE]
  }
  if (!is.null(exclude_models)) {
    df <- df[!(df$Model %in% exclude_models), , drop = FALSE]
  }
  if (nrow(df) == 0L) {
    stop("No rows remaining after model filtering.")
  }
  
  if (is.null(n_repeats) && "Repeat" %in% names(df)) {
    n_repeats <- length(unique(df$Repeat))
  }
  
  keys <- unique(df[, c("EDsize", "Model", "Variable"), drop = FALSE])
  rownames(keys) <- NULL
  
  rows <- lapply(seq_len(nrow(keys)), function(idx) {
    k_ed  <- keys$EDsize[idx]
    k_mod <- keys$Model[idx]
    k_var <- keys$Variable[idx]
    sel <- df$EDsize == k_ed & df$Model == k_mod & df$Variable == k_var
    v <- df$S_hat_OOB[sel]
    v_ok <- v[!is.na(v)]
    data.frame(
      EDsize   = k_ed,
      Model    = k_mod,
      Variable = k_var,
      mean     = if (length(v_ok) > 0L) mean(v_ok) else NA_real_,
      q25      = if (length(v_ok) > 0L) unname(quantile(v_ok, 0.25)) else NA_real_,
      q75      = if (length(v_ok) > 0L) unname(quantile(v_ok, 0.75)) else NA_real_,
      n_obs    = length(v_ok),
      stringsAsFactors = FALSE
    )
  })
  plot_df <- do.call(rbind, rows)
  
  x_breaks <- sort(unique(plot_df$EDsize))
  max_x <- max(x_breaks)
  last_pts <- plot_df[plot_df$EDsize == max_x, , drop = FALSE]
  has_spread <- any(plot_df$n_obs > 1L, na.rm = TRUE)
  
  p <- ggplot(plot_df, aes(x = EDsize, y = mean, color = Model, group = Model))
  
  if (has_spread) {
    p <- p + geom_ribbon(
      aes(ymin = q25, ymax = q75, fill = Model),
      alpha = 0.18,
      color = NA
    )
  }
  
  p <- p +
    geom_line(linewidth = 0.9) +
    geom_point(size = 2) +
    facet_wrap(~ Variable, scales = "free_y") +
    scale_y_continuous(
      breaks = scales::breaks_pretty(n = 6),
      expand = expansion(mult = c(0.08, 0.14))
    ) +
    labs(
      title = title,
      subtitle = if (!is.null(n_repeats)) paste("Across", n_repeats, "repeats (mean and IQR)") else NULL,
      x = "Sample size (EDsize)",
      y = "Estimated Total Sobol Index",
      color = "Model",
      fill = "Model"
    ) +
    theme_minimal(base_size = 11) +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1),
      panel.grid.minor = element_blank()
    )
  
  if (isTRUE(show_labels) && nrow(last_pts) > 0L) {
    p <- p + geom_text(
      data = last_pts,
      aes(label = sprintf("%.3f", mean)),
      hjust = -0.15,
      size = 3,
      show.legend = FALSE
    )
  }
  
  if (log_x) {
    p <- p + scale_x_log10(
      breaks = x_breaks,
      labels = x_breaks,
      expand = expansion(mult = c(0.05, 0.22))
    )
  } else {
    p <- p + scale_x_continuous(
      breaks = x_breaks,
      expand = expansion(mult = c(0.05, 0.22))
    )
  }
  
  if (!is.null(true_values)) {
    ref_df <- data.frame(
      Variable = names(true_values),
      y_ref    = unname(true_values),
      x_pos    = min(x_breaks),
      stringsAsFactors = FALSE
    )
    ref_df <- ref_df[ref_df$Variable %in% unique(plot_df$Variable), , drop = FALSE]
    if (nrow(ref_df) > 0L) {
      p <- p + geom_hline(
        data = ref_df,
        aes(yintercept = y_ref),
        linetype = "dashed",
        color = "black",
        linewidth = 0.75
      )
      if (isTRUE(show_labels)) {
        p <- p + geom_text(
          data = ref_df,
          aes(x = x_pos, y = y_ref, label = sprintf("Ref: %.3f", y_ref)),
          inherit.aes = FALSE,
          hjust = 0,
          vjust = -0.4,
          size = 3,
          color = "black"
        )
      }
    }
  }
  
  p
}


# ======================================================================
# Fit classical forest
# ======================================================================

fit_classical_forest <- function(data, seed, M = 100, importance = "sobolMDA") {
  ranger(
    y ~ ., data = data, num.trees = M,
    importance = importance,
    seed = seed, num.threads = 1, verbose = FALSE
  )
}


# ======================================================================
# Separated models (predict, extract averaged MDA)
# ======================================================================

predict_separate_classical_models <- function(fit, data) {
  predictions <- rep(NA_real_, nrow(data))
  for (level in names(fit$models)) {
    rows <- which(data$Z == level)
    predictors <- c(fit$shared_predictors, fit$specific_predictors[[level]])
    predictions[rows] <- predict(
      fit$models[[level]], data = data[rows, predictors, drop = FALSE]
    )$predictions
  }
  predictions
}

extract_separate_oob_mda <- function(fit, data, vars) {
  mda <- setNames(rep(NA_real_, length(vars)), vars) # Vectors of NA with the names as the variables
  n_by_level <- sapply(fit$models, function(m) m$num.samples) # Each model is though to be a submodel g^{(i)}
  n_total <- sum(n_by_level)
  var_y_total <- var(data$y)
  
  for (v in setdiff(vars, "Z")) { # For each variable, taking out variable Z
    val <- 0
    for (level in names(fit$models)) {
      imp <- fit$models[[level]]$variable.importance # Take out the Sobol MDA of g^{(i)} (estimator of S_i^tot(g^{(i)}), conditional to Z=i)
      if (v %in% names(imp)) {
        w <- n_by_level[[level]] / n_total # Estimator of P(Z=i)
        var_y_level <- var(data$y[data$Z == level]) # Estimator of Var(Y|Z=i)
        val <- val + w * imp[[v]] * (var_y_level / var_y_total)
      }
    }
    mda[[v]] <- val
  }
  mda
}


# ======================================================================
# Data preparation
# ======================================================================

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
