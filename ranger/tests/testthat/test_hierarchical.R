library(ranger)
context("ranger_hierarchical")

test_that("mixed activation nodes can split on shared predictors", {
  set.seed(10)
  n <- 60
  dat <- data.frame(
    Z = factor(rep(c("A", "B"), each = n / 2)),
    x = rnorm(n),
    xA = rnorm(n),
    xB = rnorm(n)
  )
  dat$y <- dat$x

  rf <- ranger(
    y ~ ., data = dat, num.trees = 5, replace = FALSE, sample.fraction = 1,
    mtry = 2,
    activation.var = "Z",
    hierarchical.variable.groups = list(A = c("x", "xA"), B = c("x", "xB")),
    respect.unordered.factors = "partition",
    verbose = FALSE
  )

  activation.id <- match("Z", rf$forest$independent.variable.names) - 1L
  shared.id <- match("x", rf$forest$independent.variable.names) - 1L
  root.ids <- vapply(rf$forest$split.varIDs, `[`, numeric(1), 1)
  expect_true(all(root.ids %in% c(activation.id, shared.id)))
  expect_true(any(root.ids == shared.id))
})

test_that("default mtry is recalculated from eligible variables at each node", {
  set.seed(12)
  n <- 300
  dat <- data.frame(
    Z = factor(rep(c("A", "B"), length.out = n)),
    signal = rnorm(n),
    noise1 = rnorm(n),
    noise2 = rnorm(n),
    noise3 = rnorm(n)
  )
  dat$y <- dat$signal
  for (i in seq_len(40)) {
    dat[[paste0("irrelevant", i)]] <- rnorm(n)
  }

  rf <- ranger(
    y ~ ., data = dat, num.trees = 250, replace = FALSE,
    sample.fraction = 1,
    activation.var = "Z",
    hierarchical.variable.groups = list(
      A = c("signal", "noise1", "noise2", "noise3"),
      B = c("signal", "noise1", "noise2", "noise3")
    ),
    verbose = FALSE
  )

  root.ids <- vapply(rf$forest$split.varIDs, `[`, numeric(1), 1)
  root.names <- rf$forest$independent.variable.names[root.ids + 1L]
  signal.root.proportion <- mean(root.names == "signal")
  expect_gt(signal.root.proportion, 0.25)
  expect_lt(signal.root.proportion, 0.55)
})

test_that("only branch-assigned variables are eligible after activation", {
  set.seed(11)
  n <- 200
  dat <- data.frame(
    Z = factor(rep(c("A", "B"), each = n / 2)),
    xA = rnorm(n),
    xB = rnorm(n)
  )
  dat$y <- ifelse(dat$Z == "A", dat$xA, dat$xB) + rnorm(n, sd = 0.1)

  rf <- ranger(
    y ~ ., data = dat, num.trees = 10, mtry = 1,
    activation.var = "Z",
    hierarchical.variable.groups = list(A = character(0), B = "xB"),
    verbose = FALSE
  )

  split.ids <- unlist(rf$forest$split.varIDs)
  split.names <- rf$forest$independent.variable.names[split.ids + 1L]
  expect_true(all(split.names %in% c("Z", "xB")))
  expect_true(any(split.names == "xB"))
})

test_that("activation partitions are selected by response rather than factor order", {
  make_data <- function(levels) {
    activation <- factor(rep(c("A", "B", "C"), each = 20), levels = levels)
    data.frame(Z = activation, y = ifelse(activation == "B", 10, 0))
  }
  fit <- function(data) {
    ranger(
      y ~ Z, data = data, num.trees = 1, replace = FALSE, sample.fraction = 1,
      activation.var = "Z",
      hierarchical.variable.groups = list(A = character(0), B = character(0), C = character(0)),
      respect.unordered.factors = "ignore", verbose = FALSE
    )
  }

  for (levels in list(c("A", "B", "C"), c("C", "A", "B"))) {
    data <- make_data(levels)
    forest <- fit(data)$forest
    split <- as.integer(forest$split.values[[1]][1])
    in_right_child <- vapply(c("A", "B", "C"), function(level) {
      factor_id <- match(level, levels)
      bitwAnd(split, bitwShiftL(1L, factor_id - 1L)) != 0L
    }, logical(1))
    expect_identical(in_right_child[["A"]], in_right_child[["C"]])
    expect_false(in_right_child[["A"]] == in_right_child[["B"]])
  }
})

test_that("ordinary stopping rules apply at mixed activation nodes", {
  n <- 30
  dat <- data.frame(
    Z = factor(rep(c("A", "B"), each = n / 2)),
    x = rnorm(n),
    y = rnorm(n)
  )

  rf <- ranger(
    y ~ ., data = dat, num.trees = 1,
    min.node.size = n, min.bucket = n, max.depth = 1,
    activation.var = "Z",
    hierarchical.variable.groups = list(A = "x", B = "x"),
    verbose = FALSE
  )

  expect_length(rf$forest$split.varIDs[[1]], 1)
})

test_that("classical projected MDA works with hierarchical predictors", {
  set.seed(13)
  n <- 180
  Z <- factor(sample(c("A", "B"), n, replace = TRUE), levels = c("A", "B"))
  xA <- rnorm(n)
  xB <- rnorm(n)
  shared <- rnorm(n)
  y <- ifelse(Z == "A", xA, xB) + 0.5 * shared + rnorm(n, sd = 0.2)
  dat <- data.frame(Z, xA, xB, shared, y)
  dat$xA[dat$Z == "B"] <- NA
  dat$xB[dat$Z == "A"] <- NA

  rf <- ranger(
    y ~ ., data = dat, num.trees = 20,
    activation.var = "Z",
    hierarchical.variable.groups = list(
      A = c("xA", "shared"),
      B = c("xB", "shared")
    ),
    always.split.variables = "Z",
    importance = "sobolMDA",
    seed = 14, num.threads = 1, verbose = FALSE
  )
  rf_alias <- ranger(
    y ~ ., data = dat, num.trees = 20,
    activation.var = "Z",
    hierarchical.variable.groups = list(
      A = c("xA", "shared"),
      B = c("xB", "shared")
    ),
    always.split.variables = "Z",
    importance = "hierarchical_sobolMDA",
    seed = 14, num.threads = 1, verbose = FALSE
  )

  expect_named(rf$variable.importance, c("Z", "xA", "xB", "shared"))
  expect_true(all(is.finite(rf$variable.importance)))
  expect_gt(rf$variable.importance[["xA"]], 0)
  expect_gt(rf$variable.importance[["xB"]], 0)
  expect_true(all(is.finite(rf_alias$variable.importance)))
  expect_false(isTRUE(all.equal(rf$variable.importance, rf_alias$variable.importance)))
})

test_that("classical projected MDA follows one projected variable at a time", {
  set.seed(91)
  n <- 120
  Z <- factor(sample(c("A", "B"), n, replace = TRUE), levels = c("A", "B"))
  xA <- runif(n)
  xB <- runif(n)
  y <- ifelse(Z == "A", 2 * (xA > 0.5), -3 * (xB > 0.5)) + rnorm(n, sd = 0.1)
  dat <- data.frame(Z, xA, xB, y)
  dat$xA[Z == "B"] <- NA
  dat$xB[Z == "A"] <- NA

  rf <- ranger(
    y ~ ., data = dat, num.trees = 10, mtry = 1, min.node.size = 1,
    activation.var = "Z", always.split.variables = "Z",
    hierarchical.variable.groups = list(A = "xA", B = "xB"),
    importance = "sobolMDA",
    seed = 92, num.threads = 1, verbose = FALSE
  )

  expect_named(rf$variable.importance, c("Z", "xA", "xB"))
  expect_true(all(is.finite(rf$variable.importance)))
})

test_that("OOB-imputed projected MDA only changes the activation score", {
  set.seed(93)
  n <- 120
  Z <- factor(sample(c("A", "B"), n, replace = TRUE), levels = c("A", "B"))
  xA <- rnorm(n)
  xB <- rnorm(n)
  y <- ifelse(Z == "A", 2 * xA, -3 * xB) + rnorm(n, sd = 0.1)
  dat <- data.frame(Z, xA, xB, y)
  dat$xA[Z == "B"] <- NA
  dat$xB[Z == "A"] <- NA

  common_args <- list(
    formula = y ~ ., data = dat, num.trees = 20, mtry = 1,
    activation.var = "Z", always.split.variables = "Z",
    hierarchical.variable.groups = list(A = "xA", B = "xB"),
    seed = 94, num.threads = 1, verbose = FALSE
  )
  standard_fit <- do.call(ranger, c(common_args, list(importance = "sobolMDA")))
  imputed_fit <- do.call(
    ranger, c(common_args, list(importance = "sobolMDA_oob_imputed"))
  )

  expect_true(all(is.finite(imputed_fit$variable.importance)))
  expect_equal(
    standard_fit$variable.importance,
    imputed_fit$variable.importance.baseline
  )
  expect_false(isTRUE(all.equal(
    standard_fit$variable.importance[["Z"]],
    imputed_fit$variable.importance[["Z"]]
  )))
  expect_equal(
    standard_fit$variable.importance[c("xA", "xB")],
    imputed_fit$variable.importance[c("xA", "xB")]
  )
})

test_that("projected MDA modes validate their model requirements", {
  dat <- data.frame(x = rnorm(40), y = rnorm(40))
  expect_error(ranger(y ~ ., dat, importance = "sobolMDA", oob.error = FALSE),
               "require oob.error")
  expect_error(ranger(y ~ ., dat, importance = "hierarchical_sobolMDA"),
               "requires activation.var")
  expect_error(ranger(y ~ ., dat, importance = "sobolMDA_oob_imputed"),
               "requires activation.var")
  expect_error(ranger(
    Species ~ ., iris, importance = "sobolMDA"
  ), "only available for regression")
})

test_that("hierarchical mode validates activation groups and prediction values", {
  dat <- data.frame(
    Z = factor(rep(c("A", "B"), each = 10)),
    x = rnorm(20),
    y = rnorm(20)
  )

  expect_error(ranger(y ~ ., dat, activation.var = "Z"))
  expect_error(ranger(y ~ ., dat, activation.var = "missing",
                      hierarchical.variable.groups = list(A = "x", B = "x")))
  expect_error(ranger(y ~ ., dat, activation.var = "Z",
                      hierarchical.variable.groups = list(A = "x")))

  rf <- ranger(
    y ~ ., data = dat, num.trees = 2,
    activation.var = "Z",
    hierarchical.variable.groups = list(A = "x", B = "x"),
    verbose = FALSE
  )
  expect_error(predict(rf, data.frame(Z = factor("C"), x = 0)))
  expect_error(predict(rf, data.frame(Z = NA, x = 0)))
  expect_error(predict(rf$forest, data.frame(Z = factor("C"), x = 0)))
})

test_that("logical activation predictors are rejected", {
  dat <- data.frame(
    Z = rep(c(FALSE, TRUE), each = 20),
    x = rnorm(40),
    y = rnorm(40)
  )
  groups <- setNames(list("x", "x"), c("FALSE", "TRUE"))
  expect_error(ranger(
    y ~ ., data = dat, num.trees = 3,
    activation.var = "Z", hierarchical.variable.groups = groups,
    verbose = FALSE
  ), "factor or character")
})
