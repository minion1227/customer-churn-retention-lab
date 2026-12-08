# Independent cross-check of the experiment analysis in R (base R only; no packages required).
#
#   Rscript R/experiment_crosscheck.R [reports/experiment/experiment_outcomes.csv]
#
# Reproduces, from the same outcome file the Python pipeline writes:
#   1. the pre-registered sample size (power.prop.test, 20% -> 17%, alpha 0.05, power 0.80)
#   2. the intent-to-treat difference in churn rates with a 95% CI (prop.test)
#   3. a covariate-adjusted estimate (linear probability model, HC2-style sandwich SE by hand)
#   4. cost per cancellation prevented and net value per contact
# Small differences from Python are expected: prop.test uses a continuity-corrected Wald
# interval, Python uses Newcombe's hybrid score interval.

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "reports/experiment/experiment_outcomes.csv"
cost_per_contact <- 15
value_per_save <- 600

cat("== 1. Sample size (planning) ==\n")
pw <- power.prop.test(p1 = 0.20, p2 = 0.17, sig.level = 0.05, power = 0.80)
cat(sprintf("n per arm: %d (Python, Cohen's h: 2626)\n", ceiling(pw$n)))

d <- read.csv(path)
d$treat <- as.integer(d$arm == "treatment")
cat("\n== 2. Intent-to-treat ==\n")
x <- c(sum(d$y[d$treat == 0]), sum(d$y[d$treat == 1]))
n <- c(sum(d$treat == 0), sum(d$treat == 1))
pt <- prop.test(x, n)                       # control first: difference = control - treatment
red <- unname(x[1] / n[1] - x[2] / n[2])
cat(sprintf("control %.2f%%  treatment %.2f%%  reduction %.2f pp  95%% CI [%.2f, %.2f]  p = %.4f\n",
            100 * x[1] / n[1], 100 * x[2] / n[2], 100 * red,
            100 * pt$conf.int[1], 100 * pt$conf.int[2], pt$p.value))

cat("\n== 3. Covariate-adjusted (Lin 2013 style, HC2 SE) ==\n")
ctr <- function(v) v - mean(v)
d$rs <- ctr(d$risk_score); d$ten <- ctr(d$tenure_days); d$log <- ctr(d$login_days_30)
fit <- lm(y ~ treat * (rs + ten + log), data = d)
X <- model.matrix(fit); e <- resid(fit)
h <- rowSums((X %*% solve(crossprod(X))) * X)
V <- solve(crossprod(X)) %*% crossprod(X * (e / sqrt(1 - h))) %*% solve(crossprod(X))
b <- coef(fit)["treat"]; se <- sqrt(V["treat", "treat"])
cat(sprintf("reduction %.2f pp  95%% CI [%.2f, %.2f]\n", -100 * b, 100 * (-b - 1.96 * se), 100 * (-b + 1.96 * se)))

cat("\n== 4. Economics ==\n")
cat(sprintf("saves per 100 contacts: %.2f\n", 100 * red))
cat(sprintf("cost per cancellation prevented: $%.0f\n", ifelse(red > 0, cost_per_contact / red, Inf)))
cat(sprintf("net value per contact: $%.2f  (95%% CI $%.2f to $%.2f)\n",
            red * value_per_save - cost_per_contact,
            pt$conf.int[1] * value_per_save - cost_per_contact,
            pt$conf.int[2] * value_per_save - cost_per_contact))
