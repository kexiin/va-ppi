# MICE with predictive mean matching for Simulation I (wide format).
# Usage: Rscript mice_sim1.R MAXIT INPUT_CSV OUTPUT_CSV M SEED
# Each visit outcome is imputed from the other visit outcomes, the full X1/X2
# trajectories and the response pattern. Output: imputation, row_index, Y_imp.
args <- commandArgs(trailingOnly = TRUE)
maxit <- as.integer(args[[1]]); input_csv <- args[[2]]; output_csv <- args[[3]]
m <- as.integer(args[[4]]); seed <- as.integer(args[[5]])

df <- read.csv(input_csv)
df <- df[order(df$id, df$time), ]
ids <- sort(unique(df$id))
times <- sort(unique(df$time))
mis_idx <- which(is.na(df$Y))

wide <- data.frame(id = ids)
for (t in times) wide[[paste0("Y_", t)]] <- df$Y[df$time == t][match(ids, df$id[df$time == t])]
for (var in c("x1", "x2")) for (t in times)
  wide[[paste0(var, "_", t)]] <- df[[var]][df$time == t][match(ids, df$id[df$time == t])]
wide$pattern <- factor(df$pattern[!duplicated(df$id)][match(ids, df$id[!duplicated(df$id)])])

y_cols <- paste0("Y_", times)
x_cols <- c(paste0("x1_", times), paste0("x2_", times))
ini <- mice::mice(wide, m = 1, maxit = 0, printFlag = FALSE)
method <- ini$method; method[] <- ""
predictors <- ini$predictorMatrix; predictors[,] <- 0
for (col in y_cols) if (anyNA(wide[[col]])) {
  method[col] <- "pmm"
  predictors[col, c(setdiff(y_cols, col), x_cols, "pattern")] <- 1
}
imp <- mice::mice(wide, m = m, maxit = maxit, method = method,
                  predictorMatrix = predictors, seed = seed, printFlag = FALSE)

out <- do.call(rbind, lapply(seq_len(m), function(k) {
  completed <- mice::complete(imp, action = k)
  y_imp <- vapply(mis_idx, function(j)
    completed[match(df$id[j], ids), paste0("Y_", df$time[j])], numeric(1))
  data.frame(imputation = k, row_index = mis_idx, Y_imp = y_imp)
}))
write.csv(out, output_csv, row.names = FALSE)
