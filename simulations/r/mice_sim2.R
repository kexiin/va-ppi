# MICE with predictive mean matching for Simulation II (wide format).
# Usage: Rscript mice_sim2.R MAXIT INPUT_CSV OUTPUT_CSV M SEED
# Each visit outcome is imputed from the other visit outcomes, treatment,
# baseline risk and the response pattern. Output: imputation, row_index, Y_imp.
args <- commandArgs(trailingOnly = TRUE)
maxit <- as.integer(args[[1]]); input_csv <- args[[2]]; output_csv <- args[[3]]
m <- as.integer(args[[4]]); seed <- as.integer(args[[5]])

df <- read.csv(input_csv)
df <- df[order(df$id, df$time), ]
ids <- sort(unique(df$id))
times <- sort(unique(df$time))

wide <- data.frame(id = ids)
first <- df[!duplicated(df$id), ]
first <- first[match(ids, first$id), ]
wide$treatment <- first$treatment
wide$risk_factor <- first$risk_factor
wide$pattern <- factor(first$pattern)
for (t in times) wide[[paste0("Y_", t)]] <- df$Y[df$time == t][match(ids, df$id[df$time == t])]

y_cols <- paste0("Y_", times)
ini <- mice::mice(wide, m = 1, maxit = 0, printFlag = FALSE)
method <- ini$method; method[] <- ""; method[y_cols] <- "pmm"
predictors <- ini$predictorMatrix; predictors[,] <- 0
for (col in y_cols)
  predictors[col, c("treatment", "risk_factor", "pattern", setdiff(y_cols, col))] <- 1
imp <- mice::mice(wide, m = m, maxit = maxit, method = method,
                  predictorMatrix = predictors, seed = seed, printFlag = FALSE)

mis_idx <- which(is.na(df$Y))
out <- do.call(rbind, lapply(seq_len(m), function(k) {
  completed <- mice::complete(imp, action = k)
  y_imp <- vapply(mis_idx, function(j)
    completed[match(df$id[j], ids), paste0("Y_", df$time[j])], numeric(1))
  data.frame(imputation = k, row_index = mis_idx, Y_imp = y_imp)
}))
write.csv(out, output_csv, row.names = FALSE)
