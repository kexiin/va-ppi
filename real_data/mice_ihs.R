# MICE with predictive mean matching for the Intern Health Study analysis (wide format).
# Usage: Rscript mice_ihs.R MAXIT INPUT_CSV OUTPUT_CSV M SEED
# Input: one row per subject with the PHQ-9 outcomes Y_1..Y_5 (BL, Q1--Q4), the
# response indicators R_1..R_5 and the baseline covariates. Each outcome Y_q is
# imputed from the other outcomes, the response indicators at the other visits and
# the baseline covariates. The M completed datasets come from M independent chains
# of MAXIT iterations each. Output: imputation, row, Y_1..Y_5.
args <- commandArgs(trailingOnly = TRUE)
maxit <- as.integer(args[[1]]); input_csv <- args[[2]]; output_csv <- args[[3]]
m <- as.integer(args[[4]]); seed <- as.integer(args[[5]])

wide <- read.csv(input_csv)
y_cols <- grep("^Y_", names(wide), value = TRUE)
ini <- mice::mice(wide, m = 1, maxit = 0, printFlag = FALSE)
method <- ini$method; method[] <- ""
predictors <- ini$predictorMatrix; predictors[, ] <- 0
for (col in y_cols) if (anyNA(wide[[col]])) {
  own_indicator <- sub("^Y_", "R_", col)
  method[col] <- "pmm"
  predictors[col, setdiff(names(wide), c(col, own_indicator))] <- 1
}
imp <- mice::mice(wide, m = m, maxit = maxit, method = method,
                  predictorMatrix = predictors, seed = seed, printFlag = FALSE)

out <- do.call(rbind, lapply(seq_len(m), function(k) {
  completed <- mice::complete(imp, action = k)
  data.frame(imputation = k, row = seq_len(nrow(completed)), completed[, y_cols])
}))
write.csv(out, output_csv, row.names = FALSE)
