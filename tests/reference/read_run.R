# Extract the observed linkage data from an RDS file using base R.
args <- commandArgs(trailingOnly = TRUE)
run <- readRDS(args[1])
config <- run$config

# Transpose matrices before writing so NumPy can read them in row-major order.
save_array <- function(name, values) {
    if (is.matrix(values)) values <- t(values)
    if (is.logical(values)) values <- as.raw(values)
    writeBin(as.vector(values), file.path(args[2], name))
}
save_array("dist", run$distMatrix)
save_array("equal", run$EqualMat == 1)
save_array("tot_a", as.double(run$FileA$numEmpTot))
save_array("tot_b", as.double(run$FileB$numEmpTot))
save_array("nz_a", as.matrix(run$FileA[, 2:51]) != 0)
save_array("nz_b", as.matrix(run$FileB[, 2:51]) != 0)
save_array("groups", as.integer(run$sameGroup))

# Only the appended tail is known. Convert B indices to zero-based values.
fixed <- c(rep(-1L, config$allRecA), config$allRecB + seq_len(config$numKnown) - 1)
save_array("known", as.integer(fixed))
save_array("truth", as.integer(run$whicInA - 1))
