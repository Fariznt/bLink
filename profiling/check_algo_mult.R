# Run the sampler from checkAlgoMult.r on the same ONS observations as link().
# The source file and its saved simulations remain untouched.
suppressPackageStartupMessages(library(rstanarm))
args <- commandArgs(trailingOnly = TRUE)
cfg <- jsonlite::read_json(args[1], simplifyVector = TRUE)
stopifnot(cfg$case == "ons-batch-scoring-custom-updates", cfg$chains == 1, !cfg$within_group_swaps)
profile <- cfg$mode == "profile"

# The prototype assumes unknown A rows come first and the known links
# occupy matching tails of both files. Refuse a different CSV layout.
records <- read.csv(cfg$csv, fileEncoding = "UTF-8", stringsAsFactors = FALSE)
a <- subset(records, file == "A")
b <- subset(records, file == "B")
allRecA <- sum(a$known_b == -1)
numKnown <- nrow(a) - allRecA
allRecB <- nrow(b) - numKnown
stopifnot(allRecA == 40, numKnown == 200, allRecB == 1000,
          all(a$row == seq_len(nrow(a)) - 1), all(b$row == seq_len(nrow(b)) - 1),
          all(a$known_b == c(rep(-1, allRecA), allRecB + seq_len(numKnown) - 1)))
truth <- a$true_b[seq_len(allRecA)] + 1L
sameGroup <- a$group
numGroups <- length(unique(sameGroup))

# Restore the name, 50 state columns and employment total in prototype order.
employment <- function(rows) {
    states <- rows[sprintf("state_%02d", 1:50)]
    data.frame(randSelectB = rows$name, states, numEmpTot = rowSums(states))
}
FileA <- employment(a)
FileB <- employment(b)
similarity <- readBin(file.path(dirname(args[1]), "similarity.bin"),
                      "double", nrow(a) * nrow(b))
stopifnot(length(similarity) == nrow(a) * nrow(b))
distMatrix <- matrix(similarity, nrow(a), byrow = TRUE)
EqualMat <- 1 * (distMatrix >= 0.9)

# Locate statements by their prefixes so unrelated edits do not shift
# timing boundaries. Fail if an anchor is ambiguous within its section.
source_lines <- readLines("research-prototype-files/checkAlgoMult.r", warn = FALSE)
anchor <- function(prefix, after = 0L, before = Inf) {
    found <- which(startsWith(trimws(source_lines), prefix))
    found <- found[found > after & found < before]
    if (length(found) != 1L) stop("Expected one source anchor for ", prefix)
    found
}
setup <- anchor("FileAIsZero =")
loop <- anchor("for(i in 2:numMCMC)")
init <- anchor("numMCMC =", before = loop)
fit_start <- anchor("distVec = distMatrix[", after = init, before = loop)
fit_end <- anchor("probE[1] = rbeta(", before = loop)
links <- anchor("currPermA = permutA[,i-1]")
parameters <- anchor("distVec = distMatrix[cbind(1:(allRecA+numKnown), permutA[,i])]")
stan <- anchor("betaReg = stan_betareg(", after = loop)
stan_end <- anchor("lsig[i] = val[2]")
last <- anchor("pProbMatEmpNZero[i,] =")
stopifnot(all(diff(c(setup, init, fit_start, fit_end, loop, links, parameters, stan, stan_end, last)) > 0))

# Precompute state flags and group observations outside the sampler clock.
preprocessing <- parse(text = source_lines[setup:(init - 1L)])

# The first R column holds the starting state. Asking for N completed sweeps
# therefore requires N + 1 columns.
source_lines[init] <- "numMCMC <- completed + 1L"
clock <- function() proc.time()[["elapsed"]]

# Preserve the prototype's random draws. Measure the known-link fit separately
# from allocation and sampling. All later Stan refits remain in the total.
source_lines[fit_start] <- paste("fit_begin <- clock()", source_lines[fit_start], sep = "\n")
source_lines[fit_end] <- paste(
    source_lines[fit_end],
    "known_link_fit_s <- clock() - fit_begin",
    # A different chain seed changes the prototype's fit. Use the same fixed
    # name parameters as Python while retaining R's chain-specific RNG state.
    "if (cfg$seed != initial$seed) {",
    "    lmu[1] <- 1 / (1 + exp(-initial$intercept))",
    "    lsig[1] <- initial$precision",
    "    probE[1] <- initial$p_exact",
    "}", sep = "\n")
initial <- cfg$ons_name_start
expected <- c(1 / (1 + exp(-initial$intercept)), initial$precision, initial$p_exact)

if (profile) {
    # Insert only timers. The name-model timer is nested in parameter sampling.
    source_lines[links] <- paste("link_start <- clock()", source_lines[links], sep = "\n")
    source_lines[parameters] <- paste(
        "param_start <- clock()",
        "link_s <- link_s + (param_start - link_start)",
        source_lines[parameters], sep = "\n")
    source_lines[stan] <- paste("name_start <- clock()", source_lines[stan], sep = "\n")
    source_lines[stan_end] <- paste(source_lines[stan_end],
                                   "name_s <- name_s + (clock() - name_start)", sep = "\n")
    source_lines[last] <- paste(source_lines[last],
                               "param_s <- param_s + (clock() - param_start)", sep = "\n")
    source_lines[loop - 1L] <- paste(source_lines[loop - 1L],
                                    "init_s <- clock() - start - known_link_fit_s", sep = "\n")
}
# Read just one complete expression starting at the outer for loop.
# The next expressions in the prototype are reporting and plotting.
initialization <- parse(text = source_lines[init:(loop - 1L)])
sweeps <- parse(text = source_lines[loop:length(source_lines)], n = 1L)
sampler <- as.expression(c(initialization, sweeps))

# Each evaluation has fresh local variables and the same seed. Only the
# sampler itself runs inside the clock, excluding source parsing and grading.
run_once <- function(completed, warmup = FALSE) {
    # Keep both blocks in the same scope as in the original script.
    # empInStateLinked() looks up OrOnVec() from sampler initialization.
    eval(preprocessing, envir = environment())
    link_s <- param_s <- name_s <- 0
    start <- clock()
    set.seed(cfg$seed)
    eval(sampler, envir = environment())
    elapsed <- clock() - start - known_link_fit_s

    # Column one retains the actual starting values. Detect any drift in the
    # seed-1 fit before comparing timings with the fixed Python inputs.
    actual <- c(lmu[1], lsig[1], probE[1])
    if (!isTRUE(all.equal(actual, expected, tolerance = 1e-12))) {
        stop("The R starting parameters differ from the saved ONS inputs")
    }
    if (warmup) return(list(total_s = elapsed, known_link_fit_s = known_link_fit_s))

    # Grade only completed sweeps, using Python's first-observed tie break.
    draws <- permutA[, -1, drop = FALSE]
    fixed <- allRecA + seq_len(numKnown)
    stopifnot(ncol(draws) == completed, all(draws >= 1 & draws <= nrow(b)),
              all(draws[fixed, ] == allRecB + seq_len(numKnown)),
              all(apply(draws, 2, anyDuplicated) == 0))
    kept <- draws[seq_len(allRecA), (cfg$burn_in + 1):completed, drop = FALSE]
    modes <- apply(kept, 1, function(x) {
        values <- unique(x)
        values[which.max(tabulate(match(x, values)))]
    })
    trial <- list(total_s = elapsed, known_link_fit_s = known_link_fit_s, correct = sum(modes == truth),
                  evaluated = allRecA, mean_p_true = mean(kept == truth))
    if (profile) {
        # Every unknown row sees all unoccupied B rows plus its current B.
        candidates <- allRecA * (allRecB - allRecA + 1) * completed
        trial <- c(trial, list(initialization_s = init_s, link_sampling_s = link_s, swap_sampling_s = 0,
                              parameter_sampling_s = param_s, name_model_s = name_s,
                              other_s = elapsed - (init_s + link_s + param_s),
                              counters = list(candidate_scores = candidates,
                                              stan_fits = completed + 1L)))
    }
    trial
}

first_n <- if (profile) 1L else cfg$iterations
first <- run_once(first_n, warmup = TRUE)
runs <- lapply(seq_len(cfg$repeats), function(i) run_once(cfg$iterations))
output <- list(first_call_s = first$total_s, first_call_iterations = first_n, runs = runs,
               first_call_known_link_fit_s = first$known_link_fit_s,
               median_known_link_fit_s = median(vapply(runs, function(x) x$known_link_fit_s, numeric(1))),
               r_version = R.version.string, rstanarm = as.character(packageVersion("rstanarm")),
               rstan = as.character(packageVersion("rstan")))
jsonlite::write_json(output, args[2], auto_unbox = TRUE, digits = NA)
