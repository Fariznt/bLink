library(stringdist)   # optional string distances (commented alternative below)
library(levitate)     # lev_token_set_ratio for name similarity
library(rstanarm)     # stan_betareg for lmu / lsig
# Load reference institution names from CSV (column "Institutions" used below)
namesFile = read.csv("Gov Orgs ONS.csv", header = TRUE)

# Simulation size: file A (FDI), establishments to match
allRecA = 40
# Simulation size: file B (QCEW), candidate pool (first allRecB rows only/incorrect ones)
allRecB = 1000
# Extra rows appended to B with planted correct links; ground truth associated with these 
# are used to check the sampler later
numKnown = 200
# In checkAlgoMult: each row gets a 50-column state employment matrix (many cells zeroed), then a total.
# Here: one random employee count per row.
# Synthetic employee count per B-row (and per known-link row), one draw per row
numEmp = round(rgamma(allRecB+numKnown,100,1.5)) # random integers generated from gamma distribution

# In checkAlgoMult: file B is built in one step as a data frame with name, state columns, and total.
# Here: two columns pasted with cbind (name + count).
# Build file B: sample allRecB + numKnown distinct institution names, bind with employee counts (2 columns)
randSelectB = sample(namesFile$Institutions, allRecB + numKnown, replace = FALSE)
FileB = cbind(randSelectB,numEmp) # so now have row with institution name samples and with rng employee counts
# Row indices in B that are copied into A (true links for evaluation); no replacement
whichInA = sample(1:allRecB,allRecA,replace=FALSE)
# File A = those B rows plus the numKnown planted link rows at the end of B
# taking numKnown rows from after allRecB indices to act as known values in matching (rng would be better in future)
FileA = FileB[c(whichInA,(allRecB+1):(allRecB+numKnown)),]

# creating dataframes
# records to match (File A) and candidate pool (File B)
FileA = data.frame(FileA) # each row is an institution, with col 1 being name and col 2 being employee count
FileB = data.frame(FileB) # each row is an institution, with col 1 being name and col 2 being employee count
FileB$numEmp = as.numeric(FileB$numEmp) # convert number of employees column back to numbers (cbind made it text asw)

# In checkAlgoMult: before editing characters, each name tosses a coin (80% mild / 20% harsher typo rates).
# Here: always uses the same mild rates on every name.
# Perturb File A names character-by-character (random typo or deletion) to mimic noisy reporting
for(i in 1:(allRecA+numKnown))
{
  newName = FileA[i,1]
  # Per character: 1 = leave as-is, 2 = replace with random letter, 3 = delete character
  whichToDo = sample(1:3,nchar(newName),prob=c(0.9,0.05,0.05),replace=TRUE)
  for(j in which(whichToDo==2))
  {
    substr(newName, j, j) = sample(letters,1,replace=TRUE) # sample 1 random letter to replace index j
  }
  
  for(j in sort(which(whichToDo==3),decreasing=TRUE))
  {
    newName = paste(substr(newName, 1, j-1), substr(newName, j+1, nchar(newName)),sep="") # delete char
  }
  FileA[i,1] = newName

}

# Similarity of every A name vs every B name: matrix rows = A, columns = B.
# In checkAlgoMult: a second matrix marks "exact" pairs (similarity at least 0.9) for an extra match parameter.
#distMatrix = outer(FileA[,1], FileB[,1], stringdist, method="lv")
distMatrix = outer(FileA[,1], FileB[,1], lev_token_set_ratio) # matrix built using Levenshtein Token Set Ratio on each name pair
# Clamp 1 and 0 so values stay strictly inside (0,1) for beta likelihoods later
distMatrix[which(distMatrix == 1)] = 0.9999 # to keep beta dist finite
distMatrix[which(distMatrix == 0)] = 0.0001

# Assign each A-row to a "company" group. The same grouping is used in checkAlgoMult.
numGroups = (allRecA+numKnown)/2 # half the groups as institutions to match
sameGroup = sample(1:numGroups,allRecA+numKnown, replace = TRUE) # sample from group indices for each row (assignment)
numGroups = length(unique(sameGroup)) # re-init numGroups because sampler might not have sampled some of the groups---
# ..this is tacky but the point is to know number of groups and indices assigned for allRecA+numKnown many rows
# turn per-establishment employment into per-company totals, then copy each company’s total onto every 
# row in that company.
totalNumEmp = tapply(as.numeric(FileA[,2]), sameGroup, sum) # take employment row, group by sameGroup, sum within group
perGroup = matrix(0,1,(allRecA+numKnown)/2) # 1 x 120 matrix of 0s w/ col g corresponding to company g
perGroup[1,as.numeric(names(totalNumEmp))] = totalNumEmp # put each group's sum from totalNumEmp in corresponding cols
FileA$numEmpPerGroup = perGroup[1,sameGroup] # set each establishment's employee count to the company sum

# Outer MCMC length. MhSteps is only for this script's pairwise swap updates; checkAlgoMult does not use it.
numMCMC = 4000
MhSteps = 300

# In checkAlgoMult: the chain starts at the correct matches (whichInA plus the planted tail rows).
# Here: a random shuffle of B indices.
# Random starting assignment: which B index each A slot (1..allRecA) points to
permutStart = sample(1:allRecB, allRecB, replace=FALSE)

# Store match history: permutA[i,k] = B-index for A-row i; permutB[j,k] = A-row for B j.
# In checkAlgoMult: both matrices include all A rows (allRecA + numKnown), not just the first allRecA.
permutA = matrix(NA, allRecA, numMCMC) # all null, numMCMC cols, allRecA rows
permutB = matrix(NA, allRecB, numMCMC) # all null, numMCMC cols, allRecB rows
# so we have a chain for each A-row and each B-row, for numMCMC iterations of MCMC
# these are not independent pieces of information, they can be derived from each other, but
# we track both for computational reasons
# MCMC will characterize a distribution representing similarity (beyond just names) between rows of A and B

# In checkAlgoMult: column 1 is the true starting matches written directly (no order() step).
# Column 1 of the chains: store the random starting match in both directions.
# permutA[i,1] = B-row linked to A-row i; permutB[j,1] = A-row linked to B-row j (>allRecA means unmatched)
permutA[,1] = order(permutStart)[1:allRecA]  # order() inverts the shuffle: each A-row gets its B partner
permutB[,1] = permutStart                      # the raw shuffle itself

# Vectors (length numMCMC+1) to store a parameter value at every MCMC step; index 1 is the start.
# In checkAlgoMult: also tracks exact-match probability, log-total-employment mean/variance, and 50 state pattern probabilities.
lmu = rep(1, numMCMC+1)    # rep(value, n): repeat value n times; beta mean for name similarity
lsig = rep(1, numMCMC+1)   # beta precision (phi)
sigma = rep(1, numMCMC+1)  # scale of employment-balance noise across company groups

# In checkAlgoMult: lmu and lsig are fit with stan_betareg on the planted known links before the loop starts.
# Hard-coded starting values for the name-similarity model (instead of fitting first).
lmu[1] = 0.81
lsig[1] = 4.3
#lmu[1] = mean((distMatrix[cbind(permutStart[which(permutStart <= allRecA)],which(permutStart <= allRecA))]))  # alt. init from start perm

# In checkAlgoMult: same sd() idea but uses enterprise totals (numEmpTot), not numEmpPerGroup below.
# Starting sigma: how far company employment totals in A diverge from summed B employment per group.
# tapply(vec, groups, fun) splits vec by group label and applies fun to each piece; sd() = standard deviation.
numEmpLink = tapply(FileB$numEmp[c(permutA[,1],(allRecB+1):(allRecB+numKnown))], sameGroup, sum)
totalNumEmp = tapply(FileA$numEmpPerGroup, sameGroup, unique)
sigma = sd(totalNumEmp-numEmpLink)

# Outer MCMC loop: skip i=1 (already initialized); each i updates the match then refits parameters.
samp2 = c(0,0)     # c() builds a vector; will hold two B-row indices picked for a swap
vec= 1:allRecB     # shorthand for the sequence 1, 2, ..., allRecB
for(i in 2:numMCMC)
{
  currPermA = permutA[,i-1]  # [,col] extracts one column = previous A->B matching
  currPermB = permutB[,i-1]  # previous B->A matching
  
  # In checkAlgoMult: each A row is updated in turn by sampling a B partner
  # with probability based on name score, exact-match flag, total employment, and state patterns.
  # Here: simpler Metropolis-Hastings — propose swapping two B-rows' A owners, MhSteps times per outer step.
  for(j in 1:MhSteps)  
  {

    propPerB = currPermB  # copy current state; modify the copy to form a proposal5
    propPerA = currPermA
    
    # Draw two distinct B-row indices to swap their current A-row owners
    samp2[1] = sample(currPermA, 1, replace = FALSE)       # sample(): random draw; replace=FALSE = no repeats
    samp2[2] = sample(vec[-samp2[1]], 1, replace = FALSE)  # vec[-x] drops element x from the sequence
    
    # Swap which A-row owns each of those two B slots in the proposal
    propPerB[c(samp2[1],samp2[2])] = currPermB[c(samp2[2],samp2[1])]
    
    # Build log acceptance ratio: upper = proposed state, lower = current state (start at 0)
    upper = 0
    lower = 0
    if(currPermB[samp2[1]] <= allRecA && currPermB[samp2[2]] <= allRecA)
    {
      # Both B rows are matched to an A row: fix up the inverse map propPerA for the swap
      propPerA[currPermB[c(samp2[1],samp2[2])]] = currPermA[currPermB[c(samp2[2],samp2[1])]]
      
      # Name-similarity score: dbeta(x, shape1, shape2, log=TRUE) = log density under Beta(shape1, shape2)
      # Shapes are built from lmu (mean) and lsig (precision): mean = shape1 / (shape1 + shape2)
      #upper = dnorm(log(distMatrix[propPerB[samp2[2]],samp2[2]]), lmu[i-1], lsig[i-1], log = TRUE) +
      #        dnorm(log(distMatrix[propPerB[samp2[1]],samp2[1]]), lmu[i-1], lsig[i-1], log = TRUE)
      upper = dbeta((distMatrix[propPerB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE) +
              dbeta((distMatrix[propPerB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
      
      #lower = dnorm(log(distMatrix[currPermB[samp2[2]],samp2[2]]), lmu[i-1], lsig[i-1], log = TRUE) +
      #        dnorm(log(distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1], lsig[i-1], log = TRUE)
      lower = dbeta((distMatrix[currPermB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE) +
              dbeta((distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
      # If the swap crosses company groups, also score how well employment totals still balance
      if(sameGroup[propPerB[samp2[1]]] != sameGroup[propPerB[samp2[2]]])
      {
        # Per affected group: sum B employment linked to that group minus A's reported group total
        newGroup1 = sameGroup[propPerB[samp2[1]]]
        sameGroupA1 = which(sameGroup == newGroup1)  # which(): row indices where condition is TRUE
        sumInGroup1 = sum(FileB$numEmp[c(propPerA[sameGroupA1[sameGroupA1 <= allRecA]],
                                          allRecB+sameGroupA1[sameGroupA1 > allRecA]-allRecA)]) - 
                                                            FileA$numEmpPerGroup[propPerB[samp2[1]]]
        newGroup2 = sameGroup[propPerB[samp2[2]]]
        sameGroupA2 = which(sameGroup == newGroup2)
        sumInGroup2 = sum(FileB$numEmp[c(propPerA[sameGroupA2[sameGroupA2 <= allRecA]],
                                         allRecB+sameGroupA2[sameGroupA2 > allRecA]-allRecA)]) - 
                                                              FileA$numEmpPerGroup[propPerB[samp2[2]]]   
        upper = upper + dnorm(sumInGroup1,0,sigma[i-1], log = TRUE) + dnorm(sumInGroup2,0,sigma[i-1], log = TRUE)  # dnorm: normal density; residual near 0 is good
        
        newGroup1 = sameGroup[currPermB[samp2[1]]]
        sameGroupA1 = which(sameGroup == newGroup1)
        sumInGroup1 = sum(FileB$numEmp[c(currPermA[sameGroupA1[sameGroupA1 <= allRecA]],
                                         allRecB+sameGroupA1[sameGroupA1 > allRecA]-allRecA)]) - 
                                                                FileA$numEmpPerGroup[currPermB[samp2[1]]]
        newGroup2 = sameGroup[currPermB[samp2[2]]]
        sameGroupA2 = which(sameGroup == newGroup2)
        sumInGroup2 = sum(FileB$numEmp[c(currPermA[sameGroupA2[sameGroupA2 <= allRecA]],
                                         allRecB+sameGroupA2[sameGroupA2 > allRecA]-allRecA)]) - 
                                                          FileA$numEmpPerGroup[currPermB[samp2[2]]]   
        lower = lower + dnorm(sumInGroup1,0,sigma[i-1], log = TRUE) + dnorm(sumInGroup2,0,sigma[i-1], log = TRUE)
      }
    } else{
      # Only one B row is matched to A: point that A-row at the other B row in the proposal
      propPerA[currPermB[samp2[1]]] = samp2[2]
      
      #upper = dnorm(log(distMatrix[...]), ...)  # single-slot case (old likelihood)
      upper = dbeta((distMatrix[propPerB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
      
      #lower = dnorm(log(distMatrix[...]), ...)
      lower = dbeta((distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
      
      newGroup = sameGroup[propPerB[samp2[2]]]
      sameGroupA = which(sameGroup == newGroup)
      sumInGroup1 = sum(FileB$numEmp[c(propPerA[sameGroupA[sameGroupA <= allRecA]],
                                       allRecB+sameGroupA[sameGroupA > allRecA]-allRecA)]) - 
                                                FileA$numEmpPerGroup[propPerB[samp2[2]]]
      upper = upper + dnorm(sumInGroup1,0, sigma[i-1], log = TRUE)
        
      newGroup2 = sameGroup[currPermB[samp2[1]]]
      sameGroupA = which(sameGroup == newGroup2)
      sumInGroup1 = sum(FileB$numEmp[c(currPermA[sameGroupA[sameGroupA <= allRecA]],
                                       allRecB+sameGroupA[sameGroupA > allRecA]-allRecA)]) - 
                                                      FileA$numEmpPerGroup[currPermB[samp2[1]]]
      lower = lower + dnorm(sumInGroup1,0, sigma[i-1], log = TRUE)
    }
    
    # Metropolis-Hastings accept/reject: keep proposal if log(uniform draw) < log posterior ratio
    if(log(runif(1)) < upper - lower)  # runif(1): one draw from Uniform(0, 1)
    {
      # Debug guard: permutA and permutB should stay mutual inverses on matched rows (should never fire)
      if(length(which(propPerB[propPerA] != 1:allRecA))  > 0)  # length(which(...)) counts inconsistencies
      {
        gggg  # deliberate typo to halt execution if maps disagree
      }
      currPermA = propPerA  # accept: carry proposal forward to the next inner step
      currPermB = propPerB
      
    } 
  }
  
  # Write this iteration's match into column i of the chain matrices
  permutA[,i] = currPermA
  permutB[,i] = currPermB
  
  # Name-similarity score for every matched pair under the new permutation.
  # cbind(row, col) builds index pairs; distMatrix[cbind(...)] reads those cells as a vector.
  # In checkAlgoMult: the same step also updates probE using which matches look exact (similarity >= 0.9).
  distVec = distMatrix[cbind(1:(allRecA+numKnown),c(permutA[,i], (allRecB+1):(allRecB+numKnown)))]
  distVec = data.frame(distVec)  # stan_betareg expects a data frame
  prior_int = normal(location = 1.3, scale = 0.5)  # prior on beta-regression intercept
  prior_phi = normal(location = 4.7, scale = 0.5)  # prior on beta-regression precision

  # Refit beta model on current similarities; take MCMC draw 500 as the new lmu and lsig
  betaReg = stan_betareg(distVec~1,data = distVec, link = "logit", chains = 1, iter = 1000,
                         prior_intercept = prior_int, prior_phi = prior_phi)
  val = as.matrix(betaReg)[500,]  # as.matrix() pulls posterior draws; one row = one draw
  lmu[i] = 1/(1+exp(-val[1]))    # logit link: convert intercept back to a (0,1) mean
  lsig[i] = val[2]
  #lmu[i] = 1/(1+exp(-1.3))  # fixed hyperparameter alternatives (not used)
  #lsig[i]= 4.7
  #mm = mean(log(distMatrix[cbind(1:allRecA,permutA[,i])]))
  #mm = 1.5
  #S = sum((log(distMatrix[cbind(1:allRecA,permutA[,i])]) - mm)^2)
  #lsig[i] = S/rchisq(1, allRecA - 1)
  #lsig[i] = 0.5
  #lmu[i] = rnorm(1, mean = mm, sd = sqrt(lsig)/sqrt(allRecA))
  
  # In checkAlgoMult: this sigma update is disabled. Each iteration instead draws parameters for
  # how log enterprise totals differ between A and linked B, and how often state-level zero/nonzero patterns agree.
  # Gibbs update for sigma: scale from squared employment residuals, divided by a chi-square draw
  numEmpLink = tapply(FileB$numEmp[c(permutA[,1], (allRecB+1):(allRecB+numKnown))], sameGroup, sum)
  sigma[i] = numGroups * mean((totalNumEmp-numEmpLink)^2) / rchisq(1,df=numGroups)  # rchisq(): random chi-square draw
  
}

# Helper: most common value in a vector (discrete "posterior mode" over MCMC columns).
Mode <- function(x) {
  ux <- unique(x)                        # unique(): drop duplicates, keep one of each value
  ux[which.max(tabulate(match(x, ux)))]  # tabulate counts occurrences; which.max picks the mode
}

# For each A-row, mode of its matched B index over the second half of the chain (burn-in discarded)
bestMatch = apply(permutA[,(numMCMC/2):numMCMC],1,Mode)  # apply(matrix, margin, fun): margin 1 = row-wise
# Ground-truth B indices for the first allRecA rows — print side by side with estimates
whichInA
bestMatch

# Plot kernel density of name similarity: black = estimated matches, red = true matches
plot(density( distMatrix[cbind(1:40,bestMatch)]))  # density(): smooth distribution for plotting
lines(density( distMatrix[cbind(1:40,whichInA)]),col="red")  # lines(): overlay a second curve

# Inspect similarity scores under posterior-mode matching vs true matching (prints in console)
distMatrix[cbind(1:allRecA,bestMatch)]
distMatrix[cbind(1:allRecA,whichInA)]

# Beta regression on similarities for planted known-link rows only (diagonal of the known block)
check = distMatrix[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
check=data.frame(check)
betaRegC = stan_betareg(check~1,data = check, link = "logit", chains = 1, iter = 1000,
                       prior_intercept = prior_int, prior_phi = prior_phi)
summary(betaRegC)  # summary(): print fitted coefficient estimates

# Same model, but using true matches for the first allRecA rows + planted tail for the rest
check = distMatrix[cbind(1:(allRecA+numKnown),c(whichInA,(allRecB+1):(allRecB+numKnown)))]
check=data.frame(check)
betaRegC = stan_betareg(check~1,data = check, link = "logit", chains = 1, iter = 1000,
                        prior_intercept = prior_int, prior_phi = prior_phi)
summary(betaRegC)

# ---------------------------------------------------------------------------
# ADDED: match evaluation summaries + persist run artifacts under
# checkAlgo_runs/run_NNN/ (no change to the original objects/plots above).
# ---------------------------------------------------------------------------
postCols = (numMCMC / 2):numMCMC
matchCorrect = (bestMatch == whichInA)
matchAccuracy = mean(matchCorrect)
postProbTrue = sapply(1:allRecA, function(i) mean(permutA[i, postCols] == whichInA[i]))
trueNameRank = sapply(1:allRecA, function(i) {
  sims = distMatrix[i, 1:allRecB]
  rank(-sims, ties.method = "min")[whichInA[i]]
})
simBest = distMatrix[cbind(1:allRecA, bestMatch)]
simTrue = distMatrix[cbind(1:allRecA, whichInA)]

summaryStats = list(
  nA = allRecA,
  nB = allRecB,
  numKnown = numKnown,
  numMCMC = numMCMC,
  MhSteps = MhSteps,
  burnInDiscarded = numMCMC / 2 - 1,
  matchAccuracy = matchAccuracy,
  nCorrect = sum(matchCorrect),
  meanPostProbTrue = mean(postProbTrue),
  medianPostProbTrue = median(postProbTrue),
  meanTrueNameRank = mean(trueNameRank),
  medianTrueNameRank = median(trueNameRank),
  meanSimBestMatch = mean(simBest),
  meanSimTrueMatch = mean(simTrue),
  perRow = data.frame(
    aIndex = 1:allRecA,
    trueB = whichInA,
    bestMatch = bestMatch,
    correct = matchCorrect,
    postProbTrue = postProbTrue,
    trueNameRank = trueNameRank,
    simBestMatch = simBest,
    simTrueMatch = simTrue
  )
)
cat("\n=== Match evaluation (added) ===\n")
cat(sprintf("Mode match accuracy: %d / %d (%.1f%%)\n",
            summaryStats$nCorrect, allRecA, 100 * matchAccuracy))
cat(sprintf("Mean posterior P(true match): %.3f\n", summaryStats$meanPostProbTrue))
cat(sprintf("Median name-similarity rank of true B (1=best): %.1f\n",
            summaryStats$medianTrueNameRank))
cat(sprintf("Mean name similarity: bestMatch=%.3f, true=%.3f\n",
            summaryStats$meanSimBestMatch, summaryStats$meanSimTrueMatch))
print(summaryStats$perRow)

runsRoot = "checkAlgo_runs"
if (!dir.exists(runsRoot)) {
  dir.create(runsRoot)
}
existingRuns = list.dirs(runsRoot, full.names = FALSE, recursive = FALSE)
runNums = suppressWarnings(as.integer(sub("^run_", "", existingRuns)))
runNums = runNums[!is.na(runNums)]
nextRun = if (length(runNums) == 0) 1L else max(runNums) + 1L
runDir = file.path(runsRoot, sprintf("run_%03d", nextRun))
dir.create(runDir)

# check currently holds the true-match similarities from the last betaRegC block above
checkTrue = check$check
checkKnown = distMatrix[cbind((allRecA + 1):(allRecA + numKnown),
                              (allRecB + 1):(allRecB + numKnown))]

rawData = list(
  config = list(
    allRecA = allRecA,
    allRecB = allRecB,
    numKnown = numKnown,
    numMCMC = numMCMC,
    MhSteps = MhSteps,
    lmuStart = lmu[1],
    lsigStart = lsig[1]
  ),
  FileA = FileA,
  FileB = FileB,
  whichInA = whichInA,
  sameGroup = sameGroup,
  numEmp = numEmp,
  distMatrix = distMatrix,
  permutA = permutA,
  permutB = permutB,
  lmu = lmu,
  lsig = lsig,
  sigma = sigma,
  postCols = postCols,
  bestMatch = bestMatch,
  simBest = simBest,
  simTrue = simTrue,
  checkKnown = checkKnown,
  checkTrue = checkTrue,
  prior_int = prior_int,
  prior_phi = prior_phi
)

saveRDS(rawData, file.path(runDir, "raw.rds"))
saveRDS(summaryStats, file.path(runDir, "summary.rds"))

png(file.path(runDir, "density_best_vs_true.png"), width = 800, height = 600)
plot(density(distMatrix[cbind(1:40, bestMatch)]),
     main = sprintf("run_%03d: name similarity (black=bestMatch, red=true)", nextRun))
lines(density(distMatrix[cbind(1:40, whichInA)]), col = "red")
dev.off()

summaryLines = c(
  sprintf("run: %03d", nextRun),
  sprintf("allRecA=%d allRecB=%d numKnown=%d numMCMC=%d MhSteps=%d",
          allRecA, allRecB, numKnown, numMCMC, MhSteps),
  sprintf("mode_match_accuracy: %d / %d (%.4f)",
          summaryStats$nCorrect, allRecA, matchAccuracy),
  sprintf("mean_post_prob_true: %.4f", summaryStats$meanPostProbTrue),
  sprintf("median_post_prob_true: %.4f", summaryStats$medianPostProbTrue),
  sprintf("mean_true_name_rank: %.2f", summaryStats$meanTrueNameRank),
  sprintf("median_true_name_rank: %.1f", summaryStats$medianTrueNameRank),
  sprintf("mean_sim_bestMatch: %.4f", summaryStats$meanSimBestMatch),
  sprintf("mean_sim_true: %.4f", summaryStats$meanSimTrueMatch),
  "",
  "per-row:",
  capture.output(print(summaryStats$perRow, row.names = FALSE))
)
writeLines(summaryLines, file.path(runDir, "summary.txt"))
write.csv(summaryStats$perRow, file.path(runDir, "per_row.csv"), row.names = FALSE)

cat(sprintf("\nSaved run artifacts to %s\n", runDir))
cat("  raw.rds          — full inputs/chains for post-hoc stats without re-running MCMC\n")
cat("  summary.rds/txt  — match evaluation summaries\n")
cat("  per_row.csv      — per-establishment accuracy table\n")
cat("  density_best_vs_true.png\n")
