rm(list = ls())  # wipe workspace so leftover objects from a prior run cannot pollute this one
library(stringdist)   # optional string distances (commented alternative below)
library(levitate)     # lev_token_set_ratio for name similarity
library(rstanarm)     # stan_betareg for lmu / lsig
library(betareg)      # beta regression utilities (loaded alongside rstanarm)

# Load reference institution names from CSV (column "Institutions" used below)
namesFile = read.csv("Gov Orgs ONS.csv", header = TRUE)
namesFile$Institutions = stringr::str_conv(namesFile$Institutions, "UTF-8")

# --- Run label -------------------------------------------------------------
# Free-text note describing what this run is, saved into the run folder so runs
# stay identifiable months later. Edit the string here, or override per-run
# without touching the file:
#   CHECKALGO_RUN_LABEL="name signal only" Rscript checkAlgoMult.r
# (an env var is used rather than a plain variable because rm(list=ls()) above
#  wipes anything pre-set in the session).
runLabel = Sys.getenv("CHECKALGO_RUN_LABEL",
                      "algorithm corrections only; ORIGINAL data generation")

# Simulation size: file A (FDI), establishments to match
allRecA = 40
# Simulation size: file B (QCEW), candidate pool (first allRecB rows only/incorrect ones)
allRecB = 1000
# Extra rows appended to B with planted correct links with A elts; ground truth associated with these
# are used to check the sampler later
# this is basically the matches between 240 file A rows and 1200 file B rows that the model knows as true, while 40 are matched
numKnown = 200

# In checkAlgo: one random employee count per row (single scalar).
# Here: each of 1200 File B rows (allRecB+numKnown) gets a 50-column state employment vector (many cells zeroed), then a total.
# rgamma(...): draw continuous gamma values; round() turns them into integer headcounts.
# matrix(..., nrow, ncol): reshape the long vector into (allRecB+numKnown) rows × 50 states.
numEmpPerState = matrix(round(rgamma((allRecB+numKnown)*50,100,1.5)),
                        allRecB+numKnown,50)

# Bernoulli(0.2) mask per cell: rbinom(n, size=1, p=0.2) -> 0/1; round() is redundant but harmless.
# Most state cells become zero so employment is sparse across states (like real multi-state EINs).
numEmp0 = matrix(round(rbinom((allRecB+numKnown)*50,1,0.2)),
                        allRecB+numKnown,50)

numEmpPerState = numEmpPerState*numEmp0  # elementwise: keep count only where mask is 1
# apply(matrix, 1, sum): margin 1 = row-wise; total employees = sum over 50 states
numEmpTot = apply(numEmpPerState,1,sum)

# Build file B in one step: name + 50 state columns + total (unlike checkAlgo's cbind of name+count).
randSelectB = sample(namesFile$Institutions, allRecB + numKnown,replace = FALSE) # sample 1200 institution names
FileB = data.frame(randSelectB,numEmpPerState,numEmpTot) # build fileB as dataframe of name, employee per state, total
# Row indices in B that are copied into A (true links for evaluation); no replacement
whicInA = sample(1:allRecB,allRecA,replace=FALSE)
# File A = those B rows plus the numKnown planted link rows at the end of B
FileA = FileB[c(whicInA,(allRecB+1):(allRecB+numKnown)),]


# In checkAlgo: always uses the same typo rates on every name.
# Here: each name tosses a coin (rbinom) choosing a HARSH or a MILD per-character typo rate.
#
# Which branch is which, measured on 500 real names from the CSV:
#   c(0.9, 0.05, 0.05)                 -> 10% of chars corrupted; ~92% of names altered, mean sim 0.80. HARSH
#   c(0.96, 0.02, 0.02)                ->  4% of chars corrupted.                                       MILD
#   c(1-2*0.02^nchar, 0.02^nchar, ...) ->  0 of 500 names altered at real name lengths.   NO-OP (orig bug)
#
# whichChange = rbinom(1,1,0.8) is 1 w.p. 0.8 and 0 w.p. 0.2, so `if(whichChange==0)` routes
# 20% of names to the harsh branch and 80% to the else branch. That polarity is CORRECT and
# already encodes "small errors are likelier". The original's real defect was that its else
# branch used 0.02^nchar (~1e-51 for a 30-char name), so 80% of names came out completely
# pristine instead of mildly corrupted -- see the else branch below.
# Perturb File A names character-by-character (random typo or deletion) to mimic noisy reporting
for(i in 1:(allRecA+numKnown))
{
  newName = FileA[i,1]  # column 1 is the institution name
  # Coin flip: 1 w.p. 0.8 -> mild else-branch; 0 w.p. 0.2 -> harsh if-branch.
  whichChange = rbinom(1,1,0.8)

  # Polarity unchanged from the original: ==0 fires 20% of the time -> harsh branch.
  if(whichChange==0)
  {
    # HARSH rates: per character, 1 = leave as-is, 2 = replace with random letter, 3 = delete.
    # 10% of characters corrupted -> ~3 bad chars in a 30-char name.
    whichToDo = sample(1:3,nchar(newName),prob=c(0.9,0.05,0.05),replace=TRUE)
    for(j in which(whichToDo==2))  # which(): indices where condition is TRUE
    {
      substr(newName, j, j) = sample(letters,1,replace=TRUE)  # sample 1 random letter at index j
    }
    
    # ORIGINAL deletion order (ACTIVE in this variant): left-to-right; each delete shifts
    # every later index left by one, so subsequent deletes hit the wrong character.
    for(j in sort(which(whichToDo==3),decreasing=FALSE))
    # CORRECTED (commented in this variant): right-to-left, indices stay valid (same as checkAlgo).
    # for(j in sort(which(whichToDo==3),decreasing=TRUE))
    {
      # paste(left, right, sep=""): glue the parts around the deleted character
      newName = paste(substr(newName, 1, j-1), substr(newName, j+1, nchar(newName)),sep="")
    }
  } else{
    # ORIGINAL mild-branch rates (ACTIVE in this variant): 0.02^nchar is ~1e-51 for a
    # 30-char name, so this branch is a no-op -- 0 of 500 test names altered, which leaves
    # ~80% of File A's names completely pristine.
    whichToDo = sample(1:3,nchar(newName),prob=c((1-2*0.02^(nchar(newName))),0.02^(nchar(newName)),
                                                 0.02^(nchar(newName))),replace=TRUE)
    # CORRECTED (commented in this variant): flat 2% substitute / 2% delete per character.
    # whichToDo = sample(1:3,nchar(newName),prob=c(0.96,0.02,0.02),replace=TRUE)
    for(j in which(whichToDo==2))
    {
      substr(newName, j, j) = sample(letters,1,replace=TRUE)
    }
    
    # ORIGINAL deletion order (ACTIVE in this variant): left-to-right; each delete shifts
    # every later index left by one, so subsequent deletes hit the wrong character.
    for(j in sort(which(whichToDo==3),decreasing=FALSE))
    # CORRECTED (commented in this variant): right-to-left, indices stay valid.
    # for(j in sort(which(whichToDo==3),decreasing=TRUE))
    {
      newName = paste(substr(newName, 1, j-1), substr(newName, j+1, nchar(newName)),sep="")
    }
  }
  FileA[i,1] = newName  # write the noisy name back into File A

}

# Similarity of every A name vs every B name: matrix rows = A, columns = B.
# outer(x, y, FUN): apply FUN to every pair (x_i, y_j); here FUN is lev_token_set_ratio.
#distMatrix = outer(FileA[,1], FileB[,1], stringdist, method="lv")  # alt: raw Levenshtein
distMatrix = outer(FileA[,1], FileB[,1], lev_token_set_ratio)
# Clamp 1 and 0 so values stay strictly inside (0,1) for beta likelihoods later
distMatrix[which(distMatrix == 1)] = 0.9999  # to keep beta dist finite
distMatrix[which(distMatrix == 0)] = 0.0001
# Exact-match flag matrix (checkAlgo has no analogue): 1 if similarity >= 0.9, else 0.
# Used later for an extra Bernoulli match parameter probE.
EqualMat=distMatrix
EqualMat[which(distMatrix >= 0.9)] = 1
EqualMat[which(distMatrix < 0.9)] = 0

# Assign each A-row to a "company" group (same idea as checkAlgo).
# Companies can have multiple EINs; employment is later aggregated within group.
numGroups = (allRecA+numKnown)/2  # half as many groups as institutions to match
sameGroup = sample(1:numGroups,allRecA+numKnown, replace = TRUE)  # group label per A-row sampled from numGroups options
numGroups = length(unique(sameGroup))  # re-init: sampler might skip some group ids
# ..this is tacky but the point is to know the actual number of groups and indices assigned

# For each of the 50 state columns (FileA cols 2..51 i.e. state emp cols): aggregate employment by company
# such that employment # in a state is the sum for that entire company (group) in that state,
# then add synthetic noise / zero-pattern flips so A's state pattern is not a perfect copy of B.
# ex. sometimes employee count made 0 in that state, or nonzero employee count make 1 or 2.
# jj indexes columns: 2 = first state, ..., 51 = 50th state.
for(jj in 2:51)
{
    # Row 1 will hold company totals; row 2 will hold noisy zero/nonzero flags
    perGroup = matrix(0,2,(allRecA+numKnown)/2)  # 2 x (numGroups capacity) of zeros
    # tapply(vec, groups, fun): split vec by group label, apply fun to each piece
    totalNumEmp = tapply(as.numeric(FileA[,jj]), sameGroup, sum)
    isEmpN0 = as.numeric(totalNumEmp > 0)   # 1 if company has any employment in this state
    isEmpN0E = isEmpN0                      # copy; then flip some bits to simulate reporting error
    numZeros = sum(1-isEmpN0)               # how many companies are truly zero in this state
    numGZero = sum(isEmpN0)                 # how many are truly nonzero
    # False positives: ~5% of true-zeros become reported nonzero
    isEmpN0E[which(isEmpN0==0)] = rbinom(numZeros, 1, 0.05)
    # False negatives: ~2% of true-nonzeros become reported zero (keep 98% as 1)
    isEmpN0E[which(isEmpN0==1)] = rbinom(numGZero, 1, 0.98)
    
    # whichMix: 90% of companies get small noise (5%), 10% get larger noise (15%)
    whichMix = rbinom((allRecA+numKnown)/2,1, 0.9)
    usedGrpNum = as.numeric(names(totalNumEmp))  # group ids that actually appear (tapply names)
    perGroup[1,usedGrpNum] = totalNumEmp         # company totals into row 1
    perGroup[2,usedGrpNum] = isEmpN0E            # noisy zero/nonzero flags into row 2
    
    # If flag is 0 → movedTot is 0; if 1 → total + ceiling(noisy bump).
    # rnorm(n, mean, sd): normal noise; ceiling() rounds up to whole employees.
    # Noise scale = mix of 5% or 15% of (total+1), depending on whichMix.
    movedTot = perGroup[2,]*(perGroup[1,] + ceiling(rnorm(length(perGroup[1,]), 
                                                                             1, (whichMix*0.05+(1-whichMix)*0.15)*(perGroup[1,]+1))))
    
    # Broadcast company-level noisy total back onto every establishment in that company
    FileA[,jj] = movedTot[sameGroup]

}

# Column 52 = row sum of the 50 (possibly noisy) state columns = enterprise total on A
FileA[,52] = apply(FileA[,2:51],1,sum) # (updating total after the synthetic errors)
  
# Binary presence/absence matrices for likelihood of state patterns later.
# +(condition) coerces TRUE/FALSE to 1/0.
FileAIsZero = +(FileA[,2:51] == 0)       # 1 where A reports zero in that state
FileAIsNZero = +(!(FileA[,2:51] == 0))   # 1 where A reports nonzero
FileBIsZero = +(FileB[,2:51] == 0)
FileBIsNZero = +(!(FileB[,2:51] == 0))

# Per-company (enterprise, group) total employment on A: one unique value per group label.
# tapply(..., unique) because every establishment in a group was given the same company total.
totalEmpA = tapply(FileA$numEmpTot, sameGroup, unique) # employees per group/company

# Helper: for one enterprise of group idx (entNum), sum B employment linked to that enterprise's establishments.
# vectEmp = employment vector (e.g. FileB$numEmpTot); permutUse = current A→B matching.
sumTotalLinked = function(entNum, vectEmp, groupIndex, permutUse)
{
  whichEstab = which(groupIndex == entNum)  # A-row indices belonging to this enterprise
  # permutUse[whichEstab] gets B rows matching the A-rows of this enterprise
  # vectEmp gets their employment counts and sum sums them up.
  # to get: sum of employees linked to rows in B associated with a given enterprise entNum
  return(sum(vectEmp[permutUse[whichEstab]]))  # sum B totals at the matched B indices
}

# Build enterprise-level state zero/nonzero patterns from A (one row per unique group).
# Used later to compare against patterns implied by the current B links.
empInStateZero = NULL
empInStateNZero = NULL
for(i in unique(sameGroup))
{
  entVal = which(sameGroup == i)[1]  # any one establishment in the enterprise (patterns match within group)
  empInStateZero = rbind(empInStateZero,FileAIsZero[entVal,])    # rbind: stack rows
  empInStateNZero = rbind(empInStateNZero,FileAIsNZero[entVal,])
}
# 100 columns: first 50 = zero flags, next 50 = nonzero flags (for agreement scoring)
empInStateAll = cbind(empInStateZero,empInStateNZero)
# this is essentially a row-reordered cbind(FileAIsZero, FileAIsNZero) to have first 50 be all zero flags
# + for groups rather than establishments (deduplication of same-groups)

# For one enterprise, it looks up which B-file establishments are currently matched (via permutUse) 
# to that enterprise's A-rows and OR's their zero/nonzero flags together to produce the enterprise's 
# implied 50-state zero/nonzero pattern under the current matching.

# Given an enterprise id entNum and a matching permutUse, report which of the 50 states
# the enterprise's currently-linked B-establishments have nonzero (vs. zero) employment in
empInStateLinked = function(entNum, matEmpZero, matEmpNZero, groupIndex, permutUse)
{
  # entNum: enterprise idx, matEmpZero: fileXIsZero - establishment level matrix of zero flags,
  # .., groupIndex
  entVal = which(groupIndex == entNum)
  indexEmp = permutUse[entVal]           # B indices currently linked to this enterprise's A rows
  indexEmp = indexEmp[!is.na(indexEmp)]  # drop unmatched slots
  if(length(indexEmp) == 0) {
    return(c(rep(0, 50), rep(0, 50)))    # no links → all-zero pattern (50 zero + 50 nonzero slots)
  }
  nzeroEmpEstB = matEmpNZero[indexEmp, , drop = FALSE]  # drop=FALSE keeps a 1-row matrix as a matrix
  
  # OrOnVec defined below: 1 if any establishment in the stack is nonzero for that state
  overallEmpNZeroE = as.numeric(apply(nzeroEmpEstB, 2, OrOnVec))
  overallEmpZeroE = 1 - overallEmpNZeroE
  
  return(c(overallEmpZeroE, overallEmpNZeroE))  # length-100 vector aligned with empInStateAll
}

# Outer MCMC length. MhSteps is leftover from checkAlgo's pairwise swap updates;
# this script does not use it (it Gibbs-samples each A row's B partner instead).
numMCMC = 4000
MhSteps = 300

# In checkAlgo: a random shuffle of all B indices, then order() to invert for A.
# Here: start from random unknown matches; known links stay fixed at planted B indices.
# c(...): concatenate the random unknown-block matches with the known-block B indices.
permutStart = c(sample(1:allRecB, allRecA, replace = FALSE),
                (allRecB + 1):(allRecB + numKnown))

# Store match history. Unlike checkAlgo (only allRecA rows in permutA), both matrices
# include all A rows (allRecA + numKnown) / all B rows (allRecB + numKnown).
# permutA[i,k] = B-index for A-row i at MCMC step k
# permutB[j,k] = A-row for B j (NA if unmatched)
permutA = matrix(NA, allRecA+numKnown, numMCMC)  # NA = null; rows × MCMC columns
permutB = matrix(NA, allRecB+numKnown, numMCMC)

# Column 1: write the starting matches directly (no order() step like checkAlgo).
permutA[,1] = permutStart
# Invert: at each B index named in permutStart, store which A-row points there
permutB[permutStart,1] = c(1:(allRecA+numKnown))
# truth start (for debugging only) — uncomment to initialize at the correct links:
# permutStart = c(whicInA,(allRecB+1):(allRecB+numKnown))
# permutA[,1] = permutStart
# permutB[permutStart,1] = c(1:(allRecA+numKnown))
  
# Vectors (length numMCMC+1) to store a parameter value at every MCMC step; index 1 is the start.
# Name-similarity beta mean / precision, plus exact-match probability (checkAlgo has no probE).
lmu = rep(1, numMCMC+1)     # rep(value, n): repeat value n times; beta mean for name similarity
lsig = rep(1, numMCMC+1)    # beta precision (phi)
sigma = rep(1, numMCMC+1)   # leftover scale from checkAlgo employment-balance idea (init only below)
probE = rep(1, numMCMC+1)   # P(exact-name flag = 1) for EqualMat Bernoulli likelihood

# Parameters for how log enterprise totals differ between A and linked B
muTotEmp = rep(1, numMCMC+1)    # mean of log(A total) - log(linked B total)
sigTotEmp = rep(1, numMCMC+1)   # sd of that difference

# Per-state agreement probabilities: P(A and linked-B agree on zero / on nonzero) for each of 50 states.
# Start away from 0 so dbinom(..., p=0) does not make agreement impossible at step 1.
pProbMatEmpZero = matrix(0.7, numMCMC+1, 50)    # rows = MCMC step, cols = state
pProbMatEmpNZero = matrix(0.7, numMCMC+1, 50)

# Starting values for name model: fit beta regression on planted known-link similarities only
# (checkAlgo hard-codes lmu[1]/lsig[1] instead of fitting first).
# cbind(row, col) builds index pairs; distMatrix[cbind(...)] reads those cells as a vector.
distVec = distMatrix[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
distVec = data.frame(distVec)  # stan_betareg expects a data frame
distVec2 = EqualMat[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
distVec2 = data.frame(distVec2)

prior_int = normal(location = 1.3, scale = 0.5)  # prior on beta-regression intercept
prior_phi = normal(location = 4.7, scale = 0.5)  # prior on beta-regression precision

# Fit beta model on known-link similarities; take MCMC draw 500 as the starting lmu / lsig
betaReg = stan_betareg(distVec~1,data = distVec, link = "logit", chains = 1, iter = 1000,
                       prior_intercept = prior_int, prior_phi = prior_phi)
val = as.matrix(betaReg)[500,]  # as.matrix() pulls posterior draws; one row = one draw
lmu[1] = 1/(1+exp(-val[1]))     # logit link: convert intercept back to a (0,1) mean
lsig[1] = val[2]
# rbeta(1, a, b): one Beta(a,b) draw. Here a/b updated by counts of exact vs non-exact known pairs.
probE[1] = rbeta(1,1+sum(distVec2),1+sum(1-distVec2))

# Hard-coded alternatives (not used):
#lmu[1] = 0.81
#lsig[1] = 4.3
#probE[1] = 0.2

#lmu[1] = mean((distMatrix[cbind(permutStart[which(permutStart <= allRecA)],which(permutStart <= allRecA))]))

# Starting sigma: how far company employment totals in A diverge from summed B employment per group.
# Same sd() idea as checkAlgo, but uses enterprise totals (numEmpTot), not numEmpPerGroup.
numEmpLink = tapply(FileB$numEmpTot[permutA[,1]], sameGroup, sum)
totalNumEmp = tapply(FileA$numEmpTot, sameGroup, unique)
sigma = sd(totalNumEmp-numEmpLink)  # sd() = standard deviation of residuals

# Logical OR across establishments for one state column: 1 if any is nonzero.
OrOnVec = function(xx)
{
  return(as.numeric(sum(xx) > 0))
}

# Outer MCMC loop setup. samp2 / vec are leftover from checkAlgo's swap MH (unused here).
samp2 = c(0,0)     # c() builds a vector; was for two B-row indices in a swap
vec= 1:allRecB     # shorthand for the sequence 1, 2, ..., allRecB

# Normal-Inverse-Gamma style prior hyperparameters for (muTotEmp, sigTotEmp)
n_0 = 2
v_0 = n_0 - 1
m_0 = 0
s2_0 = 100

# Helper: Beta posterior draw for one state's agreement probability.
# vecAgree: 0/1 vector of whether A and linked-B agreed on that state pattern across enterprises.
# alpha0/beta0: prior pseudo-counts; rbeta updates them with observed agrees / disagrees.
sampBetaForState = function(vecAgree, alpha0, beta0)
{
  return(rbeta(1, alpha0 + sum(vecAgree), beta0 + sum(1 - vecAgree)))
}

# Outer MCMC loop: skip i=1 (already initialized); each i updates matches then refits parameters.
# In checkAlgo: Metropolis-Hastings swaps of two B owners, MhSteps times per outer step.
# Here: each unknown A row is updated in turn by sampling a B partner with probability
# based on name score, exact-match flag, total employment, and state patterns (Gibbs-style).
for(i in 2:numMCMC)
{
  currPermA = permutA[,i-1]  # [,col] extracts one column = previous A->B matching
  currPermB = permutB[,i-1]  # previous B->A matching
  
  # performing sampling from multinomials using Gibbs (replaces the old MH swap block)
  
  # Seed column i with the previous matching; known-link rows stay fixed, unknowns overwritten below
  permutA[, i] = currPermA
  permutB[, i] = currPermB

  # Loop over unknown A rows only (1..allRecA). Known rows allRecA+1 .. allRecA+numKnown stay put.
  for(j in 1:allRecA) 
  {
    # B candidates not currently matched to another A row (one-to-one matching constraint)
    occupied = currPermA[-j]              # [-j] drops A-row j's current partner from the list
    occupied = occupied[!is.na(occupied)] # drop NAs (unmatched slots)
    # %in%: membership test; !(...) keeps B indices that are free
    recBuse = (1:allRecB)[!(1:allRecB %in% occupied)]

    # --- Score every free B candidate for A-row j (log space), then sample one ---
    # Name similarity: dbeta(x, shape1, shape2, log=TRUE) = log Beta density
    # Shapes from lmu (mean) and lsig (precision): mean = shape1 / (shape1 + shape2)
    distVal = dbeta(distMatrix[j,recBuse], lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    # Exact-match flag: dbinom(x, size=1, p, log=TRUE) = log Bernoulli(p) density
    distVal2 = dbinom(EqualMat[j,recBuse], 1, probE[i-1], log = TRUE)

    # Enterprise total employment term: other establishments already linked in j's company,
    # plus each candidate B's total, vs A's company total.
    estInEnterprise = which(sameGroup == sameGroup[j])           # all A-rows in j's company
    estInEnterprise = estInEnterprise[estInEnterprise != j]     # exclude j itself
    indexEmp = currPermA[estInEnterprise]
    indexEmp = indexEmp[!is.na(indexEmp)]
    # totEmpLink: vector over candidates — sum of sibling B totals + this candidate's total
    totEmpLink = sum(FileB$numEmpTot[indexEmp]) + FileB$numEmpTot[recBuse]
    aEnt = totalEmpA[as.character(sameGroup[j])]  # A's enterprise total (names are group labels)
    # log difference; pmax(..., 1e-8) avoids log(0)
    numEmpUse = log(aEnt) - log(pmax(totEmpLink, 1e-8))
    denseTotEmp = dnorm(numEmpUse, muTotEmp[i-1], sigTotEmp[i-1], log = TRUE)  # dnorm: normal density
    distVal = distVal + distVal2 + denseTotEmp

    # State-pattern term: OR of sibling B nonzero flags, then OR in each candidate; compare to A's flags.
    if (length(indexEmp) == 0) {
      overallEmpNZeroE = rep(0, 50)  # no siblings linked yet → all-zero baseline
    } else {
      # apply(..., 2, OrOnVec): for each state column, OR across sibling establishments
      overallEmpNZeroE = as.numeric(apply(FileBIsNZero[indexEmp, , drop = FALSE], 2, OrOnVec))
    }
    nzeroEmpEstBProp = FileBIsNZero[recBuse, , drop = FALSE]  # candidates × 50 states
    # sweep(mat, 2, vec, pmax): per column, pmax(mat[,s], vec[s]) — OR candidate into sibling pattern
    overallEmpNZeroP = sweep(nzeroEmpEstBProp, 2, overallEmpNZeroE, pmax)
    overallEmpZeroP = 1 - overallEmpNZeroP
    aZero = as.numeric(FileAIsZero[j, ])
    aNZero = as.numeric(FileAIsNZero[j, ])
    # sweep(..., "=="): TRUE where proposed enterprise pattern matches A's zero/nonzero flag
    compEmpZeroP = sweep(overallEmpZeroP, 2, aZero, "==")
    compEmpNZeroP = sweep(overallEmpNZeroP, 2, aNZero, "==")
    # dbinom on agreement (TRUE→1): log likelihood under current per-state agreement probs.
    # col(compEmpZeroP) gives the state index for each cell so p can vary by column.
    likePerStateZero = matrix(
      dbinom(as.vector(compEmpZeroP + 0), size = 1,
             p = pProbMatEmpZero[i - 1, col(compEmpZeroP)], log = TRUE),
      nrow = nrow(compEmpZeroP))
    likePerStateNZero = matrix(
      dbinom(as.vector(compEmpNZeroP + 0), size = 1,
             p = pProbMatEmpNZero[i - 1, col(compEmpNZeroP)], log = TRUE),
      nrow = nrow(compEmpNZeroP))
    denseEmpZero = rowSums(likePerStateZero)    # sum loglik over 50 states (zero channel)
    denseNEmpZero = rowSums(likePerStateNZero)  # sum loglik over 50 states (nonzero channel)
    distVal = distVal + denseEmpZero + denseNEmpZero

    # Numerically stable softmax: subtract max before exp so probs don't underflow/overflow
    maxVal = max(distVal)
    # sample(..., prob=...): draw one B index with probability proportional to exp(log score)
    newB = sample(recBuse,1,replace = FALSE,prob=exp(distVal-maxVal))
    oldB = currPermA[j]
    if(!is.na(oldB)) {
      currPermB[oldB] = NA  # free the old B slot in the inverse map
    }
    currPermA[j] = newB
    currPermB[newB] = j
    permutA[j,i] = newB   # write into the chain for this outer iteration
    permutB[newB,i] = j
    
    # --- Dead code below: leftover MH swap likelihood from checkAlgo / older BEA drafts ---    
    #upper = dbeta((distMatrix[propPerB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE) +
    #  dbeta((distMatrix[propPerB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    #lower = dnorm(log(distMatrix[currPermB[samp2[2]],samp2[2]]), lmu[i-1], lsig[i-1], log = TRUE) +
    #        dnorm(log(distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1], lsig[i-1], log = TRUE)
    #lower = dbeta((distMatrix[currPermB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE) +
    #  dbeta((distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    # if(dataForUseA$bea_id[propPerB[samp2[1]]] != dataForUseA$bea_id[propPerB[samp2[2]]]) { ... }
    
  }
  
  # --- Parameter updates given the new matching (Gibbs-style) ---
  # Name-similarity scores for every matched pair (known rows already in permutA; do not append again)
  distVec = distMatrix[cbind(1:(allRecA+numKnown), permutA[,i])]
  distVec = data.frame(distVec)
  distVec2 = EqualMat[cbind(1:(allRecA+numKnown), permutA[,i])]
  distVec2 = data.frame(distVec2)
  #prior_int = normal(location = 1.3, scale = 0.5)
  #prior_phi = normal(location = 4.7, scale = 0.5)
  
  # Refit beta model on current similarities; take MCMC draw 500 as the new lmu and lsig
  betaReg = stan_betareg(distVec~1,data = distVec, link = "logit", chains = 1, iter = 1000,
                         prior_intercept = prior_int, prior_phi = prior_phi)
  val = as.matrix(betaReg)[500,]
  lmu[i] = 1/(1+exp(-val[1]))    # logit link: convert intercept back to a (0,1) mean
  lsig[i] = val[2]
  # Exact-match probability: Beta posterior with counts of exact vs non-exact under current matching
  probE[i] = rbeta(1,1+sum(distVec2),1+sum(1-distVec2))
  
  # Enterprise total-employment parameters: log(A) - log(linked B) residuals across groups
  groupIds = sort(unique(sameGroup))
  # sapply(ids, fun, ...): call fun once per id; here sumTotalLinked for each enterprise
  totEmpLinkedB = sapply(groupIds, sumTotalLinked, FileB$numEmpTot, sameGroup, permutA[,i])
  totalEmpAUse = totalEmpA[as.character(groupIds)]
  mTotalDiff = mean(log(totalEmpAUse) - log(totEmpLinkedB))
  vTotalDiff = var(log(totalEmpAUse) - log(totEmpLinkedB))
  
  # Posterior NIG update for (muTotEmp, sigTotEmp) given the prior (n_0, v_0, m_0, s2_0)
  nTotEmp = length(groupIds)
  n_n = n_0 + nTotEmp
  m_n = (nTotEmp*mTotalDiff + n_0*m_0)/n_n
  v_n = v_0 + nTotEmp
  s2_n = ((nTotEmp-1)*vTotalDiff + v_0*s2_0 + n_0*nTotEmp*(m_0 - mTotalDiff)^2/n_n)/v_n
  
  # Draw precision via gamma, convert to sd; then draw mean given that sd
  sigTotEmp[i] = 1/sqrt(rgamma(1, shape = v_n/2, rate=s2_n*v_n/2))
  muTotEmp[i] = rnorm(1, mean=m_n, sd=sigTotEmp[i]/(sqrt(n_n)))
  
  # State-pattern agreement: for each enterprise, compare linked-B OR-pattern to A's pattern
  empLinkedInState = sapply(unique(sameGroup), empInStateLinked,
                            FileBIsZero, FileBIsNZero, sameGroup, permutA[,i])
  # sapply returns 100 x nGroups; align with empInStateAll (nGroups x 100) via t()
  totMatrix = t(empLinkedInState) == empInStateAll  # TRUE where A and linked-B agree
  
  # One Beta draw per state-channel column (50 zero + 50 nonzero)
  betaEmpPerState = apply(totMatrix, 2, sampBetaForState, alpha0 = 0.7, beta0 = 0.3)
  pProbMatEmpZero[i,] = betaEmpPerState[1:50]
  pProbMatEmpNZero[i,] = betaEmpPerState[51:100]
  
  # Fixed-hyperparameter / old sigma Gibbs alternatives (not used):
  #lmu[i] = 1/(1+exp(-1.3))
  #lsig[i]= 4.7
  #mm = mean(log(distMatrix[cbind(1:allRecA,permutA[,i])]))
  #mm = 1.5
  #S = sum((log(distMatrix[cbind(1:allRecA,permutA[,i])]) - mm)^2)
  #lsig[i] = S/rchisq(1, allRecA - 1)
  #lsig[i] = 0.5
  #lmu[i] = rnorm(1, mean = mm, sd = sqrt(lsig)/sqrt(allRecA))
  
  # In checkAlgo: sigma is Gibbs-updated each iteration from squared employment residuals.
  # Here that update is disabled; muTotEmp / sigTotEmp / state probs are used instead.
  # numEmpLink = tapply(dataForUseB$emp_m[c(permutA[,1], (allRecB+1):(allRecB+numKnownB))],
  #                     dataForUseA$bea_id, sum)
  # valPos = log(totalNumEmpA-numEmpLink+50000)
  # sigma[i] = numGroupsA * mean(valPos^2) / rchisq(1,df=numGroupsA)
  # mu[i] = rnorm(1,mean(valPos), sqrt(sigma[i])/numGroupsA))
  
}


# Helper: most common value in a vector (discrete "posterior mode" over MCMC columns).
Mode <- function(x) {
  ux <- unique(x)                        # unique(): drop duplicates, keep one of each value
  ux[which.max(tabulate(match(x, ux)))]  # tabulate counts occurrences; which.max picks the mode
}

# For each A-row, mode of its matched B index over the second half of the chain (burn-in discarded)
# apply(matrix, margin, fun): margin 1 = row-wise
bestMatch = apply(permutA[,(numMCMC/2):numMCMC],1,Mode)
# Ground-truth B indices for the first allRecA rows — print side by side with estimates
whicInA
bestMatch

# Plot kernel density of name similarity: black = estimated matches, red = true matches
# density(): smooth distribution for plotting; lines(): overlay a second curve
plot(density( distMatrix[cbind(1:allRecA,bestMatch[1:allRecA])]))
lines(density( distMatrix[cbind(1:allRecA,whicInA)]),col="red")

# Inspect similarity scores under posterior-mode matching vs true matching (prints in console)
distMatrix[cbind(1:allRecA,bestMatch[1:allRecA])]
distMatrix[cbind(1:allRecA,whicInA)]

# Beta regression on similarities for planted known-link rows only (diagonal of the known block)
check = distMatrix[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
check=data.frame(check)
betaRegC = stan_betareg(check~1,data = check, link = "logit", chains = 1, iter = 1000,
                       prior_intercept = prior_int, prior_phi = prior_phi)
summary(betaRegC)  # summary(): print fitted coefficient estimates

# Same model, but using true matches for the first allRecA rows + planted tail for the rest
check = distMatrix[cbind(1:(allRecA+numKnown),c(whicInA,(allRecB+1):(allRecB+numKnown)))]
check=data.frame(check)
betaRegC = stan_betareg(check~1,data = check, link = "logit", chains = 1, iter = 1000,
                        prior_intercept = prior_int, prior_phi = prior_phi)
summary(betaRegC)

# ---------------------------------------------------------------------------
# ADDED: match evaluation summaries + persist run artifacts under
# checkAlgoMult_runs/run_NNN/ (no change to the original objects/plots above).
# ---------------------------------------------------------------------------
# Mode redefined here so this block is self-contained if run separately after the chain.
Mode <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}
# Truncate to unknown rows only (permutA also holds known-link rows)
bestMatch = bestMatch[1:allRecA]

postCols = (numMCMC / 2):numMCMC  # columns kept after burn-in
matchCorrect = (bestMatch == whicInA)  # TRUE/FALSE per unknown A-row
matchAccuracy = mean(matchCorrect)    # fraction correct (TRUE counts as 1)
# Posterior probability that the chain visited the true B for each A-row
postProbTrue = sapply(1:allRecA, function(i) mean(permutA[i, postCols] == whicInA[i]))
# Rank of the true B among name similarities (1 = best); rank(-sims) ranks high similarity first
trueNameRank = sapply(1:allRecA, function(i) {
  sims = distMatrix[i, 1:allRecB]
  rank(-sims, ties.method = "min")[whicInA[i]]
})
simBest = distMatrix[cbind(1:allRecA, bestMatch)]
simTrue = distMatrix[cbind(1:allRecA, whicInA)]

# Pack scalar + per-row metrics into a named list for console print and RDS save
summaryStats = list(
  runLabel = runLabel,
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
    trueB = whicInA,
    bestMatch = bestMatch,
    correct = matchCorrect,
    postProbTrue = postProbTrue,
    trueNameRank = trueNameRank,
    simBestMatch = simBest,
    simTrueMatch = simTrue
  )
)
cat("\n=== Match evaluation (added) ===\n")
cat(sprintf("Run label: %s\n", runLabel))  # cat(): print strings to console
cat(sprintf("Mode match accuracy: %d / %d (%.1f%%)\n",
            summaryStats$nCorrect, allRecA, 100 * matchAccuracy))
cat(sprintf("Mean posterior P(true match): %.3f\n", summaryStats$meanPostProbTrue))
cat(sprintf("Median name-similarity rank of true B (1=best): %.1f\n",
            summaryStats$medianTrueNameRank))
cat(sprintf("Mean name similarity: bestMatch=%.3f, true=%.3f\n",
            summaryStats$meanSimBestMatch, summaryStats$meanSimTrueMatch))
print(summaryStats$perRow)

# Auto-incrementing run folder: checkAlgoMult_runs/run_001, run_002, ...
runsRoot = "checkAlgoMult_runs"
if (!dir.exists(runsRoot)) {
  dir.create(runsRoot)
}
existingRuns = list.dirs(runsRoot, full.names = FALSE, recursive = FALSE)
runNums = suppressWarnings(as.integer(sub("^run_", "", existingRuns)))  # strip "run_" prefix → int
runNums = runNums[!is.na(runNums)]
nextRun = if (length(runNums) == 0) 1L else max(runNums) + 1L  # 1L = integer 1
runDir = file.path(runsRoot, sprintf("run_%03d", nextRun))  # zero-padded folder name
# Collision-safe: a run in parallel may have claimed this number since the scan above.
while (!dir.create(runDir, showWarnings = FALSE)) {
  nextRun = nextRun + 1L
  runDir = file.path(runsRoot, sprintf("run_%03d", nextRun))
}

# check currently holds the true-match similarities from the last betaRegC block above
checkTrue = check$check
checkKnown = distMatrix[cbind((allRecA + 1):(allRecA + numKnown),
                              (allRecB + 1):(allRecB + numKnown))]

# Bundle everything needed to recompute stats later without re-running MCMC
rawData = list(
  config = list(
    runLabel = runLabel,
    allRecA = allRecA,
    allRecB = allRecB,
    numKnown = numKnown,
    numMCMC = numMCMC,
    MhSteps = MhSteps,
    lmuStart = lmu[1],
    lsigStart = lsig[1],
    probEStart = probE[1],
    muTotEmpStart = muTotEmp[1],
    sigTotEmpStart = sigTotEmp[1]
  ),
  FileA = FileA,
  FileB = FileB,
  whicInA = whicInA,
  sameGroup = sameGroup,
  numEmpTot = numEmpTot,
  distMatrix = distMatrix,
  EqualMat = EqualMat,
  permutA = permutA,
  permutB = permutB,
  lmu = lmu,
  lsig = lsig,
  sigma = sigma,
  probE = probE,
  muTotEmp = muTotEmp,
  sigTotEmp = sigTotEmp,
  pProbMatEmpZero = pProbMatEmpZero,
  pProbMatEmpNZero = pProbMatEmpNZero,
  postCols = postCols,
  bestMatch = bestMatch,
  simBest = simBest,
  simTrue = simTrue,
  checkKnown = checkKnown,
  checkTrue = checkTrue,
  prior_int = prior_int,
  prior_phi = prior_phi
)

saveRDS(rawData, file.path(runDir, "raw.rds"))          # saveRDS(): serialize R object to disk
saveRDS(summaryStats, file.path(runDir, "summary.rds"))

densityTitle = sprintf("checkAlgoMult run_%03d: name similarity (black=bestMatch, red=true)",
                       nextRun)
# png(...); plot...; dev.off(): write plot to a PNG file instead of the screen
png(file.path(runDir, "density_best_vs_true.png"), width = 800, height = 600)
plot(density(simBest), main = densityTitle, sub = runLabel)
lines(density(simTrue), col = "red")
dev.off()

# Convenience copy at repo root (overwritten each run)
png("checkAlgoMultResults_origdata.png", width = 800, height = 600)
plot(density(simBest), main = densityTitle, sub = runLabel)
lines(density(simTrue), col = "red")
dev.off()

# Plain-text summary: capture.output(print(...)) turns printed table into character lines
summaryLines = c(
  sprintf("run: %03d", nextRun),
  sprintf("label: %s", runLabel),
  sprintf("timestamp: %s", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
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
writeLines(runLabel, file.path(runDir, "label.txt"))
writeLines(summaryLines, file.path(runDir, "summary.txt"))
write.csv(summaryStats$perRow, file.path(runDir, "per_row.csv"), row.names = FALSE)

cat(sprintf("\nSaved run artifacts to %s\n", runDir))
cat("  label.txt        \u2014 free-text description of this run's configuration\n")
cat("  raw.rds          — full inputs/chains for post-hoc stats without re-running MCMC\n")
cat("  summary.rds/txt  — match evaluation summaries\n")
cat("  per_row.csv      — per-establishment accuracy table\n")
cat("  density_best_vs_true.png\n")
cat("  checkAlgoMultResults_origdata.png (repo root convenience copy)\n")
