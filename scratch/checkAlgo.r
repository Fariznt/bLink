# One-to-one record linkage on simulated data: build files A and B, match with MCMC, compare to truth.
#
# File A (FDI): smaller survey file — records to link; names get typo noise; employment by group.
# File B (QCEW): larger employer universe — candidate matches (rows 1:allRecB) plus an extra
#   tail of numKnown rows for known true links into A.
# Gov Orgs ONS.csv provides institution name strings only (not real FDI/QCEW microdata).

library(stringdist)   # optional string distances (commented alternative below)
library(levitate)     # lev_token_set_ratio: fuzzy name score in [0, 1] for each A–B pair
library(rstanarm)     # stan_betareg: fit beta model to matched-pair similarity scores

print("code started")

# reading the file (name pool for simulation)
namesFile = read.csv("Gov Orgs ONS.csv", header = TRUE)

print("file read")

# number of records in file A (FDI)
allRecA = 40
# number of records in B (QCEW candidate pool size)
allRecB = 1000
# number of records that are known to be links; helps ground the sampling / priors
numKnown = 200
# number of employees in each EIN (one synthetic count per B row)
numEmp = round(rgamma(allRecB + numKnown, 100, 1.5))

# selecting the names for file QCEW (File B)
randSelectB = sample(namesFile$Institutions, allRecB + numKnown, replace = FALSE)
FileB = cbind(randSelectB, numEmp)

# selecting which would be in FDI (File A): allRecA from pool + numKnown known-link rows from tail
whicInA = sample(1:allRecB, allRecA, replace = FALSE)
FileA = FileB[c(whicInA, (allRecB + 1):(allRecB + numKnown)), ]

# creating the datasets
FileA = data.frame(FileA)
FileB = data.frame(FileB)
FileB$numEmp = as.numeric(FileB$numEmp)

print("reached before loop")

# inserting error into string name character by character (FDI reporting noise)
for (i in 1:(allRecA + numKnown)) {
  newName = FileA[i, 1]
  whichToDo = sample(1:3, nchar(newName), prob = c(0.9, 0.05, 0.05), replace = TRUE)
  for (j in which(whichToDo == 2)) {
    substr(newName, j, j) = sample(letters, 1, replace = TRUE)
  }
  for (j in sort(which(whichToDo == 3), decreasing = FALSE)) {
    newName = paste(substr(newName, 1, j - 1), substr(newName, j + 1, nchar(newName)), sep = "")
  }
  FileA[i, 1] = newName
}

print("first loop completed")

# calculating distance matrix (rows = A/FDI names, cols = B/QCEW names)
# distMatrix = outer(FileA[,1], FileB[,1], stringdist, method="lv")
distMatrix = outer(FileA[, 1], FileB[, 1], lev_token_set_ratio)
distMatrix[which(distMatrix == 1)] = 0.9999
distMatrix[which(distMatrix == 0)] = 0.0001

# creating companies in FDI that have multiple EINs to calculate employment
# (several A rows share sameGroup; FileA$numEmpPerGroup is the FDI-side group total)
numGroups = (allRecA + numKnown) / 2
sameGroup = sample(1:numGroups, allRecA + numKnown, replace = TRUE)
numGroups = length(unique(sameGroup))
totalNumEmp = tapply(as.numeric(FileA[, 2]), sameGroup, sum)
perGroup = matrix(0, 1, (allRecA + numKnown) / 2)
perGroup[1, as.numeric(names(totalNumEmp))] = totalNumEmp
FileA$numEmpPerGroup = perGroup[1, sameGroup]

# number of MCMC iterations
numMCMC = 4000
MhSteps = 300

# starting from random permutation
permutStart = sample(1:allRecB, allRecB, replace = FALSE)

# saving the permutation as A-to-B (permutA) and B-to-A (permutB)
permutA = matrix(NA, allRecA, numMCMC)
permutB = matrix(NA, allRecB, numMCMC)

permutA[, 1] = order(permutStart)[1:allRecA]
permutB[, 1] = permutStart

# vectors for parameter estimates
lmu = rep(1, numMCMC + 1)
lsig = rep(1, numMCMC + 1)
sigma = rep(1, numMCMC + 1)

lmu[1] = 0.81
lsig[1] = 4.3
# lmu[1] = mean((distMatrix[cbind(permutStart[which(permutStart <= allRecA)],which(permutStart <= allRecA))]))

numEmpLink = tapply(
  FileB$numEmp[c(permutA[, 1], (allRecB + 1):(allRecB + numKnown))],
  sameGroup, sum
)
totalNumEmp = tapply(FileA$numEmpPerGroup, sameGroup, unique)
sigma = sd(totalNumEmp - numEmpLink)

print("reached before MCMC")

# start of MCMC
samp2 = c(0, 0)
vec = 1:allRecB
for (i in 2:numMCMC) {
  print(paste("MCMC iteration", i))
  currPermA = permutA[, i - 1]
  currPermB = permutB[, i - 1]

  # performing quick MH steps; could be updated to sample from multinomials using Gibbs
  for (j in 1:MhSteps) {

    propPerB = currPermB
    propPerA = currPermA

    samp2[1] = sample(currPermA, 1, replace = FALSE)
    samp2[2] = sample(vec[-samp2[1]], 1, replace = FALSE)

    propPerB[c(samp2[1], samp2[2])] = currPermB[c(samp2[2], samp2[1])]

    upper = 0
    lower = 0
    if (currPermB[samp2[1]] <= allRecA && currPermB[samp2[2]] <= allRecA) {
      # both records already have links
      propPerA[currPermB[c(samp2[1], samp2[2])]] = currPermA[currPermB[c(samp2[2], samp2[1])]]

      # upper = dnorm(log(distMatrix[...]), lmu[i-1], lsig[i-1], log = TRUE) + ...
      upper = dbeta(
        (distMatrix[propPerB[samp2[2]], samp2[2]]),
        lmu[i - 1] * lsig[i - 1], (1 - lmu[i - 1]) * lsig[i - 1], log = TRUE
      ) + dbeta(
        (distMatrix[propPerB[samp2[1]], samp2[1]]),
        lmu[i - 1] * lsig[i - 1], (1 - lmu[i - 1]) * lsig[i - 1], log = TRUE
      )

      # lower = dnorm(log(distMatrix[...]), lmu[i-1], lsig[i-1], log = TRUE) + ...
      lower = dbeta(
        (distMatrix[currPermB[samp2[2]], samp2[2]]),
        lmu[i - 1] * lsig[i - 1], (1 - lmu[i - 1]) * lsig[i - 1], log = TRUE
      ) + dbeta(
        (distMatrix[currPermB[samp2[1]], samp2[1]]),
        lmu[i - 1] * lsig[i - 1], (1 - lmu[i - 1]) * lsig[i - 1], log = TRUE
      )
      if (sameGroup[propPerB[samp2[1]]] != sameGroup[propPerB[samp2[2]]]) {
        newGroup1 = sameGroup[propPerB[samp2[1]]]
        sameGroupA1 = which(sameGroup == newGroup1)
        sumInGroup1 = sum(FileB$numEmp[c(
          propPerA[sameGroupA1[sameGroupA1 <= allRecA]],
          allRecB + sameGroupA1[sameGroupA1 > allRecA] - allRecA
        )]) - FileA$numEmpPerGroup[propPerB[samp2[1]]]
        newGroup2 = sameGroup[propPerB[samp2[2]]]
        sameGroupA2 = which(sameGroup == newGroup2)
        sumInGroup2 = sum(FileB$numEmp[c(
          propPerA[sameGroupA2[sameGroupA2 <= allRecA]],
          allRecB + sameGroupA2[sameGroupA2 > allRecA] - allRecA
        )]) - FileA$numEmpPerGroup[propPerB[samp2[2]]]
        upper = upper + dnorm(sumInGroup1, 0, sigma[i - 1], log = TRUE) +
          dnorm(sumInGroup2, 0, sigma[i - 1], log = TRUE)

        newGroup1 = sameGroup[currPermB[samp2[1]]]
        sameGroupA1 = which(sameGroup == newGroup1)
        sumInGroup1 = sum(FileB$numEmp[c(
          currPermA[sameGroupA1[sameGroupA1 <= allRecA]],
          allRecB + sameGroupA1[sameGroupA1 > allRecA] - allRecA
        )]) - FileA$numEmpPerGroup[currPermB[samp2[1]]]
        newGroup2 = sameGroup[currPermB[samp2[2]]]
        sameGroupA2 = which(sameGroup == newGroup2)
        sumInGroup2 = sum(FileB$numEmp[c(
          currPermA[sameGroupA2[sameGroupA2 <= allRecA]],
          allRecB + sameGroupA2[sameGroupA2 > allRecA] - allRecA
        )]) - FileA$numEmpPerGroup[currPermB[samp2[2]]]
        lower = lower + dnorm(sumInGroup1, 0, sigma[i - 1], log = TRUE) +
          dnorm(sumInGroup2, 0, sigma[i - 1], log = TRUE)
      }
    } else {

      # only one record has a link and the other does not
      propPerA[currPermB[samp2[1]]] = samp2[2]

      # upper = dnorm(log(distMatrix[propPerB[samp2[2]],samp2[2]]), ...)
      upper = dbeta(
        (distMatrix[propPerB[samp2[2]], samp2[2]]),
        lmu[i - 1] * lsig[i - 1], (1 - lmu[i - 1]) * lsig[i - 1], log = TRUE
      )

      # lower = dnorm(log(distMatrix[currPermB[samp2[1]],samp2[1]]), ...)
      lower = dbeta(
        (distMatrix[currPermB[samp2[1]], samp2[1]]),
        lmu[i - 1] * lsig[i - 1], (1 - lmu[i - 1]) * lsig[i - 1], log = TRUE
      )

      newGroup = sameGroup[propPerB[samp2[2]]]
      sameGroupA = which(sameGroup == newGroup)
      sumInGroup1 = sum(FileB$numEmp[c(
        propPerA[sameGroupA[sameGroupA <= allRecA]],
        allRecB + sameGroupA[sameGroupA > allRecA] - allRecA
      )]) - FileA$numEmpPerGroup[propPerB[samp2[2]]]
      upper = upper + dnorm(sumInGroup1, 0, sigma[i - 1], log = TRUE)

      newGroup2 = sameGroup[currPermB[samp2[1]]]
      sameGroupA = which(sameGroup == newGroup2)
      sumInGroup1 = sum(FileB$numEmp[c(
        currPermA[sameGroupA[sameGroupA <= allRecA]],
        allRecB + sameGroupA[sameGroupA > allRecA] - allRecA
      )]) - FileA$numEmpPerGroup[currPermB[samp2[1]]]
      lower = lower + dnorm(sumInGroup1, 0, sigma[i - 1], log = TRUE)
    }

    if (log(runif(1)) < upper - lower) {
      if (length(which(propPerB[propPerA] != 1:allRecA)) > 0) {
        gggg
      }
      currPermA = propPerA
      currPermB = propPerB
    }
  }

  permutA[, i] = currPermA
  permutB[, i] = currPermB

  distVec = distMatrix[cbind(
    1:(allRecA + numKnown),
    c(permutA[, i], (allRecB + 1):(allRecB + numKnown))
  )]
  distVec = data.frame(distVec)
  prior_int = normal(location = 1.3, scale = 0.5)
  prior_phi = normal(location = 4.7, scale = 0.5)

  # regression parameter estimates (beta model for match scores under current permutation)
  betaReg = stan_betareg(
    distVec ~ 1, data = distVec, link = "logit", chains = 1, iter = 1000,
    prior_intercept = prior_int, prior_phi = prior_phi
  )
  val = as.matrix(betaReg)[500, ]
  lmu[i] = 1 / (1 + exp(-val[1]))
  lsig[i] = val[2]
  # lmu[i] = 1/(1+exp(-1.3))
  # lsig[i]= 4.7
  # mm = mean(log(distMatrix[cbind(1:allRecA,permutA[,i])]))
  # ...

  # number of employees comparison (update sigma for group employment balance)
  numEmpLink = tapply(
    FileB$numEmp[c(permutA[, 1], (allRecB + 1):(allRecB + numKnown))],
    sameGroup, sum
  )
  sigma[i] = numGroups * mean((totalNumEmp - numEmpLink)^2) / rchisq(1, df = numGroups)
}

print("reached after mcmc ")

Mode <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

# calculating most prominent match for each record
bestMatch = apply(permutA[, (numMCMC / 2):numMCMC], 1, Mode)

# comparing to truth
whicInA
bestMatch

# comparing the distance matrices (inferred links vs true QCEW indices for test A rows)
plot(density(distMatrix[cbind(1:40, bestMatch)]))
lines(density(distMatrix[cbind(1:40, whicInA)]), col = "red")

distMatrix[cbind(1:allRecA, bestMatch)]
distMatrix[cbind(1:allRecA, whicInA)]

# comparing estimates (known links only)
check = distMatrix[cbind((allRecA + 1):(allRecA + numKnown), (allRecB + 1):(allRecB + numKnown))]
check = data.frame(check)
betaRegC = stan_betareg(
  check ~ 1, data = check, link = "logit", chains = 1, iter = 1000,
  prior_intercept = prior_int, prior_phi = prior_phi
)
print("reached before summary")
summary(betaRegC)
print("reached after summary")

# comparing estimates (oracle true matches: test A rows + known links)
check = distMatrix[cbind(1:(allRecA + numKnown), c(whicInA, (allRecB + 1):(allRecB + numKnown)))]
check = data.frame(check)
betaRegC = stan_betareg(
  check ~ 1, data = check, link = "logit", chains = 1, iter = 1000,
  prior_intercept = prior_int, prior_phi = prior_phi
)
summary(betaRegC)
print("reached end")
