rm(list = ls())
library(stringdist)
library(levitate)
library(rstanarm)
library(betareg)

#reading the file
namesFile = read.csv("Gov Orgs ONS.csv", header = TRUE)
namesFile$Institutions = stringr::str_conv(namesFile$Institutions, "UTF-8")

#number of records in file A
#number of records in file A
allRecA = 40
#number of records in B
allRecB = 1000
#number of records that known to be links. Help in grounding the the sampling
numKnown = 200
#number of employess in each EIN
numEmpPerState = matrix(round(rgamma((allRecB+numKnown)*50,100,1.5)),
                        allRecB+numKnown,50)

numEmp0 = matrix(round(rbinom((allRecB+numKnown)*50,1,0.2)),
                        allRecB+numKnown,50)

numEmpPerState = numEmpPerState*numEmp0
numEmpTot = apply(numEmpPerState,1,sum)

#selecting the names for file QCEW
randSelectB = sample(namesFile$Institutions, allRecB + numKnown,replace = FALSE)
FileB = data.frame(randSelectB,numEmpPerState,numEmpTot)
#selecting which would be in FDI
whicInA = sample(1:allRecB,allRecA,replace=FALSE)
FileA = FileB[c(whicInA,(allRecB+1):(allRecB+numKnown)),]


#inserting error to string name charceter by character
for(i in 1:(allRecA+numKnown))
{
  newName = FileA[i,1]
  whichChange = rbinom(1,1,0.8)

  # ORIGINAL polarity (active): whichChange==0 -> mild. With p=0.8 this sends ~80% to harsh.
  # Flip by commenting this block and uncommenting the whichChange==1 block below.
  if(whichChange==0)
  # CORRECTED polarity (commented): whichChange==1 -> mild (~80% mild / ~20% harsh).
  # if(whichChange==1)
  {
    whichToDo = sample(1:3,nchar(newName),prob=c(0.9,0.05,0.05),replace=TRUE)
    for(j in which(whichToDo==2))
    {
      substr(newName, j, j) = sample(letters,1,replace=TRUE)
    }
    
    # ORIGINAL deletion order (active): left-to-right; later indices shift after each delete.
    # Flip by commenting this and uncommenting decreasing=TRUE below.
    for(j in sort(which(whichToDo==3),decreasing=FALSE))
    # CORRECTED: delete right-to-left so indices stay valid.
    # for(j in sort(which(whichToDo==3),decreasing=TRUE))
    {
      newName = paste(substr(newName, 1, j-1), substr(newName, j+1, nchar(newName)),sep="")
    }
  } else{
    whichToDo = sample(1:3,nchar(newName),prob=c((1-2*0.02^(nchar(newName))),0.02^(nchar(newName)),
                                                 0.02^(nchar(newName))),replace=TRUE)
    for(j in which(whichToDo==2))
    {
      substr(newName, j, j) = sample(letters,1,replace=TRUE)
    }
    
    # ORIGINAL deletion order (active): left-to-right; later indices shift after each delete.
    # Flip by commenting this and uncommenting decreasing=TRUE below.
    for(j in sort(which(whichToDo==3),decreasing=FALSE))
    # CORRECTED: delete right-to-left so indices stay valid.
    # for(j in sort(which(whichToDo==3),decreasing=TRUE))
    {
      newName = paste(substr(newName, 1, j-1), substr(newName, j+1, nchar(newName)),sep="")
    }
  }
  FileA[i,1] = newName

}

#calculating distance matrix
#distMatrix = outer(FileA[,1], FileB[,1], stringdist, method="lv")
distMatrix = outer(FileA[,1], FileB[,1], lev_token_set_ratio)
distMatrix[which(distMatrix == 1)] = 0.9999
distMatrix[which(distMatrix == 0)] = 0.0001
EqualMat=distMatrix
EqualMat[which(distMatrix >= 0.9)] = 1
EqualMat[which(distMatrix < 0.9)] = 0

#creating companies in FDI that have multiple EINs to calculate employment
numGroups = (allRecA+numKnown)/2
sameGroup = sample(1:numGroups,allRecA+numKnown, replace = TRUE)
numGroups = length(unique(sameGroup))


for(jj in 2:51)
{
    perGroup = matrix(0,2,(allRecA+numKnown)/2)
    totalNumEmp = tapply(as.numeric(FileA[,jj]), sameGroup, sum)
    isEmpN0 = as.numeric(totalNumEmp > 0)
    isEmpN0E = isEmpN0
    numZeros = sum(1-isEmpN0)
    numGZero = sum(isEmpN0)
    isEmpN0E[which(isEmpN0==0)] = rbinom(numZeros, 1, 0.05)
    isEmpN0E[which(isEmpN0==1)] = rbinom(numGZero, 1, 0.98)
    
    whichMix = rbinom((allRecA+numKnown)/2,1, 0.9)
    usedGrpNum = as.numeric(names(totalNumEmp))
    perGroup[1,usedGrpNum] = totalNumEmp
    perGroup[2,usedGrpNum] = isEmpN0E
    
    movedTot = perGroup[2,]*(perGroup[1,] + ceiling(rnorm(length(perGroup[1,]), 
                                                                             1, (whichMix*0.05+(1-whichMix)*0.15)*(perGroup[1,]+1))))
    
    FileA[,jj] = movedTot[sameGroup]

}

FileA[,52] = apply(FileA[,2:51],1,sum)
  
FileAIsZero = +(FileA[,2:51] == 0)
FileAIsNZero = +(!(FileA[,2:51] == 0))

FileBIsZero = +(FileB[,2:51] == 0)
FileBIsNZero = +(!(FileB[,2:51] == 0))

#total employees in enterprise
totalEmpA = tapply(FileA$numEmpTot, sameGroup, unique)
sumTotalLinked = function(entNum, vectEmp, groupIndex, permutUse)
{
  whichEstab = which(groupIndex == entNum)
  return(sum(vectEmp[permutUse[whichEstab]]))
}

#Employees in each state
empInStateZero = NULL
empInStateNZero = NULL
for(i in unique(sameGroup))
{
  entVal = which(sameGroup == i)[1] 
  empInStateZero = rbind(empInStateZero,FileAIsZero[entVal,])  
  empInStateNZero = rbind(empInStateNZero,FileAIsNZero[entVal,])  
}
empInStateAll = cbind(empInStateZero,empInStateNZero)

empInStateLinked = function(entNum, matEmpZero, matEmpNZero, groupIndex, permutUse)
{
  entVal = which(groupIndex == entNum)
  indexEmp = permutUse[entVal]
  indexEmp = indexEmp[!is.na(indexEmp)]
  if(length(indexEmp) == 0) {
    return(c(rep(0, 50), rep(0, 50)))
  }
  nzeroEmpEstB = matEmpNZero[indexEmp, , drop = FALSE]
  
  overallEmpNZeroE = as.numeric(apply(nzeroEmpEstB, 2, OrOnVec))
  overallEmpZeroE = 1 - overallEmpNZeroE
  
  return(c(overallEmpZeroE, overallEmpNZeroE))
}

#number of MCMC iteratrion
numMCMC = 4000
MhSteps = 300

# starting from random unknown matches; known links stay fixed at planted B indices
permutStart = c(sample(1:allRecB, allRecA, replace = FALSE),
                (allRecB + 1):(allRecB + numKnown))

#saving the permutation in as A to B or B to A
permutA = matrix(NA, allRecA+numKnown, numMCMC)
permutB = matrix(NA, allRecB+numKnown, numMCMC)

permutA[,1] = permutStart
permutB[permutStart,1] = c(1:(allRecA+numKnown))
# truth start (for debugging only):
# permutStart = c(whicInA,(allRecB+1):(allRecB+numKnown))
# permutA[,1] = permutStart
# permutB[permutStart,1] = c(1:(allRecA+numKnown))
  
#vectors for parmaters estimates names
lmu = rep(1, numMCMC+1)
lsig = rep(1, numMCMC+1)
sigma = rep(1, numMCMC+1)
probE = rep(1, numMCMC+1)

#vectors for parmaters estimates overall employment
muTotEmp = rep(1, numMCMC+1)
sigTotEmp = rep(1, numMCMC+1)

#vectors for parmaters estimates state specific employment
# start away from 0 so dbinom(..., p=0) does not make agreement impossible
pProbMatEmpZero = matrix(0.7, numMCMC+1, 50)
pProbMatEmpNZero = matrix(0.7, numMCMC+1, 50)

#starting values
distVec = distMatrix[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
distVec = data.frame(distVec)
distVec2 = EqualMat[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
distVec2 = data.frame(distVec2)

prior_int = normal(location = 1.3, scale = 0.5)

prior_phi = normal(location = 4.7, scale = 0.5)

betaReg = stan_betareg(distVec~1,data = distVec, link = "logit", chains = 1, iter = 1000,
                       prior_intercept = prior_int, prior_phi = prior_phi)
val = as.matrix(betaReg)[500,]
lmu[1] = 1/(1+exp(-val[1]))
lsig[1] = val[2]
probE[1] = rbeta(1,1+sum(distVec2),1+sum(1-distVec2))

#lmu[1] = 0.81
#lsig[1] = 4.3
#probE[1] = 0.2

#lmu[1] = mean((distMatrix[cbind(permutStart[which(permutStart <= allRecA)],which(permutStart <= allRecA))]))

numEmpLink = tapply(FileB$numEmpTot[permutA[,1]], sameGroup, sum)
totalNumEmp = tapply(FileA$numEmpTot, sameGroup, unique)
sigma = sd(totalNumEmp-numEmpLink)

OrOnVec = function(xx)
{
  return(as.numeric(sum(xx) > 0))
}
#start of MCMC
samp2 = c(0,0)
vec= 1:allRecB

#prior for total employment
n_0 = 2
v_0 = n_0 - 1
m_0 = 0
s2_0 = 100

#function to sample beta for each state
sampBetaForState = function(vecAgree, alpha0, beta0)
{
  return(rbeta(1, alpha0 + sum(vecAgree), beta0 + sum(1 - vecAgree)))
}

#start sampling
for(i in 2:numMCMC)
{
  currPermA = permutA[,i-1]
  currPermB = permutB[,i-1]
  
  #performing quick MH steps could be updated to sample from multinomials using Gibbs  
  #performing sampling from multinomials using Gibbs 
  
  # carry forward known (fixed) links; unknown rows updated below
  permutA[, i] = currPermA
  permutB[, i] = currPermB

  for(j in 1:allRecA) 
  {
    # B candidates not currently matched to another A row
    occupied = currPermA[-j]
    occupied = occupied[!is.na(occupied)]
    recBuse = (1:allRecB)[!(1:allRecB %in% occupied)]

    # name + exact-match + enterprise total employment
    distVal = dbeta(distMatrix[j,recBuse], lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    distVal2 = dbinom(EqualMat[j,recBuse], 1, probE[i-1], log = TRUE)
    estInEnterprise = which(sameGroup == sameGroup[j])
    estInEnterprise = estInEnterprise[estInEnterprise != j]
    indexEmp = currPermA[estInEnterprise]
    indexEmp = indexEmp[!is.na(indexEmp)]
    totEmpLink = sum(FileB$numEmpTot[indexEmp]) + FileB$numEmpTot[recBuse]
    aEnt = totalEmpA[as.character(sameGroup[j])]
    numEmpUse = log(aEnt) - log(pmax(totEmpLink, 1e-8))
    denseTotEmp = dnorm(numEmpUse, muTotEmp[i-1], sigTotEmp[i-1], log = TRUE)
    distVal = distVal + distVal2 + denseTotEmp
    if (length(indexEmp) == 0) {
      overallEmpNZeroE = rep(0, 50)
    } else {
      overallEmpNZeroE = as.numeric(apply(FileBIsNZero[indexEmp, , drop = FALSE], 2, OrOnVec))
    }
    nzeroEmpEstBProp = FileBIsNZero[recBuse, , drop = FALSE]
    overallEmpNZeroP = sweep(nzeroEmpEstBProp, 2, overallEmpNZeroE, pmax)
    overallEmpZeroP = 1 - overallEmpNZeroP
    aZero = as.numeric(FileAIsZero[j, ])
    aNZero = as.numeric(FileAIsNZero[j, ])
    compEmpZeroP = sweep(overallEmpZeroP, 2, aZero, "==")
    compEmpNZeroP = sweep(overallEmpNZeroP, 2, aNZero, "==")
    likePerStateZero = matrix(
      dbinom(as.vector(compEmpZeroP + 0), size = 1,
             p = pProbMatEmpZero[i - 1, col(compEmpZeroP)], log = TRUE),
      nrow = nrow(compEmpZeroP))
    likePerStateNZero = matrix(
      dbinom(as.vector(compEmpNZeroP + 0), size = 1,
             p = pProbMatEmpNZero[i - 1, col(compEmpNZeroP)], log = TRUE),
      nrow = nrow(compEmpNZeroP))
    denseEmpZero = rowSums(likePerStateZero)
    denseNEmpZero = rowSums(likePerStateNZero)
    distVal = distVal + denseEmpZero + denseNEmpZero
    maxVal = max(distVal)
    
    newB = sample(recBuse,1,replace = FALSE,prob=exp(distVal-maxVal))
    oldB = currPermA[j]
    if(!is.na(oldB)) {
      currPermB[oldB] = NA
    }
    currPermA[j] = newB
    currPermB[newB] = j
    permutA[j,i] = newB
    permutB[newB,i] = j
    
    #upper = dnorm(log(distMatrix[propPerB[samp2[2]],samp2[2]]), lmu[i-1], lsig[i-1], log = TRUE) +
    
    #        dnorm(log(distMatrix[propPerB[samp2[1]],samp2[1]]), lmu[i-1], lsig[i-1], log = TRUE)
    
    #upper = dbeta((distMatrix[propPerB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE) +
    
    #  dbeta((distMatrix[propPerB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    
    
    
    #lower = dnorm(log(distMatrix[currPermB[samp2[2]],samp2[2]]), lmu[i-1], lsig[i-1], log = TRUE) +
    
    #        dnorm(log(distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1], lsig[i-1], log = TRUE)
    
    #lower = dbeta((distMatrix[currPermB[samp2[2]],samp2[2]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE) +
    
    #  dbeta((distMatrix[currPermB[samp2[1]],samp2[1]]), lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    
    # if(dataForUseA$bea_id[propPerB[samp2[1]]] != dataForUseA$bea_id[propPerB[samp2[2]]])
    
    # {
    
    #   newGroup1 = dataForUseA$bea_id[propPerB[samp2[1]]]
    
    #   sameGroupA1 = which(dataForUseA$bea_id == newGroup1)
    
    #   sumInGroup1 = sum(dataForUseB$emp_m[c(propPerA[sameGroupA1[sameGroupA1 <= allRecA]],
    
    #                                    allRecB+sameGroupA1[sameGroupA1 > allRecA]-allRecA)]) -
    
    #     dataForUseA$emp[propPerB[samp2[1]]]
    
    #   newGroup2 = dataForUseA$bea_id[propPerB[samp2[2]]]
    
    #   sameGroupA2 = which(dataForUseA$bea_id == newGroup2)
    
    #   sumInGroup2 = sum(dataForUseB$emp_m[c(propPerA[sameGroupA2[sameGroupA2 <= allRecA]],
    
    #                                    allRecB+sameGroupA2[sameGroupA2 > allRecA]-allRecA)]) -
    
    #     dataForUseA$emp[propPerB[samp2[2]]]  
    
    #   upper = upper + dnorm(sumInGroup1,mu[i-1],sigma[i-1], log = TRUE) +
    
    #                 dnorm(sumInGroup2,mu[i-1],sigma[i-1], log = TRUE)
    
    #  
    
    #   newGroup1 = dataForUseA$bea_id[currPermB[samp2[1]]]
    
    #   sameGroupA1 = which(dataForUseA$bea_id == newGroup1)
    
    #   sumInGroup1 = sum(dataForUseB$emp_m[c(currPermA[sameGroupA1[sameGroupA1 <= allRecA]],
    
    #                                    allRecB+sameGroupA1[sameGroupA1 > allRecA]-allRecA)]) -
    
    #     dataForUseA$emp[currPermB[samp2[1]]]
    
    #   newGroup2 = dataForUseA$bea_id[currPermB[samp2[2]]]
    
    #   sameGroupA2 = which(dataForUseA$bea_id == newGroup2)
    
    #   sumInGroup2 = sum(dataForUseB$emp_m[c(currPermA[sameGroupA2[sameGroupA2 <= allRecA]],
    
    #                                    allRecB+sameGroupA2[sameGroupA2 > allRecA]-allRecA)]) -
    
    #     dataForUseA$emp[currPermB[samp2[2]]]  
    
    #   lower = lower + dnorm(sumInGroup1,mu[i-1],sigma[i-1], log = TRUE) +
    
    #                         dnorm(sumInGroup2,mu[i-1],sigma[i-1], log = TRUE)
    
    # }
    
  }
  
  # permutA already includes known-link rows; do not append them again
  distVec = distMatrix[cbind(1:(allRecA+numKnown), permutA[,i])]
  distVec = data.frame(distVec)
  distVec2 = EqualMat[cbind(1:(allRecA+numKnown), permutA[,i])]
  distVec2 = data.frame(distVec2)
  #prior_int = normal(location = 1.3, scale = 0.5)
  
  #prior_phi = normal(location = 4.7, scale = 0.5)
  
  #regression paramter estimates
  
  betaReg = stan_betareg(distVec~1,data = distVec, link = "logit", chains = 1, iter = 1000,
                         
                         prior_intercept = prior_int, prior_phi = prior_phi)
  
  val = as.matrix(betaReg)[500,]
  
  lmu[i] = 1/(1+exp(-val[1]))
  
  lsig[i] = val[2]
  
  probE[i] = rbeta(1,1+sum(distVec2),1+sum(1-distVec2))
  
  
  groupIds = sort(unique(sameGroup))
  totEmpLinkedB = sapply(groupIds, sumTotalLinked, FileB$numEmpTot, sameGroup, permutA[,i])
  totalEmpAUse = totalEmpA[as.character(groupIds)]
  mTotalDiff = mean(log(totalEmpAUse) - log(totEmpLinkedB))
  vTotalDiff = var(log(totalEmpAUse) - log(totEmpLinkedB))
  
  nTotEmp = length(groupIds)
  n_n = n_0 + nTotEmp
  m_n = (nTotEmp*mTotalDiff + n_0*m_0)/n_n
  v_n = v_0 + nTotEmp
  s2_n = ((nTotEmp-1)*vTotalDiff + v_0*s2_0 + n_0*nTotEmp*(m_0 - mTotalDiff)^2/n_n)/v_n
  
  sigTotEmp[i] = 1/sqrt(rgamma(1, shape = v_n/2, rate=s2_n*v_n/2))
  muTotEmp[i] = rnorm(1, mean=m_n, sd=sigTotEmp[i]/(sqrt(n_n)))
  
  
  empLinkedInState = sapply(unique(sameGroup), empInStateLinked,
                            FileBIsZero, FileBIsNZero, sameGroup, permutA[,i])
  # sapply returns 100 x nGroups; align with empInStateAll (nGroups x 100)
  totMatrix = t(empLinkedInState) == empInStateAll
  
  betaEmpPerState = apply(totMatrix, 2, sampBetaForState, alpha0 = 0.7, beta0 = 0.3)
  pProbMatEmpZero[i,] = betaEmpPerState[1:50]
  pProbMatEmpNZero[i,] = betaEmpPerState[51:100]
  
  #lmu[i] = 1/(1+exp(-1.3))
  
  #lsig[i]= 4.7
  
  #mm = mean(log(distMatrix[cbind(1:allRecA,permutA[,i])]))
  
  #mm = 1.5
  
  #S = sum((log(distMatrix[cbind(1:allRecA,permutA[,i])]) - mm)^2)
  
  #lsig[i] = S/rchisq(1, allRecA - 1)
  
  #lsig[i] = 0.5
  
  #lmu[i] = rnorm(1, mean = mm, sd = sqrt(lsig)/sqrt(allRecA))
  
  
  
  #number of employees comparison
  
  
  # numEmpLink = tapply(dataForUseB$emp_m[c(permutA[,1], (allRecB+1):(allRecB+numKnownB))],
  
  #                     dataForUseA$bea_id, sum)
  
  #
  
  # valPos = log(totalNumEmpA-numEmpLink+50000)
  
  # sigma[i] = numGroupsA * mean(valPos^2) / rchisq(1,df=numGroupsA)
  
  # mu[i] = rnorm(1,mean(valPos), sqrt(sigma[i]/numGroupsA))
  
} 



Mode <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

#calculating most prominent match for each record
bestMatch = apply(permutA[,(numMCMC/2):numMCMC],1,Mode)
#comparing to truth
whicInA
bestMatch

#comparing the distance matrices (unknown rows only)
plot(density( distMatrix[cbind(1:allRecA,bestMatch[1:allRecA])]))
lines(density( distMatrix[cbind(1:allRecA,whicInA)]),col="red")

distMatrix[cbind(1:allRecA,bestMatch[1:allRecA])]
distMatrix[cbind(1:allRecA,whicInA)]

#comparing estimates
check = distMatrix[cbind((allRecA+1):(allRecA+numKnown),(allRecB+1):(allRecB+numKnown))]
check=data.frame(check)
betaRegC = stan_betareg(check~1,data = check, link = "logit", chains = 1, iter = 1000,
                       prior_intercept = prior_int, prior_phi = prior_phi)
summary(betaRegC)

check = distMatrix[cbind(1:(allRecA+numKnown),c(whicInA,(allRecB+1):(allRecB+numKnown)))]
check=data.frame(check)
betaRegC = stan_betareg(check~1,data = check, link = "logit", chains = 1, iter = 1000,
                        prior_intercept = prior_int, prior_phi = prior_phi)
summary(betaRegC)

# ---------------------------------------------------------------------------
# ADDED: match evaluation summaries + persist run artifacts under
# checkAlgoMult_runs/run_NNN/ (no change to the original objects/plots above).
# ---------------------------------------------------------------------------
Mode <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}
bestMatch = bestMatch[1:allRecA]

postCols = (numMCMC / 2):numMCMC
matchCorrect = (bestMatch == whicInA)
matchAccuracy = mean(matchCorrect)
postProbTrue = sapply(1:allRecA, function(i) mean(permutA[i, postCols] == whicInA[i]))
trueNameRank = sapply(1:allRecA, function(i) {
  sims = distMatrix[i, 1:allRecB]
  rank(-sims, ties.method = "min")[whicInA[i]]
})
simBest = distMatrix[cbind(1:allRecA, bestMatch)]
simTrue = distMatrix[cbind(1:allRecA, whicInA)]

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
cat(sprintf("Mode match accuracy: %d / %d (%.1f%%)\n",
            summaryStats$nCorrect, allRecA, 100 * matchAccuracy))
cat(sprintf("Mean posterior P(true match): %.3f\n", summaryStats$meanPostProbTrue))
cat(sprintf("Median name-similarity rank of true B (1=best): %.1f\n",
            summaryStats$medianTrueNameRank))
cat(sprintf("Mean name similarity: bestMatch=%.3f, true=%.3f\n",
            summaryStats$meanSimBestMatch, summaryStats$meanSimTrueMatch))
print(summaryStats$perRow)

runsRoot = "checkAlgoMult_runs"
if (!dir.exists(runsRoot)) {
  dir.create(runsRoot)
}
existingRuns = list.dirs(runsRoot, full.names = FALSE, recursive = FALSE)
runNums = suppressWarnings(as.integer(sub("^run_", "", existingRuns)))
runNums = runNums[!is.na(runNums)]
nextRun = if (length(runNums) == 0) 1L else max(runNums) + 1L
runDir = file.path(runsRoot, sprintf("run_%03d", nextRun))
dir.create(runDir)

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

saveRDS(rawData, file.path(runDir, "raw.rds"))
saveRDS(summaryStats, file.path(runDir, "summary.rds"))

densityTitle = sprintf("checkAlgoMult run_%03d: name similarity (black=bestMatch, red=true)",
                       nextRun)
png(file.path(runDir, "density_best_vs_true.png"), width = 800, height = 600)
plot(density(simBest), main = densityTitle)
lines(density(simTrue), col = "red")
dev.off()

png("checkAlgoMultResults.png", width = 800, height = 600)
plot(density(simBest), main = densityTitle)
lines(density(simTrue), col = "red")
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
cat("  checkAlgoMultResults.png (repo root convenience copy)\n")
