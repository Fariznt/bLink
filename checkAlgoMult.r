rm(list = ls())
.libPaths("C:/rlib")
library(Rcpp)
library(stringdist)
library(levitate)
library(rstanarm)
library(betareg)

#reading the file
namesFile = read.csv("C:\\Brown\\Research\\BLS Fellowship\\Code\\Gov Orgs ONS.csv",header=TRUE)
namesFile$Institutions = stringr::str_conv(namesFile$Institutions, "UTF-8")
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
  
  if(whichChange==0)
  {
    whichToDo = sample(1:3,nchar(newName),prob=c(0.9,0.05,0.05),replace=TRUE)
    for(j in which(whichToDo==2))
    {
      substr(newName, j, j) = sample(letters,1,replace=TRUE)
    }
    
    for(j in sort(which(whichToDo==3),decreasing=FALSE))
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
    
    for(j in sort(which(whichToDo==3),decreasing=FALSE))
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
    isEmpN0E[which(isEmpN0==10)] = rbinom(numGZero, 1, 0.98)
    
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
  zeroEmpEstB = matEmpZero[indexEmp,]
  nzeroEmpEstB = matEmpNZero[indexEmp,]
  
  overallEmpZeroE = as.numeric(apply(zeroEmpEstB,2, OrOnVec))
  overallEmpNZeroE = as.numeric(apply(nzeroEmpEstB,2, OrOnVec))
  
 
  return(c(overallEmpZeroE,overallEmpNZeroE))
}

#number of MCMC iteratrion
numMCMC = 4000
MhSteps = 300

#starting from random permuation
#permutStart = c(sample(1:allRecB, allRecB, replace=FALSE),(allRecB+1):(allRecB+numKnown))
permutStart = c(whicInA,(allRecB+1):(allRecB+numKnown))

#saving the permutation in as A to B or B to A
permutA = matrix(NA, allRecA+numKnown, numMCMC)
permutB = matrix(NA, allRecB+numKnown, numMCMC)

#This is for starting from truth#################################
permutA[,1] = permutStart
permutB[permutStart,1] = c(1:(allRecA+numKnown))
##################################
#permutA[,1] = order(permutStart)[1:(allRecA+numKnown)]
#permutB[,1] = permutStart
  
#vectors for parmaters estimates names
lmu = rep(1, numMCMC+1)
lsig = rep(1, numMCMC+1)
sigma = rep(1, numMCMC+1)
probE = rep(1, numMCMC+1)

#vectors for parmaters estimates overall employment
muTotEmp = rep(1, numMCMC+1)
sigTotEmp = rep(1, numMCMC+1)

#vectors for parmaters estimates state specific employment
pProbMatEmpZero = matrix(0, numMCMC+1, 50)
pProbMatEmpNZero = matrix(0, numMCMC+1, 50)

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

numEmpLink = tapply(FileB$numEmp[permutA[,1]], sameGroup, sum)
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
sampBetaForState = function(vecAgree,alpa0,beta0)
{
  return(rbeta(1,alpha0+sum(vecAgree),beta0+sum(vecAgree)))
}

#start sampling
for(i in 2:numMCMC)
{
  currPermA = permutA[,i-1]
  currPermB = permutB[,i-1]
  
  #performing quick MH steps could be updated to sample from multinomials using Gibbs  
  #performing sampling from multinomials using Gibbs 
  
  for(j in 1:allRecA) 
  {
    
    recBuse = (1:allRecB)[-currPermA[-j]]

    distVal = dbeta(distMatrix[j,recBuse], lmu[i-1]*lsig[i-1], (1-lmu[i-1])*lsig[i-1], log = TRUE)
    distVal2 = dbinom(EqualMat[j,recBuse], 1, probE[i-1],log = TRUE)
    #employmentTotal
    empEnterprise = sameGroup[j] #find which are linked within the enterprise
    estInEnterprise = which(sameGroup == empEnterprise)
    estInEnterprise = estInEnterprise[-which(estInEnterprise==j)]
    indexEmp = currPermA[estInEnterprise] #find the links for the other in the enterprise
    totEmpNoCurr = sum(FileB$numEmpTot[indexEmp]) #calculate total employment for links
    totEmpLink = totEmpNoCurr + FileB$numEmpTot[recBuse] #sum with current
    numEmpUse = log(FileA$numEmpTot[j]) - log(totEmpLink)
    denseTotEmp = dnorm(numEmpUse, muTotEmp[i-1], sigTotEmpc[i-1],log=TRUE)
    
    #now with individuals state 0/1
    zeroEmpEstB = FileBIsZero[indexEmp,]
    nzeroEmpEstB = FileBIsNZero[indexEmp,]
    
    overallEmpZeroE = as.numeric(apply(zeroEmpEstB,2, OrOnVec))
    overallEmpNZeroE = as.numeric(apply(nzeroEmpEstB,2, OrOnVec))
    
    #proposed
    zeroEmpEstBProp = FileBIsZero[recBuse,]
    nzeroEmpEstBProp = FileBIsNZero[recBuse,]
    
    overallEmpZeroP = as.numeric(apply(zeroEmpEstBProp,1,"|",overallEmpZeroE))
    overallEmpNZeroP = as.numeric(apply(nzeroEmpEstBProp,1,"|",overallEmpNZeroE))
    
    compEmpZeroP = as.numeric(apply(overallEmpZeroP,1,"==",FileAIsZero[j]))
    compEmpNZeroP = as.numeric(apply(overallEmpNZeroP,1,"==",FileAIsNZero[j]))
    
    likePerStateZero = t(dbinom(t(compEmpZeroP),size =1,p=pProbMatEmpZero, log=TRUE))
    likePerStateNZero = t(dbinom(t(compEmpNZeroP),size =1,p=pProbMatEmpNZero, log=TRUE))
    denseEmpZero = apply(likePerStateZero,1,sum)
    denseNEmpZero = apply(likePerStateNZero,1,sum)
    
    distVal = distVal+distVal2 + denseTotEmp + denseEmpZero + denseNEmpZero
    maxVal = max(distVal)
    
    
    
    
    permutA[j,i] = sample(recBuse,1,replace = FALSE,prob=exp(distVal-maxVal))
    
    permutB[permutA[j,i],i] = j
    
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
  
  distVec = distMatrix[cbind(1:(allRecA+numKnownB),c(permutA[,i], (allRecB+1):(allRecB+numKnownB)))]
  
  distVec = data.frame(distVec)
  
  distVec2 = EqualMat[cbind(1:(allRecA+numKnownB),c(permutA[,i], (allRecB+1):(allRecB+numKnownB)))]
  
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
  
  
  totEmpLinkedB = tapply(unique(sameGroup), sumTotalLinked, FileB$numEmpTot, sameGroup, permutA[,i])
  mTotalDiff = mean(log(totalEmpA) - log(totEmpLinkedB))
  vTotalDiff = var(log(totalEmpA) - log(totEmpLinkedB))
  
  nTotEmp = length(totalEmpA)
  n_n = n_0 + nTotEmp
  m_n = (nTotEmp*mTotalDiff + n_0*m_0)/n_n
  v_n = v_0 + nTotEmp
  s2_n = ((nTotEmp-1)*vTotalDiff + v_0*s2_0 + n_0*nTotEmp*(m_0 - mTotalDiff)^2/n_n)/v_n
  
  sigTotEmp[i] = 1/sqrt(rgamma(1, shape = v_n/2, rate=s2_n*v_n/2))
  muTotEmp[i] = rnorm(1, mean=m_n, sd=sigTotEmp[i]/(sqrt(n_n)))
  
  
  empLinkedInState = tapply(unique(sameGroup), empInStateLinked, 
                         FileBIsZero, FileBIsNZero, sameGroup, permutA[,i])
  
  totMatrix = as.numeric(empLinkedInState == empInStateAll)
  
  betaEmpPerState = apply(totMatrix,2,sampBetaForState, alpha0=0.7,beta0=0.3)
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



bestMatch = apply(permutA[,(numMCMC/2):numMCMC],1,Mode)
Mode <- function(x) {
  ux <- unique(x)
  ux[which.max(tabulate(match(x, ux)))]
}

#calculating most prominent match for each record
bestMatch = apply(permutA[,(numMCMC/2):numMCMC],1,Mode)
#comparing to truth
whicInA
bestMatch

#comparing the distance matrices
plot(density( distMatrix[cbind(1:40,bestMatch)]))
lines(density( distMatrix[cbind(1:40,whicInA)]),col="red")

distMatrix[cbind(1:allRecA,bestMatch)]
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
