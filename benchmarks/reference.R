args <- commandArgs(trailingOnly=TRUE)
data <- read.csv(args[1], check.names=FALSE)
ret <- as.matrix(data[,-1])
k <- -log1p(as.vector(t(ret)))
levels <- rbind(1, apply(1+ret, 2, cumprod))
params <- as.numeric(args[3:7])
theta <- params[1]
slope <- params[2]
phi <- params[3]
dphi <- params[4]
rho <- params[5]
dupire <- function() {
  p <- phi*k+rho
  disc <- sqrt(p*p+1-rho*rho)
  w <- 0.5*theta*(1+rho*phi*k+disc)
  wk <- 0.5*theta*phi*(rho+p/disc)
  wkk <- 0.5*theta*phi^2*(1-rho^2)/disc^3
  wt <- slope*(w/theta+0.5*theta*k*dphi*(rho+p/disc))
  g <- (1-k*wk/(2*w))^2-0.25*wk^2*(1/w+0.25)+0.5*wkk
  stopifnot(all(wt>0),all(g>0))
  sqrt(wt/g)
}
phoenix <- function() {
  start <- seq_len(nrow(levels)-252)
  inv <- 1/levels[start,]
  paid <- 0*inv
  hit <- paid>0
  alive <- !hit
  n <- ncol(levels)
  for (m in 1:12) {
    r <- levels[start+21*m,]*inv
    w <- pmin(r,r[,c(2:n,1)],r[,c(3:n,1,2)])
    paid[alive & w>=0.75] <- m
    hit <- hit | w<0.65
    alive <- alive & w<1
  }
  ifelse(alive & hit,w,1)+0.01*paid
}
f <- file(args[2],"wb")
for (fn in list(dupire,phoenix)) {
  for (i in 1:64) invisible(fn())
  for (i in 1:9) {
    start <- proc.time()[["elapsed"]]
    result <- fn()
    cat((proc.time()[["elapsed"]]-start)*1000,"\n")
  }
  writeBin(as.double(result),f,endian="little")
}
close(f)
