# Native RFPerm on disjoint groups, then a separate matched test of deployment loss.
suppressPackageStartupMessages(library(ranger))
if (requireNamespace("RFPerm", quietly=TRUE)) {
    native <- RFPerm::perm_oobtest
    message("NATIVE|RFPerm::perm_oobtest")
} else {
    for (f in c("oob_error_observation_", "permTest_", "perm_oobtest"))
        source(file.path("vendor/R/R",paste0(f,".R")))
    native <- perm_oobtest
    message("NATIVE|pinned RFPerm R sources")
}
args <- commandArgs(trailingOnly=TRUE)
case <- args[1]
pair <- args[2]
B <- 4999L
out <- file.path("out",case,pair)
dir.create(out, recursive=TRUE, showWarnings=FALSE)
read_view <- function(letter) read.csv(paste0("data/",case,"_",letter,".csv"))
a <- read_view(substr(pair,1,1))
b <- read_view(substr(pair,2,2))
id <- c("stock_id","time_id","split","target")
stopifnot(identical(a[,id],b[,id]), !anyDuplicated(a[,c("stock_id","time_id")]))
cols <- setdiff(names(a),id)
frame <- function(z,i) data.frame(z[i,cols],Y=z$target[i]*1e4,row.names=NULL)
train <- function(d,seed) {
    set.seed(seed)
    ranger(Y~.,data=d,num.trees=150,min.node.size=round(sqrt(nrow(d))/2),
           mtry=round(ncol(d)/3),sample.fraction=.8,keep.inbag=TRUE,num.threads=2)
}
res <- preds <- list()
for (s in sort(unique(a$stock_id))) {
    i <- a$stock_id==s & a$split!="test"
    j <- a$stock_id==s & a$split=="test"
    stopifnot(!any(a$time_id[i] %in% a$time_id[j]))
    d0 <- frame(a,i)
    d1 <- frame(b,i)
    v0 <- frame(a,j)
    v1 <- frame(b,j)
    seed <- 20270101+s
    set.seed(seed)
    p <- native(d0,v1,B=B,scaling=FALSE)
    f <- train(d0,seed)
    g <- train(d1,seed)
    same <- predict(f,v0[,cols])$predictions
    move <- predict(f,v1[,cols])$predictions
    fresh <- predict(g,v1[,cols])$predictions
    stopifnot(all(is.finite(c(p,same,move,fresh))))
    res[[as.character(s)]] <- data.frame(case=case,pair=pair,stock_id=s,n_train=nrow(d0),
        n_test=nrow(v1),native_p=p,permutations=B,old_oob=mean((f$predictions-d0$Y)^2),
        old_test=mean((same-v0$Y)^2),moved_test=mean((move-v1$Y)^2),
        refit_test=mean((fresh-v1$Y)^2))
    preds[[as.character(s)]] <- data.frame(stock_id=s,time_id=b$time_id[j],y=v1$Y,
        same=same,move=move,fresh=fresh,pressure=v1$pressure,activity=v1$volume_per_s,
        spread=v1$spread,depth=v1$depth,
        high_prediction=as.integer(fresh>=median(g$predictions)),
        high_pressure=as.integer(v1$pressure>=median(d1$pressure)),
        high_activity=as.integer(v1$volume_per_s>=median(d1$volume_per_s)),
        low_depth=as.integer(v1$depth<median(d1$depth)))
    message("done ",s)
}
z <- do.call(rbind,res)
# The native ecdf uses strict exceedance. Keep the raw value and report its resolution.
z$plus_one <- (1+round(B*z$native_p))/(B+1)
z$holm14 <- p.adjust(z$plus_one,"holm")
write.csv(z,file.path(out,"rfperm.csv"),row.names=FALSE)
write.csv(do.call(rbind,preds),file.path(out,"predictions.csv"),row.names=FALSE)
