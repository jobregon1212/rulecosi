# inTrees on an already fitted scikit-learn ensemble.
#
#   Rscript intrees_bridge.R <dir> <maxDecay> <typeDecay> <minFreq> <maxdepth> <seed>
#
# Reads from <dir>: X.csv (training features, no header), y.csv (labels
# 0..K-1), trees.csv (every tree in inTrees' treeList columns:
# tree,left,right,var,point,status,prediction; children 1-based, 0 at leaves).
# Optional X_eval.csv: the learner is also applied to it with applyLearner and
# the predictions written to pred_eval.txt (used by the reproduction tests).
#
# Pipeline as documented in the package (Deng, 2019): extractRules,
# getRuleMetric, pruneRule, selectRuleRRF, buildLearner. Writes learner.json:
# the ordered rules (condition string, predicted label, len, freq, err); the
# last row is the default rule "X[,1]==X[,1]".
suppressPackageStartupMessages({ library(inTrees); library(jsonlite) })
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; maxDecay <- as.numeric(a[2]); typeDecay <- as.integer(a[3])
minFreq <- as.numeric(a[4]); maxdepth <- as.integer(a[5]); set.seed(as.integer(a[6]))

X <- as.matrix(read.csv(file.path(dir, "X.csv"), header = FALSE))
colnames(X) <- NULL
target <- as.factor(scan(file.path(dir, "y.csv"), quiet = TRUE))
flat <- read.csv(file.path(dir, "trees.csv"), header = TRUE)
trees <- lapply(split(flat, flat$tree), function(s) {
  m <- as.matrix(s[, c("left", "right", "var", "point", "status", "prediction")])
  colnames(m) <- c("left daughter", "right daughter", "split var", "split point",
                   "status", "prediction")
  rownames(m) <- NULL
  m
})
treeList <- list(ntree = length(trees), list = unname(trees))

invisible(capture.output({
  ruleExec <- extractRules(treeList, X, ntree = treeList$ntree, maxdepth = maxdepth, random = FALSE)
  ruleExec <- unique(ruleExec)
  ruleMetric <- getRuleMetric(ruleExec, X, target)
  ruleMetric <- pruneRule(ruleMetric, X, target, maxDecay = maxDecay, typeDecay = typeDecay)
  ruleMetric <- unique(ruleMetric)
  ruleMetric <- selectRuleRRF(ruleMetric, X, target)
  learner <- buildLearner(ruleMetric, X, target, minFreq = minFreq)
}))
out <- lapply(seq_len(nrow(learner)), function(i) list(
  condition = as.character(learner[i, "condition"]), pred = as.character(learner[i, "pred"]),
  len = as.numeric(learner[i, "len"]), freq = as.numeric(learner[i, "freq"]),
  err = as.numeric(learner[i, "err"])))
write(toJSON(out, auto_unbox = TRUE, digits = NA), file.path(dir, "learner.json"))
if (file.exists(file.path(dir, "X_eval.csv"))) {
  X <- as.matrix(read.csv(file.path(dir, "X_eval.csv"), header = FALSE)); colnames(X) <- NULL
  writeLines(applyLearner(learner, X), file.path(dir, "pred_eval.txt"))
}
