# SIRUS (Benard et al., 2021) through its original R package, binary classification.
#
#   Rscript sirus_bridge.R <dir> <num.rule> <q> <seed>
#
# Reads from <dir>: train.csv (features with header, last column y in {0,1}),
# and every eval_<name>.csv (features with header). Writes proba_<name>.txt
# (sirus.predict: probability of class 1), rules.json (rules and their
# outputs as stored in the model) and rules.txt (sirus.print).
suppressPackageStartupMessages({ library(sirus); library(jsonlite) })
a <- commandArgs(trailingOnly = TRUE)
dir <- a[1]; num.rule <- as.integer(a[2]); q <- as.integer(a[3]); seed <- as.integer(a[4])
tr <- read.csv(file.path(dir, "train.csv"), check.names = FALSE)
y <- tr[[ncol(tr)]]; data <- tr[, -ncol(tr), drop = FALSE]
m <- sirus.fit(data, y, type = "classif", num.rule = num.rule, q = q, num.threads = 1,
               verbose = FALSE, seed = seed)
for (f in list.files(dir, pattern = "^eval_.*\\.csv$")) {
  d <- read.csv(file.path(dir, f), check.names = FALSE)
  p <- sirus.predict(m, d)
  writeLines(format(p, digits = 17), file.path(dir, sub("^eval_(.*)\\.csv$", "proba_\\1.txt", f)))
}
write(toJSON(list(rules = m$rules, rules.out = m$rules.out, proba = m$proba,
                  num.trees = m$num.trees, mean = m$mean), auto_unbox = TRUE, digits = NA),
      file.path(dir, "rules.json"))
writeLines(capture.output(print(sirus.print(m))), file.path(dir, "rules.txt"))
