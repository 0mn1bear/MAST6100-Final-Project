# Support Vector Machine chosen to construct a smooth, non-linear separating boundary between groups across many variables, while automatically 
# scaling numeric features.

# install.packages("e1071") # Installs the e1071 package, run once if package is not installed.
library(e1071) # Loads the e1071 package

# Loading the cleaned 80/20 training and testing splits

train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# Set random seed so internal Platt probability calibration (5-fold CV) is reproducible

set.seed(1)

# Fit Radial Basis Function (RBF) SVM classifier (cost = 1; numeric features scaled using training mean/SD only)

svm_model <- svm(Churn ~ ., data = train_data, kernel = "radial", cost = 1, probability = TRUE)

# Inspect fitted SVM summary (kernel parameters and number of support vectors)

print(svm_model)

# Predict churn probabilities P(Churn = "Yes" | X) on the unseen test set

svm_pred  <- predict(svm_model, newdata = test_data, probability = TRUE)
svm_probs <- attr(svm_pred, "probabilities")[, "Yes"]

# Saving this result

dir.create("outputs", showWarnings = FALSE)
saveRDS(svm_probs, file = "outputs/pred_svm.rds")
