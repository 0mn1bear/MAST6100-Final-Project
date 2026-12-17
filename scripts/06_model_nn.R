# Feedforward Neural Network / Multi-Layer Perceptron chosen to satisfy
# the neural network brief requirement, and learn smooth non-linear combinations across all 19 predictors.

# install.packages("nnet") # Installs the nnet package, run once if not installed.
library(nnet) # Loads the nnet package

# Loading the cleaned 80/20 training and testing splits

train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# Standardise the 3 quantitative predictors using ONLY training-set mean and SD (prevents data leakage)

num_cols    <- c("tenure", "MonthlyCharges", "TotalCharges")
train_means <- sapply(train_data[, num_cols], mean)
train_sds   <- sapply(train_data[, num_cols], sd)

train_scaled <- train_data
test_scaled  <- test_data
train_scaled[, num_cols] <- scale(train_data[, num_cols], center = train_means, scale = train_sds)
test_scaled[, num_cols]  <- scale(test_data[, num_cols],  center = train_means, scale = train_sds)

# Set random seed so initial random network weights are 100% reproducible

set.seed(1)

# Fit single-hidden-layer Feedforward Neural Network (size = 5 hidden units, decay = 0.1 L2 regularisation)

nn_model <- nnet(Churn ~ ., data = train_scaled, size = 5, decay = 0.1, maxit = 300, trace = FALSE)

# Inspect fitted network architecture (input -> hidden -> output nodes and total fitted weights)

print(nn_model)

# Predict churn probabilities P(Churn = "Yes" | X) on the scaled unseen test set

nn_probs <- as.numeric(predict(nn_model, newdata = test_scaled, type = "raw"))

# Saving this result

dir.create("outputs", showWarnings = FALSE)
saveRDS(nn_probs, file = "outputs/pred_nn.rds")
