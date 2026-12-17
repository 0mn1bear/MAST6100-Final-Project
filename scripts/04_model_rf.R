# I'm choosing random forest as the next model. Choosing this because it builds hundreds of decision trees that capture non-linear patterns 
# and interactions between the predictor variables, that a simple linear model might miss; while reducing overfitting.

# install.packages("randomForest") # Installs the randomForest package, run once if the package is not installed.

library(randomForest) # Loads the randomForest package

# Loading the cleaned 80/20 training and testing splits

train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# Set random seed so bootstrap sampling and feature subsampling are reproducible.

set.seed(1)

# Fitting the Random Forest model (500 trees, default mtry = floor(sqrt(19)) = 4 predictors per split)

rf_model <- randomForest(Churn ~ ., data = train_data, ntree = 500, importance = TRUE)

# Prints the model summary, which importantly shows the Out-Of-Bag (OOB) error rate and training confusion matrix

print(rf_model)

# Creating a variable importance plot to identify which predictors drive churn the most (via Mean Decrease Accuracy and Gini),
# and compare them against the GLM odds ratios.

dir.create("outputs", showWarnings = FALSE)
png("outputs/rf_varimp.png", width = 900, height = 550, res = 120)
varImpPlot(rf_model, main = "Random Forest Variable Importance (Telco Customer Churn)")
dev.off()

# Using the model to predict churn probabilities P(Churn = "Yes" | X) on the unseen test set

rf_probs <- predict(rf_model, newdata = test_data, type = "prob")[, "Yes"]

# Saving this result

saveRDS(rf_probs, file = "outputs/pred_rf.rds")
