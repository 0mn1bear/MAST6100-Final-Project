# Final Evaluation Script: Compare all 4 models on the unseen test set (1,407 observations)
# using Accuracy, Sensitivity (Recall), Specificity, and ROC-AUC.

# install.packages("pROC") # Installs the pROC package, run once if not installed
library(pROC) # Loads the pROC package

# Load the unseen test set and saved predicted probabilities from all 4 models:

test_data <- readRDS("data/test_data.rds")
glm_probs <- readRDS("outputs/pred_glm.rds")
rf_probs  <- readRDS("outputs/pred_rf.rds")
svm_probs <- readRDS("outputs/pred_svm.rds")
nn_probs  <- readRDS("outputs/pred_nn.rds")

actual <- test_data$Churn

# Helper function to compute Accuracy, Sensitivity, Specificity (at 0.5 threshold) and ROC-AUC

evaluate_model <- function(probs, actual_labels, model_name) {
  pred_class <- factor(ifelse(probs > 0.5, "Yes", "No"), levels = c("No", "Yes"))
  cm <- table(Predicted = pred_class, Actual = actual_labels)
  
  tp <- cm["Yes", "Yes"]
  tn <- cm["No", "No"]
  fp <- cm["Yes", "No"]
  fn <- cm["No", "Yes"]
  
  accuracy    <- (tp + tn) / sum(cm)
  sensitivity <- tp / (tp + fn)   # True Positive Rate (Recall on Churn = "Yes")
  specificity <- tn / (tn + fp)   # True Negative Rate (Recall on Churn = "No")
  roc_obj     <- roc(actual_labels, probs, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
  auc_val     <- as.numeric(auc(roc_obj))
  
  data.frame(
    Model       = model_name,
    Accuracy    = round(accuracy, 4),
    Sensitivity = round(sensitivity, 4),
    Specificity = round(specificity, 4),
    ROC_AUC     = round(auc_val, 4)
  )
}

# Build unified comparison table across all 4 models

results_table <- rbind(
  evaluate_model(glm_probs, actual, "Logistic Regression (GLM)"),
  evaluate_model(rf_probs,  actual, "Random Forest"),
  evaluate_model(svm_probs, actual, "Radial SVM"),
  evaluate_model(nn_probs,  actual, "Neural Network (MLP)")
)

# Print the comparison table and save the output

dir.create("outputs", showWarnings = FALSE)
print(results_table)
write.csv(results_table, file = "outputs/model_comparison.csv", row.names = FALSE)

# Generate and save combined ROC curve plot:

roc_glm <- roc(actual, glm_probs, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
roc_rf  <- roc(actual, rf_probs,  levels = c("No", "Yes"), direction = "<", quiet = TRUE)
roc_svm <- roc(actual, svm_probs, levels = c("No", "Yes"), direction = "<", quiet = TRUE)
roc_nn  <- roc(actual, nn_probs,  levels = c("No", "Yes"), direction = "<", quiet = TRUE)

png("outputs/roc_comparison.png", width = 900, height = 650, res = 120)
plot(roc_glm, col = "#1b9e77", lwd = 2.5, main = "Test-Set ROC Curves Across All Four Classification Models")
plot(roc_rf,  col = "#d95f02", lwd = 2.5, add = TRUE)
plot(roc_svm, col = "#7570b3", lwd = 2.5, add = TRUE)
plot(roc_nn,  col = "#e7298a", lwd = 2.5, add = TRUE)
legend("bottomright",
       legend = c(
         paste0("Logistic Regression (AUC = ", round(auc(roc_glm), 3), ")"),
         paste0("Random Forest (AUC = ",       round(auc(roc_rf),  3), ")"),
         paste0("Radial SVM (AUC = ",          round(auc(roc_svm), 3), ")"),
         paste0("Neural Network (AUC = ",      round(auc(roc_nn),  3), ")")
       ),
       col = c("#1b9e77", "#d95f02", "#7570b3", "#e7298a"), lwd = 2.5, bty = "n")
dev.off()

