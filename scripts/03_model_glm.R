# I'm choosing Logistic Regression (GLM) as a classification model for a few reasons. It has clear probabilities that show both the direction and
# strength of each factor, handles quantitative and qualitative factors well; and is a good baseline model before trying other models.

# Loading the already cleaned (80/20) training and testing data.

train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# Therefore fitting the model using all 19 predictors:

glm_model <- glm(Churn ~ ., data = train_data, family = binomial(link = "logit"))

# This models the logarithmic odds on a customer churning; predicting this using all the predictive variables in the training data.

# Looking at the model summary:

summary(glm_model)

# Converting the logarithmic odds to easier to interpret odds ratios:

exp(coef(glm_model))

# So feeding the testing data into the model, and wanting the output to be probabilities and not logarithmic odds:

glm_probs <- predict(glm_model, newdata = test_data, type = "response")

# Saving this as a .rds file in the outputs folder.

dir.create("outputs", showWarnings = FALSE)
saveRDS(glm_probs, file = "outputs/pred_glm.rds")
