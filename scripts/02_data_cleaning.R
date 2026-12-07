# The aim of this script is to convert the dataset into a clean, mathematically valid table so that we can apply the classification models 
# accurately and without faults.

# Load the locally saved .csv file into R as 'telco_data'

telco_data <- read.csv("data/telco_churn.csv", stringsAsFactors = FALSE)

# The next step is to inspect the 11 missing cells. From the last script, we know the column "TotalCharges" contains all NA values.
# So displaying all of this gives us:

telco_data[is.na(telco_data$TotalCharges), ]

# This shows us all the predictor variable for each row with NA "TotalCharges". From the Kaggle dataset information, we know that the minimum value
# for "TotalCharges" is 18.8. However, we can see that for all NA values, the tenure, or number of months the customer has been with the the company,
# is 0. Therefore, all the NA values are NOT errors, but in fact, customers who haven't completed a billing cycle yet. I'm making the decision to
# omit these results for a few reasons: #1, they make up only a negligible amount of cases (11/7043). #2, our target variable, churn, is looking at 
# the percentage of people who cancelled their subscription, which is time dependent. A customer cannot (in this situation) meaningfully "churn" 
# before their first billing cycle has occurred. All 11 rows show "Churn" = "No" because they signed up ("tenure" = 0); and not because they chose to 
# stay after experiencing the service. #3, because multiple different models will be implemented, some may treat this missing values different from
# one another. Removing them guarantees each model trains on the exact same dataset (7043 - 11). As a side-note, it'd be more considerable to leave 
# these samples in if the dataset was looking at marketing to get customers aboard, or something of that effect.

# So, the next step is to remove the rows containing NA, as well as the "CustomerID" column as this has zero predictive value.

telco_clean <- subset(telco_data, select = -customerID)
telco_clean <- na.omit(telco_clean)

# Verify new dimensions (7,032 rows x 20 columns) and zero remaining NA values.
dim(telco_clean)
sum(is.na(telco_clean))

# The next step is to convert the predictor variables into qualitative and quantitative variables. We need to do this so the R models treat them as
# discrete, non-numeric categories rather than continuous numbers; and to automatically create dummy variables.

# Also, we can see "SeneiorCitizen" is represented as a 0 or a 1, rather than "No" or "Yes" like the other columns, so converting this to a factor
# with "No" and "Yes" labels makes it consistent with the other binary predictors; so R will treat it as a category rather than a continuous number.

telco_clean$SeniorCitizen <- factor(telco_clean$SeniorCitizen, levels = c(0, 1), labels = c("No", "Yes"))
telco_clean[] <- lapply(telco_clean, function(col) {
  if (is.character(col)) as.factor(col) else col
}) 

# This steps through each column of telco_clean, changes each "character" column to a factor (choosing "No" as the first level for our baseline,
# and "Yes" as the second level as this is the event we want to predict), and else (meaning its a numeric variable); leaves it unchanged.

str(telco_clean) # Checking the structure of this new cleaned dataset, which should show 17 "Factor" columns (16 qualitative predictors and 1
# qualitative binary response column "Churn") and 3 quantitative predictors ("tenure", "MonthlyCharges" and "TotalCharges") as either int or num.

# The next step is to check the balance of "Churn" before splitting the data into training and testing sets. The reason to check the balance of
# "Churn" is to see the proportion of the results. 

table(telco_clean$Churn)
prop.table(table(telco_clean$Churn))

# From this, we can see 73.4% of customers did not "Churn" and 26.6% did. Knowing that "Churn" is imbalanced is important as it proves that overall
# accuracy alone is misleading (a model that predicts "No" for everyone would still achieve 73.4% accuracy without catching a single cancelled
# customer). This directly justifies evaluating the models with: Sensitivity, Specificity and ROC-AUC.

# We next need to set a fixed random seed so that our training/testing split is perfectly reproducible.

set.seed(1)

# We next need to choose an appropriate training/testing split. I'll be using an 80/20 split as it gives models enough training data to avoid 
# overestimating test error, whilst keeping a large enough unseen test set for reliable ROC-AUC, specificity and sensitivity evaluation.

train_index <- sample(seq_len(nrow(telco_clean)), size = floor(0.8 * nrow(telco_clean))) # This randomly samples 80% of rows without replacement.

# Therefore splitting this index into the training and testing data:

train_data <- telco_clean[train_index, ]
test_data  <- telco_clean[-train_index, ]

# We can also double check that both training and testing splits have the appropriate dimensions (training: 0.8 * 7032 observations, testing: 0.2 *
# 7032 observations; and 20 columns for both)

# As a sanity check, its wise to check our random 80/20 split stays roughly proportional to the proportion table results from before. We don't want 
# either data split to be imbalanced comparatively, so that we avoid biased generalisation from the models compared to the dataset.

prop.table(table(train_data$Churn))
prop.table(table(test_data$Churn))

# Both splits match the original class balance with less than 1% difference, therefore the seed value "1" is fair.

# Now saving the cleaned telco dataset, as well as both of our training splits, as .rds files. This preserves the R-specific metadata, importantly,
# the "Factor" level order and numeric type so that the models can use this immediately without repeating the conversion steps. This will be placed
# in the data folder.

saveRDS(telco_clean, file = "data/telco_clean.rds")
saveRDS(train_data,  file = "data/train_data.rds")
saveRDS(test_data,   file = "data/test_data.rds")

