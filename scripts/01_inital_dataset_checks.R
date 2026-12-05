# Source: IBM Sample Data Sets (Telco Customer Churn) was linked on the Moodle page assessment brief. 
# Copying and pasting the .csv file name into Google returned a public github mirror with the raw .csv file address link inside.
# Therefore storing this as an object.

url <- "https://github.com/treselle-systems/customer_churn_analysis/raw/refs/heads/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Using the download.file function to download the .csv file from the URL, saving it in the "data" folder for this project, naming it,
# and storing it as binary to ensure no formatting and encoding issues.

download.file(url, destfile = "data/telco_churn.csv", mode = "wb")

# Reading the .csv file in table format and creating a data frame from it, and keeping the columns as characters rather than converting 
# to factors. Then storing this as an object.

telco_data <- read.csv("data/telco_churn.csv", stringsAsFactors = FALSE)

# Prints the dimensions of the dataset. The Kaggle URL tells us there should be "7043 rows (customers) and 21 columns (features)." 
# Therefore the dimensions should return 7043 observations of 21 variables. This fits the criteria for the assessment brief of at least
# 1000 observations.

dim(telco_data)

# Scans each cell of the dataset and checks how many missing, NA, values exist in each column.  

colSums(is.na(telco_data))
sum(is.na(telco_data)) # Sums total NA values and returns a single number.

# We can see 11 total empty data cells, this is far below the assessment brief criteria of avoiding datasets with > 30% observations
# containing missing data. (11/7043 < 0.3)

# Prints the structure of the dataset. This shows each column's name, data type, and a few sample entries.

str(telco_data)

# From this, we can see 19 usable predictors, as the "customer ID" column has no predictive value, and "Churn" is the target response column.
# This again satisfies the assessment brief criteria for at least 10 predictor variables.