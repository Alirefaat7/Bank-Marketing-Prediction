library(tidyverse)
library(ggplot2)
library(caret)
library(car)
library(rpart)
library(rpart.plot)

############################### LOAD DATA & Preprocessing ###################################### 

bank <- read.csv("C:\\Users\\ezzel\\Desktop\\Senior2wow\\semester1\\BigData\\Project\\bank-full.csv", sep = ";")
head(bank)
str(bank)
summary(bank)
colSums(is.na(bank))
lapply(bank, unique)
any(duplicated(bank))

################################# EDA ###########################################
#plots
barplot(
  table(bank$y),
  col = c("lightblue", "lightgreen"),
  main = "Term Deposit Subscription",
  xlab = "Subscription",
  ylab = "Number of Customers"
)
#data is imbalanced
hist(
  bank$age,
  breaks = 30,
  col = "gray",
  main = "Age Distribution of Customers",
  xlab = "Age"
)
par(mfrow = c(1, 2))  # two plots next to each other

hist(bank$age[bank$y == "yes"],
     main = "Age - Subscribed",
     xlab = "Age",
     col = "lightgreen",
     breaks = 20)

hist(bank$age[bank$y == "no"],
     main = "Age - Not Subscribed",
     xlab = "Age",
     col = "lightcoral",
     breaks = 20)

par(mfrow = c(1, 1))  # reset

# Calculate mean balance for each subscription status
mean_balance <- tapply(bank$balance, bank$y, mean)

# Create a bar plot
barplot(
  mean_balance,
  col = c("lightcoral", "lightblue"),
  main = "Average Balance by Subscription Status",
  xlab = "Subscription",
  ylab = "Average Account Balance"
)

# Create a table of Job vs Subscription
job_table <- table(bank$job, bank$y)

# Convert to proportion if you want relative heights like your plot
job_prop <- prop.table(job_table, 1)  # proportion within each job

# Create grouped bar plot
barplot(
  t(job_prop),                 # transpose to get Subscription as groups
  beside = TRUE,               # side-by-side bars
  col = c("lightcoral", "lightblue"),
  main = "Job Type vs Subscription",
  xlab = "Job Type",
  ylab = "Proportion",
  legend.text = c("no", "yes"),
  args.legend = list(x = "topright")
)

boxplot(balance ~ y,
        data = bank,
        main = "Client Balance Distribution by Subscription Status",
        xlab = "Subscribed to Term Deposit",
        ylab = "Client Balance (Euro)",
        col = c("lightpink", "lightgreen"),
        outline = FALSE) # Set outline=FALSE to hide extreme outliers for a cleaner look




edu_y_table <- table(bank$education, bank$y)
edu_y_prop  <- prop.table(edu_y_table, 1)

barplot(
  t(edu_y_prop),
  beside = TRUE,
  col = c("lightcoral", "lightgreen"),
  main = "Subscription Proportion by Education Level",
  xlab = "Education Level",
  ylab = "Proportion",
  legend.text = colnames(edu_y_prop),
  args.legend = list(x = "topright", title = "Subscribed")
)


month_prop <- prop.table(table(bank$month, bank$y), 1)

barplot(
  month_prop[, "yes"],
  col = "steelblue",
  main = "Subscription Rate by Month",
  ylab = "Proportion Subscribed",
  las = 2
)


set.seed(42) # Set seed for reproducibility
sample_indices <- sample(nrow(bank), 5000)
sample_data <- bank[sample_indices, ]


plot_colors_sample <- ifelse(sample_data$y == "yes", "green", "red")


x_index <- 1:nrow(sample_data)


x_jittered <- jitter(x_index, factor = 5)


plot(x = x_jittered,
     y = sample_data$duration,
     main = "Distribution of Last Contact Duration, Colored by Subscription Outcome",
     xlab = "Data Row Index (Jittered for Visibility)",
     ylab = "Duration of Last Contact (Seconds)",
     col = plot_colors_sample,
     pch = 20, # Use solid circle for points
     xaxt = 'n') # Hide default x-axis ticks (as it's just an index)

# Add a legend to explain the colors
legend("topright",
       legend = c("Subscribed (Yes)", "Not Subscribed (No)"),
       col = c("green", "red"),
       pch = 20,
       cex = 0.8)

poutcome_counts <- table(bank$poutcome)


barplot(poutcome_counts,
        main = "Distribution of Previous Campaign Outcome",
        xlab = "Previous Outcome (poutcome)",
        ylab = "Frequency (Count)",
        col = c("coral", "lightblue", "lightgreen", "yellow"), # Assign colors to categories
        las = 1) # Rotate y-axis labels horizontally


text(x = 1:length(poutcome_counts), y = poutcome_counts, label = poutcome_counts, pos = 3)

poutcome_y_table <- table(bank$poutcome, bank$y)

poutcome_y_table_transposed <- t(poutcome_y_table)


barplot(poutcome_y_table_transposed,
        main = "Subscription Count by Previous Campaign Outcome",
        xlab = "Previous Outcome (poutcome)",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(poutcome_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE, # Arrange bars side-by-side
        las = 1) # Rotate y-axis labels horizontally


set.seed(42)
sample_indices <- sample(nrow(bank), 5000)
bank_sample <- bank[sample_indices, ]

# --- Plot 1: Duration vs. Age ---
plot(x = bank_sample$age,
     y = bank_sample$duration,
     main = "Duration of Last Contact vs. Client Age (Sampled)",
     xlab = "Client Age",
     ylab = "Duration of Last Contact (Seconds)",
     col = "darkgreen",
     pch = 19,
     cex = 0.5)

bank$age_decade <- cut(bank$age, 
                       breaks = seq(10, 100, by = 10), 
                       right = FALSE, # Include the lower bound
                       labels = paste0(seq(10, 90, by = 10), "s"))

# 3. Create the box plot
# Plot balance (~ y-axis) against the age_decade (~ x-axis)
boxplot(balance ~ age_decade,
        data = bank,
        main = "Client Balance Distribution by Age Decade",
        xlab = "Client Age Decade",
        ylab = "Average Yearly Balance (Euro)",
        col = "skyblue",
        las = 1, # Rotate y-axis labels
        outline = FALSE) # Set outline=FALSE to hide extreme outliers for a cleaner look

plot(x = bank_sample$balance,
     y = bank_sample$duration,
     main = "Duration of Last Contact vs. Account Balance (Sampled)",
     xlab = "Average Yearly Balance (Euro)",
     ylab = "Duration of Last Contact (Seconds)",
     col = "purple",
     pch = 19,
     cex = 0.5)

default_y_table <- table(bank$default, bank$y)

# 3. Transpose the table to color by the target 'y' (No/Yes)
default_y_table_transposed <- t(default_y_table)

# 4. Create the grouped bar plot
barplot(default_y_table_transposed,
        main = "Subscription Count by Default Status",
        xlab = "Has Credit in Default ('default')",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(default_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE, # Arrange bars side-by-side
        las = 1)

housing_y_table <- table(bank$housing, bank$y)

# 3. Transpose the table to color by the target 'y' (No/Yes)
housing_y_table_transposed <- t(housing_y_table)

# 4. Create the grouped bar plot
barplot(housing_y_table_transposed,
        main = "Subscription Count by Housing Loan Status",
        xlab = "Has Housing Loan ('housing')",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(housing_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE,
        las = 1)

boxplot(age ~ housing,
        data = bank,
        main = "Client Age Distribution by Housing Loan Status",
        xlab = "Has Housing Loan ('housing')",
        ylab = "Client Age",
        col = c("lightblue", "lightgreen", "salmon"), # Colors for the categories
        las = 1, # Rotate y-axis labels
        outline = FALSE) # Hide extreme outliers for a cleaner look

marital_y_table <- table(bank$marital, bank$y)

# 3. Transpose the table to color by the target 'y' (No/Yes)
marital_y_table_transposed <- t(marital_y_table)

# 4. Create the grouped bar plot
barplot(marital_y_table_transposed,
        main = "Subscription Count by Marital Status",
        xlab = "Marital Status",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(marital_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE,
        las = 1)

education_y_table <- table(bank$education, bank$y)

# 3. Transpose the table to color by the target 'y' (No/Yes)
education_y_table_transposed <- t(education_y_table)

# 4. Create the grouped bar plot
barplot(education_y_table_transposed,
        main = "Subscription Count by Client Education Level",
        xlab = "Education Level",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(education_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE,
        las = 1)


loan_y_table <- table(bank$loan, bank$y)

# 3. Transpose the table to color by the target 'y' (No/Yes)
loan_y_table_transposed <- t(loan_y_table)

# 4. Create the grouped bar plot
barplot(loan_y_table_transposed,
        main = "Subscription Count by Personal Loan Status",
        xlab = "Has Personal Loan ('loan')",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(loan_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE,
        las = 1)

marital_loan_table <- table(bank$marital, bank$loan)

barplot(marital_loan_table,
        main = "Personal Loan Status by Marital Status",
        xlab = "Marital Status",
        ylab = "Frequency (Count)",
        col = c("blue", "green", "red"), # Colors for the Marital Status
        legend.text = rownames(marital_loan_table), 
        args.legend = list(x = "topright", title = "Marital Status"),
        beside = TRUE)

boxplot(balance ~ education,
        data = bank,
        main = "Client Balance Distribution by Education Level",
        xlab = "Education Level",
        ylab = "Average Yearly Balance (Euro)",
        col = c("lightblue", "lightgreen", "salmon", "yellow"), # Colors for the categories
        las = 1, # Rotate y-axis labels
        outline = FALSE) # Hide extreme outliers for a cleaner look

bank$pdays_status <- ifelse(bank$pdays == -1, "Never Contacted", "Previously Contacted")

pdays_y_table <- table(bank$pdays_status, bank$y)


pdays_y_table_transposed <- t(pdays_y_table)


barplot(pdays_y_table_transposed,
        main = "Subscription Count by Previous Contact Status",
        xlab = "Previous Campaign Contact Status (pdays)",
        ylab = "Frequency (Count)",
        col = c("red", "green"), # Red for 'No', Green for 'Yes'
        legend.text = rownames(pdays_y_table_transposed),
        args.legend = list(x = "topright", title = "Subscribed (y)"),
        beside = TRUE,
        las = 1)

library(corrplot)


numeric_cols <- bank %>%
  select(age, balance, duration, campaign, previous, pdays)

cor_mat <- cor(numeric_cols, use = "complete.obs")

corrplot::corrplot(
  cor_mat,
  method = "color",
  type = "upper",
  tl.col = "black",
  tl.cex = 0.8
)

############################# CHECKING OUTLIERS ################################### 


plot(density(bank$duration[bank$y == "yes"]),
     col = "green",
     lwd = 2,
     main = "Density of Call Duration by Subscription",
     xlab = "Duration")

lines(density(bank$duration[bank$y == "no"]),
      col = "red",
      lwd = 2)

legend("topright",
       legend = c("Yes", "No"),
       col = c("green", "red"),
       lwd = 2)



par(mfrow=c(2, 2)) 

# --- Plot 1: Age Outliers ---
boxplot(bank$age,
        main = "1. Age Outliers",
        ylab = "Age",
        col = "skyblue",
        notch = TRUE,
        outline = TRUE) # Keep outline=TRUE to show outliers

# --- Plot 2: Campaign Outliers (Number of Contacts) ---
boxplot(bank$campaign,
        main = "2. Campaign Outliers",
        ylab = "Campaign Contacts",
        col = "lightcoral",
        notch = TRUE,
        outline = TRUE)

# --- Plot 3: Previous Contacts Outliers ---
boxplot(bank$previous,
        main = "3. Previous Contacts Outliers",
        ylab = "Previous Contacts",
        col = "lightgreen",
        notch = TRUE,
        outline = TRUE)

# --- Plot 4: pdays Outliers (Filtered for those who were contacted) ---

bank_pdays_contacted <- subset(bank, pdays > 0)
boxplot(bank_pdays_contacted$pdays,
        main = "4. pdays Outliers (Contacted Only)",
        ylab = "Days Since Last Contact",
        col = "gold",
        notch = TRUE,
        outline = TRUE)


par(mfrow=c(1, 1))

############################### HANDLING OUTLIERS ###################################### 

# 1. BALANCE: Capping at 99th percentile
balance_99th_percentile <- quantile(bank$balance, 0.99)
bank$balance_capped <- ifelse(bank$balance > balance_99th_percentile, 
                              balance_99th_percentile, 
                              bank$balance)

# 2. DURATION: Log Transformation
bank$duration_logged <- log(bank$duration + 1)

# 3. CAMPAIGN: Capping at 95th percentile
campaign_95th_percentile <- quantile(bank$campaign, 0.95)
bank$campaign_capped <- ifelse(bank$campaign > campaign_95th_percentile, 
                               campaign_95th_percentile, 
                               bank$campaign)

# 4. PREVIOUS: Capping at 99th percentile
previous_99th_percentile <- quantile(bank$previous, 0.99)
bank$previous_capped <- ifelse(bank$previous > previous_99th_percentile, 
                               previous_99th_percentile, 
                               bank$previous)

# 5. PDAYS: Dual Transformation
bank$was_previously_contacted <- as.factor(ifelse(bank$pdays == -1, "No", "Yes"))
bank$pdays_logged <- log(bank$pdays)
bank$pdays_logged[bank$pdays_logged < 0 | is.infinite(bank$pdays_logged) | is.na(bank$pdays_logged)] <- 0




# --- FINAL CLEANING STEP/ REPLACE OLD FEATURES WITH NEW ONES #########################


cols_to_drop <- c("age", "balance", "duration", "campaign", "pdays", "previous") 


bank_cleaned <- bank[, !names(bank) %in% cols_to_drop]


print(names(bank_cleaned))


head(bank_cleaned)


par(mfrow=c(2, 2))


# 1. Check Balance After Capping (Box Plot)
par(mfrow = c(1, 2))

boxplot(bank$balance,
        main = "1a. Balance (Original)",
        ylab = "Balance (Euro)",
        col = "gray",
        outline = TRUE)

boxplot(bank_cleaned$balance_capped,
        main = "1b. Balance (After 99th % Capping)",
        ylab = "Capped Balance (Euro)",
        col = "skyblue",
        outline = TRUE)

par(mfrow = c(1, 1))

# 2. Check Duration After Log Transformation (Box Plot)
par(mfrow = c(1, 2))

boxplot(bank$duration,
        main = "2a. Duration (Original)",
        ylab = "Duration (Seconds)",
        col = "gray",
        outline = TRUE)

boxplot(bank_cleaned$duration_logged,
        main = "2b. Duration (Log(x+1) Transformed)",
        ylab = "Log(Duration + 1)",
        col = "lightgreen",
        outline = TRUE)

par(mfrow = c(1, 1))


# 3. Check Campaign After Capping (Box Plot)
par(mfrow = c(1, 2))

boxplot(bank$campaign,
        main = "3a. Campaign (Original)",
        ylab = "Campaign Contacts",
        col = "gray",
        outline = TRUE)

boxplot(bank_cleaned$campaign_capped,
        main = "3b. Campaign (After 95th % Capping)",
        ylab = "Capped Campaign Contacts",
        col = "lightcoral",
        outline = TRUE)

par(mfrow = c(1, 1))



par(mfrow=c(2, 2))


par(mfrow = c(1, 2))

hist(bank$campaign,
     breaks = 30,
     main = "Original Campaign Contacts",
     xlab = "Campaign",
     col = "gray")

hist(bank$campaign_capped,
     breaks = 30,
     main = "Campaign After 95th Percentile Capping",
     xlab = "Capped Campaign",
     col = "lightcoral")

par(mfrow = c(1, 1))


par(mfrow = c(1, 2))

hist(bank$previous,
     breaks = 30,
     main = "Original Previous Contacts",
     xlab = "Previous",
     col = "gray")

hist(bank$previous_capped,
     breaks = 30,
     main = "Previous After 99th Percentile Capping",
     xlab = "Capped Previous",
     col = "lightgreen")

par(mfrow = c(1, 1))




par(mfrow = c(1, 2))

hist(bank$duration,
     breaks = 30,
     main = "Original Duration",
     col = "gray")

hist(bank$duration_logged,
     breaks = 30,
     main = "Log-Transformed Duration",
     col = "lightgreen")

par(mfrow = c(1, 1))


par(mfrow = c(1, 2))

hist(bank$balance,
     breaks = 30,
     main = "Original Balance",
     xlab = "Balance",
     col = "gray")

hist(bank$balance_capped,
     breaks = 30,
     main = "Balance After 99th Percentile Capping",
     xlab = "Capped Balance",
     col = "lightblue")

par(mfrow = c(1, 1))





par(mfrow=c(1, 1))



# --- 1. Hypothesis Testing: Chi-Squared Test (Categorical Features) ---

cat("--- CHI-SQUARED TESTS (Categorical Features) ---\n")


categorical_cols <- c("job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome", "was_previously_contacted")

for (col in categorical_cols) {
  if (col %in% names(bank_cleaned)) {

    contingency_table <- table(bank_cleaned[[col]], bank_cleaned$y)
    
    
    chi_sq_test <- chisq.test(contingency_table)
    
    cat(sprintf("Test for %s vs. Subscription:\n", col))
    cat(sprintf("   Chi-squared Statistic: %.3f\n", chi_sq_test$statistic))
    cat(sprintf("   P-value: %.10f\n", chi_sq_test$p.value))
    

    if (chi_sq_test$p.value < 0.05) {
      cat("   Conclusion: REJECT H0. Association is statistically significant.\n")
    } else {
      cat("   Conclusion: FAIL TO REJECT H0. No significant association.\n")
    }
    cat("---\n")
  }
}

# --- 2. Hypothesis Testing: T-Tests (Cleaned Numerical Features) ---

cat("\n--- T-TESTS (Cleaned Numerical Features) ---\n")


numerical_cols <- c("age", "balance_capped", "duration_logged", "campaign_capped", "previous_capped", "pdays_logged")

for (col in numerical_cols) {
  if (col %in% names(bank_cleaned)) {
    if (is.numeric(bank_cleaned[[col]])) {
      # Two-Sample Welch's T-Test (var.equal = FALSE is safer)
      t_test_result <- t.test(bank_cleaned[[col]] ~ bank_cleaned$y, data = bank_cleaned, var.equal = FALSE)
      
      cat(sprintf("T-Test for %s vs. Subscription:\n", col))
      cat(sprintf("   Mean (y='no'): %.3f\n", t_test_result$estimate[1]))
      cat(sprintf("   Mean (y='yes'): %.3f\n", t_test_result$estimate[2]))
      cat(sprintf("   T-statistic: %.3f\n", t_test_result$statistic))
      cat(sprintf("   P-value: %.10f\n", t_test_result$p.value))
      
      if (t_test_result$p.value < 0.05) {
        cat("   Conclusion: REJECT H0. Mean difference is statistically significant.\n")
      } else {
        cat("   Conclusion: FAIL TO REJECT H0. No significant mean difference.\n")
      }
      cat("---\n")
    }
  }
}

lapply(bank_cleaned, unique)
colnames(bank_cleaned)
bank_cleaned$was_previously_contacted <- NULL
colnames(bank_cleaned)


# --- A. Label Encoding (Binary Columns) ---

cat("--- 1. Label Encoding Binary Features ---\n")

# 1. Target Variable: 'y' (Subscription outcome)
bank_cleaned$y_encoded <- ifelse(bank_cleaned$y == "yes", 1, 0)
bank_cleaned$y <- NULL
message("Target 'y' encoded to 'y_encoded' (1=yes, 0=no).")

# 2. Other Binary Columns (default, housing, loan)
bank_cleaned$default <- ifelse(bank_cleaned$default == "yes", 1, 0)
bank_cleaned$housing <- ifelse(bank_cleaned$housing == "yes", 1, 0)
bank_cleaned$loan <- ifelse(bank_cleaned$loan == "yes", 1, 0)
message("Binary columns 'default', 'housing', 'loan' encoded to 1/0.")




if (!"pdays_status" %in% names(bank_cleaned)) {
  bank_cleaned$pdays_status <- ifelse(bank$pdays == -1, "Never Contacted", "Previously Contacted")
}

bank_cleaned$pdays_status <- ifelse(bank_cleaned$pdays_status == "Previously Contacted", 1, 0)
message("Binary flag 'pdays_status' encoded to 1/0.")


# --- B. One-Hot Encoding (Multi-Category Nominal Columns) ---

cat("\n--- 2. One-Hot Encoding Nominal Features ---\n")


ohe_cols <- c("marital", "job", "education", "contact", "month", "poutcome", "age_decade")

# 2. Drop the redundant numerical 'age' column if we are using the 'age_decade' bins.
if ("age" %in% names(bank_cleaned)) {
  bank_cleaned$age <- NULL
  message("Removed original numerical 'age' column to use categorical 'age_decade'.")
}


# 3. Create and apply the One-Hot Encoding model
dummy_model <- dummyVars(as.formula(paste("~", paste(ohe_cols, collapse = " + "))), data = bank_cleaned)
bank_ohe <- predict(dummy_model, newdata = bank_cleaned)
bank_ohe_df <- as.data.frame(bank_ohe)


# --- C. Merge and Clean Up ---

cat("\n--- 3. Merging Encoded Data ---\n")


bank_cleaned_numeric <- bank_cleaned[, !(names(bank_cleaned) %in% ohe_cols)]


bank_final <- cbind(bank_cleaned_numeric, bank_ohe_df)

message("Original categorical columns (including age_decade) removed and One-Hot Encoded columns added.")
message(sprintf("Final dataset 'bank_final' has %d rows and %d columns.", 
                nrow(bank_final), ncol(bank_final)))

print(head(bank_final[, 1:10]))
head(bank_final)


cat("--- Final Preprocessing Step: Feature Standardization (Z-score) ---\n")

scaling_cols <- c("balance_capped", "duration_logged", "campaign_capped", "previous_capped", "pdays_logged")


if (all(scaling_cols %in% names(bank_final))) {
  .
  bank_final[scaling_cols] <- scale(bank_final[scaling_cols])
  
  message("\nSuccessfully standardized the following numerical features:")
  print(scaling_cols)
  
  cat("\nVerification (balance_capped):\n")
  cat(sprintf("   Mean: %.2f\n", mean(bank_final$balance_capped)))
  cat(sprintf("   Standard Deviation: %.2f\n", sd(bank_final$balance_capped)))
  
} else {
  
  cat("\nERROR: Not all columns for scaling were found in 'bank_final'.")
  cat("Please check column names. Missing columns: ")
  print(scaling_cols[!scaling_cols %in% names(bank_final)])
}


cat("\n--- Final Data Structure (bank_final) ---\n")
str(bank_final[, 1:10])
print(head(bank_final[, c(scaling_cols, "y_encoded")]))

# Check target exists and its distribution
table(bank_final$y_encoded, useNA = "ifany")
length(bank_final$y_encoded)
sum(is.na(bank_final$y_encoded))


library(caret)
library(pROC)

set.seed(42)


bank_final$y_encoded <- factor(
  bank_final$y_encoded,
  levels = c(0, 1),
  labels = c("no", "yes")
)
stopifnot("y_encoded" %in% names(bank_final))
print(table(bank_final$y_encoded, useNA = "ifany"))

# -----------------------------
# 1) Remove Near-Zero Variance (predictors only)
# -----------------------------
y <- bank_final$y_encoded
X <- bank_final[, setdiff(names(bank_final), "y_encoded")]

nzv_idx <- nearZeroVar(X)
if (length(nzv_idx) > 0) {
  X <- X[, -nzv_idx, drop = FALSE]
}

bank_final2 <- cbind(X, y_encoded = y)

# -----------------------------
# 2) Train/Test Split (stratified)
# -----------------------------
idx <- createDataPartition(bank_final2$y_encoded, p = 0.80, list = FALSE)
train_df <- bank_final2[idx, ]
test_df  <- bank_final2[-idx, ]

cat("\nTrain distribution:\n"); print(table(train_df$y_encoded))
cat("\nTest distribution:\n");  print(table(test_df$y_encoded))


ctrl <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 2,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  sampling = "smote",
  savePredictions = "final"
)

set.seed(42)
log_model <- train(
  y_encoded ~ .,
  data = train_df,
  method = "glm",
  family = binomial(),
  metric = "ROC",
  trControl = ctrl
)

print(log_model)

# -----------------------------
# 4) Evaluate on test set
# -----------------------------
pred_class <- predict(log_model, newdata = test_df)
pred_prob  <- predict(log_model, newdata = test_df, type = "prob")[, "yes"]

cm <- confusionMatrix(pred_class, test_df$y_encoded, positive = "yes")
print(cm)

roc_obj <- roc(response = test_df$y_encoded, predictor = pred_prob, levels = c("no","yes"))
cat(sprintf("\nTest AUC: %.4f\n", auc(roc_obj)))




############################################################
# XGBOOST MODEL 
############################################################
library(xgboost)

x_train <- as.matrix(train_df %>% select(-y_encoded))
y_train <- ifelse(train_df$y_encoded == "yes", 1, 0)

x_test  <- as.matrix(test_df %>% select(-y_encoded))
y_test  <- ifelse(test_df$y_encoded == "yes", 1, 0)


scale_pos_weight <- sum(y_train == 0) / sum(y_train == 1)

xgb_model <- xgb.train(
  params = list(
    objective = "binary:logistic",
    eval_metric = "auc",
    max_depth = 6,
    eta = 0.1,
    subsample = 0.8,
    colsample_bytree = 0.8,
    scale_pos_weight = scale_pos_weight
  ),
  data = xgb.DMatrix(data = x_train, label = y_train),
  nrounds = 200,
  verbose = 1
)


xgb_prob <- predict(xgb_model, x_test)
xgb_pred <- ifelse(xgb_prob > 0.5, 1, 0)

library(pROC)

roc_xgb <- roc(y_test, xgb_prob)
auc_xgb <- auc(roc_xgb)

cat(sprintf("XGBoost Test AUC: %.4f\n", auc_xgb))


compute_metrics <- function(y_true, y_prob, threshold = 0.5) {
  y_pred <- ifelse(y_prob >= threshold, 1, 0)
  
  TP <- sum(y_true == 1 & y_pred == 1)
  TN <- sum(y_true == 0 & y_pred == 0)
  FP <- sum(y_true == 0 & y_pred == 1)
  FN <- sum(y_true == 1 & y_pred == 0)
  
  accuracy  <- (TP + TN) / (TP + TN + FP + FN)
  precision <- ifelse(TP + FP == 0, NA, TP / (TP + FP))
  recall    <- ifelse(TP + FN == 0, NA, TP / (TP + FN))
  f1        <- ifelse(is.na(precision) | is.na(recall) | precision + recall == 0,
                      NA,
                      2 * precision * recall / (precision + recall))
  
  return(list(
    Accuracy  = accuracy,
    Precision = precision,
    Recall    = recall,
    F1        = f1
  ))
}


# --- Train predictions ---
train_prob <- predict(xgb_model, x_train)
train_metrics <- compute_metrics(y_train, train_prob)

cat("\n===== XGBoost TRAIN METRICS =====\n")
cat(sprintf("Accuracy : %.4f\n", train_metrics$Accuracy))
cat(sprintf("Precision: %.4f\n", train_metrics$Precision))
cat(sprintf("Recall   : %.4f\n", train_metrics$Recall))
cat(sprintf("F1-score : %.4f\n", train_metrics$F1))

# --- Train AUC ---
roc_train <- roc(y_train, train_prob)
cat(sprintf("AUC      : %.4f\n", auc(roc_train)))


# --- Test predictions ---
test_prob <- predict(xgb_model, x_test)
test_metrics <- compute_metrics(y_test, test_prob)

cat("\n===== XGBoost TEST METRICS =====\n")
cat(sprintf("Accuracy : %.4f\n", test_metrics$Accuracy))
cat(sprintf("Precision: %.4f\n", test_metrics$Precision))
cat(sprintf("Recall   : %.4f\n", test_metrics$Recall))
cat(sprintf("F1-score : %.4f\n", test_metrics$F1))

# --- Test AUC ---
roc_test <- roc(y_test, test_prob)
cat(sprintf("AUC      : %.4f\n", auc(roc_test)))

############################## RANDOM FOREST MODEL ########################################

x_train_rf <- train_df %>% select(-y_encoded)
y_train_rf <- train_df$y_encoded


library(ranger)


rf_model <- ranger(
  x = x_train_rf,
  y = y_train_rf,
  num.trees = 500,
  mtry = floor(sqrt(ncol(x_train_rf))),
  importance = "impurity",
  probability = TRUE,
  seed = 42
)

rf_train_prob <- rf_model$predictions[, "yes"]
rf_train_metrics <- compute_metrics(y_train, rf_train_prob)

roc_rf_train <- roc(y_train, rf_train_prob)


rf_train_prob <- rf_model$predictions[, "yes"]
rf_train_metrics <- compute_metrics(y_train, rf_train_prob)

roc_rf_train <- roc(y_train, rf_train_prob)


rf_test_pred <- predict(rf_model, data = test_df)$predictions
rf_test_prob <- rf_test_pred[, "yes"]
rf_test_metrics <- compute_metrics(y_test, rf_test_prob)

roc_rf_test <- roc(y_test, rf_test_prob)


cat("\n===== RANDOM FOREST TRAIN METRICS =====\n")
cat(sprintf("Accuracy : %.4f\n", rf_train_metrics$Accuracy))
cat(sprintf("Precision: %.4f\n", rf_train_metrics$Precision))
cat(sprintf("Recall   : %.4f\n", rf_train_metrics$Recall))
cat(sprintf("F1-score : %.4f\n", rf_train_metrics$F1))
cat(sprintf("AUC      : %.4f\n", auc(roc_rf_train)))

cat("\n===== RANDOM FOREST TEST METRICS =====\n")
cat(sprintf("Accuracy : %.4f\n", rf_test_metrics$Accuracy))
cat(sprintf("Precision: %.4f\n", rf_test_metrics$Precision))
cat(sprintf("Recall   : %.4f\n", rf_test_metrics$Recall))
cat(sprintf("F1-score : %.4f\n", rf_test_metrics$F1))
cat(sprintf("AUC      : %.4f\n", auc(roc_rf_test)))
