# Predicting Student Dropout and Academic Success
# MAST6100 - Machine Learning and Deep Learning

# 1. Setup 
# Load the packages needed for the analysis and create the output folders.
library(readxl)

#create output folders if they do not already exist
dir.create("results", showWarnings = FALSE)
dir.create("plots", showWarnings = FALSE)

set.seed(42)

# 2. Data Import 
# Read the student dataset from the project data folder.

student_data <- read_excel("data/student_dropout.xlsx")

stopifnot(nrow(student_data) > 0)

# 3. Initial Data Inspection
# Check the dataset size, variable types, missing values, duplicates and outcome distribution.

dim(student_data)

names(student_data)

str(student_data)
head(student_data)
summary(student_data)
sum(is.na(student_data))

colSums(is.na(student_data))

sum(duplicated(student_data))
table(student_data$target)
round(prop.table(table(student_data$target))* 100, 2)

# 4. Data Cleaning
# Remove the duplicate course code and second-semester variables to focus on first-semester information.

#check that course codes and names have a one-to-one correspondence

length(unique(student_data$course))
length(unique(student_data$course_name))
nrow(unique(student_data[c("course", "course_name")]))

#remove redundant and second-semester variables

remove_vars <- c("course",
                 "sem2_credited",
                 "sem2_enrolled",
                 "sem2_evaluations",
                 "sem2_approved",
                 "sem2_grade",
                 "sem2_without_evaluations")

student_clean <- student_data[,
                              !(names(student_data) %in% remove_vars)]
dim(student_clean)
names(student_clean)

# 5. Variable Types
# Convert categorical predictors and the outcome into factors so that R treats them as categories.

categorical_vars <- c("course_name",
                      "gender",
                      "marital_status",
                      "application_mode",
                      "daytime_evening_attendance",
                      "previous_qualification",
                      "nationality",
                      "mother_s_qualification",
                      "father_s_qualification",
                      "mother_s_occupation",
                      "father_s_occupation",
                      "displaced",
                      "educational_special_needs",
                      "debtor",
                      "tuition_fees_up_to_date",
                      "scholarship_holder",
                      "international",
                      "target")

#convert categorical variables into factors

student_clean[categorical_vars]<-
  lapply(student_clean[categorical_vars], as.factor)

str(student_clean)
levels(student_clean$target)
sum(sapply(student_clean, is.factor))
sum(sapply(student_clean, is.numeric))

# 6. Exploratory Data Analysis 
# Explore the outcome distribution and relationships between selected predictors and student outcomes.

class_colour <- c("deeppink", "lightsalmon", "pink")

target_counts <- table(student_clean$target)
target_counts

target_percentage <- prop.table(target_counts) * 100
round(target_percentage, 2)

png("plots/outcome_distribution.png", width = 1800, height = 1200, res = 180)
barplot(target_counts,
        col = class_colour,
        main = "Distribution of Student Outcomes",
        xlab = "Student Outcomes",
        ylab = "Number of Students",
        ylim = c(0, 2500))
dev.off()

#summarise age by student outcome

tapply(student_clean$age_at_enrollment,
       student_clean$target,
       summary)

png("plots/age_by_outcome.png", width = 1800, height = 1200, res = 180)
boxplot(age_at_enrollment ~ target,
        data = student_clean,
        col = class_colour,
        main = "Age at Enrolment by Student Outcomes",
        xlab = "Student Outcomes",
        ylab = "Age at Enrolment")
dev.off()

#summary of first-semester grades
tapply(student_clean$sem1_grade,
       student_clean$target,
       summary)

png("plots/first_semester_grades.png", width = 1800, height = 1200, res = 180)
boxplot(sem1_grade ~ target,
        data = student_clean,
        col = class_colour,
        main = "First-Semester Grades by Student Outcome",
        xlab = "Student Outcome",
        ylab = "First-Semester Grade")
dev.off()

#summary of approved curricular units
tapply(student_clean$sem1_approved,
       student_clean$target,
       summary)

png("plots/first_semester_approved_units.png", width = 1800, height = 1200, res = 180)
boxplot(sem1_approved ~ target,
        data = student_clean,
        col = class_colour,
        main = "First-Semester Approved Units by Outcome",
        xlab = "Student Outcome",
        ylab = "Number of Approved Units")
dev.off()

#contingency table for tuition fee status
tuition_table <- table(student_clean$target,
                       student_clean$tuition_fees_up_to_date)

tuition_table

#calculate percentages within each tuition fee status
tuition_prop <- prop.table(tuition_table, margin = 2) * 100
round(tuition_prop, 2)

#stacked barplot of tuition fee status
png("plots/tuition_fee_status.png", width = 1800, height = 1200, res = 180)
barplot(tuition_prop,
        col = class_colour,
        main = "Student Outcome by Tuition Fee Status",
        xlab = "Tuition Fees Up to Date",
        ylab = "Percentage of Students",
        names.arg = c("No", "Yes"),
        legend.text = rownames(tuition_prop),
        args.legend = list(x = "topright"),
        ylim = c(0, 125))
dev.off()

# 7. Training and Testing Split 
# Use a stratified 80/20 split to preserve the class proportions. Reserve the test set for final evaluation.

library(caret)

set.seed(42)

train_index <- createDataPartition(student_clean$target,
                                   p = 0.8,
                                   list = FALSE)

train_data <- student_clean[train_index, ]

test_data <- student_clean[-train_index, ]

dim(train_data)
dim(test_data)
round(nrow(train_data) / nrow(student_clean) * 100, 2)
round(nrow(test_data) / nrow(student_clean) * 100, 2)
table(train_data$target)
round(prop.table(table(train_data$target)) * 100, 2)
table(test_data$target)
round(prop.table(table(test_data$target)) * 100, 2)
nrow(train_data) + nrow(test_data)

test_index <- setdiff(seq_len(nrow(student_clean)), train_index)

length(intersect(train_index, test_index))
stopifnot(length(intersect(train_index, test_index)) == 0)

original_prop <- prop.table(table(student_clean$target)) * 100
train_prop <- prop.table(table(train_data$target)) * 100
test_prop <- prop.table(table(test_data$target)) * 100

split_comparison <- cbind(original_prop,
                          train_prop,
                          test_prop)

png("plots/class_split_comparison.png", width = 1800, height = 1200, res = 180)
barplot(split_comparison,
        beside = TRUE,
        col = class_colour,
        names.arg = c("Original", "Training", "Testing"),
        main = "Comparison of Class Distributions",
        xlab = "Dataset",
        ylab = "Percentage of Students",
        ylim = c(0, 65),
        legend.text = rownames(split_comparison),
        args.legend = list(x = "topright", cex = 0.8))
dev.off()

# 8. Data Preprocessing 
# Group rare categories, encode factors and standardise predictors using training data only.

factor_vars <- names(train_data)[sapply(train_data, is.factor)]

factor_vars <- setdiff(factor_vars, "target")

#group categories with fewer than 10 training observations into Other
category_counts <- lapply(train_data[factor_vars], table)

category_counts

rare_levels <- lapply(category_counts,
                      function(x) names(x[x < 10]))

rare_levels

sapply(rare_levels, length)

train_processed <- train_data
test_processed <- test_data

for (variable in factor_vars) {
  
  train_values <- as.character(train_data[[variable]])
  test_values <- as.character(test_data[[variable]])
  
  rare <- rare_levels[[variable]]
  
  train_values[train_values %in% rare] <- "Other"
  test_values[test_values %in% rare] <- "Other"
  
  train_processed[[variable]] <- factor(train_values)
  
  test_processed[[variable]] <- factor(
    test_values,
    levels = levels(train_processed[[variable]])
  )
}

dim(train_processed)
dim(test_processed)

levels_comparison <- data.frame(
  Variable = factor_vars,
  Before = sapply(train_data[factor_vars], nlevels),
  After = sapply(train_processed[factor_vars], nlevels)
)

levels_comparison$Reduction <-
  levels_comparison$Before - levels_comparison$After

print(levels_comparison)
sum(is.na(train_processed))
sum(is.na(test_processed))
stopifnot(!anyNA(train_processed), !anyNA(test_processed))

lapply(train_processed[factor_vars], table)

all(sapply(factor_vars, function(x) {
  identical(levels(train_processed[[x]]),
            levels(test_processed[[x]]))
}))

#convert categorical predictors into numerical dummy variables
dummy_model <- dummyVars(target ~ .,
                         data = train_processed,
                         fullRank = TRUE)

train_x <- stats::predict(dummy_model,
                          newdata = train_processed)

test_x <- stats::predict(dummy_model,
                         newdata = test_processed)

train_y <- train_processed$target
test_y <- test_processed$target

dim(train_x)
dim(test_x)

colnames(train_x)

sum(is.na(train_x))
sum(is.na(test_x))
identical(colnames(train_x), colnames(test_x))

#identify and remove predictors with no variation
zero_var <- apply(train_x, 2, var) == 0

names(zero_var)[zero_var]

sum(zero_var)

train_x <- train_x[, !zero_var, drop = FALSE]
test_x <- test_x[, !zero_var, drop = FALSE]

dim(train_x)
dim(test_x)

#calculate scaling values from the training data only
train_means <- colMeans(train_x)

train_sds <- apply(train_x, 2, sd)

train_scaled <- scale(train_x,
                      center = train_means,
                      scale = train_sds)

test_scaled <- scale(test_x,
                     center = train_means,
                     scale = train_sds)

dim(train_scaled)
dim(test_scaled)
range(round(colMeans(train_scaled), 8))
range(round(apply(train_scaled, 2, sd), 8))
sum(is.na(train_scaled))
sum(is.na(test_scaled))
sum(is.infinite(train_scaled))
sum(is.infinite(test_scaled))
stopifnot(all(is.finite(train_scaled)), all(is.finite(test_scaled)))

# 9. Multinomial Logistic Regression
# Fit a baseline GLM, investigate unstable coefficients and select an L2 penalty through cross-validation.

library(nnet)

set.seed(42)

train_glm <- data.frame(target = train_y,
                        train_scaled)

test_glm <- data.frame(target = test_y,
                       test_scaled)

train_glm$target <- relevel(train_glm$target,
                            ref = "Dropout")

test_glm$target <- relevel(test_glm$target,
                           ref = "Dropout")

dim(train_glm)
dim(test_glm)
levels(train_glm$target)

#check for exact linear dependencies among the encoded predictors
glm_matrix <- model.matrix(target ~ .,
                           data = train_glm)

ncol(glm_matrix)

qr(glm_matrix)$rank

ncol(glm_matrix) == qr(glm_matrix)$rank

linear_combos <- caret::findLinearCombos(glm_matrix)

linear_combos$linearCombos

lapply(linear_combos$linearCombos,
       function(x) colnames(glm_matrix)[x])

remove_columns <- colnames(glm_matrix)[linear_combos$remove]

remove_columns

train_glm <- train_glm[,
                       !(names(train_glm) %in% remove_columns)]

test_glm <- test_glm[,
                     !(names(test_glm) %in% remove_columns)]

dim(train_glm)
dim(test_glm)

glm_matrix <- model.matrix(target ~ .,
                           data = train_glm)

ncol(glm_matrix)

qr(glm_matrix)$rank

ncol(glm_matrix) == qr(glm_matrix)$rank
stopifnot(ncol(glm_matrix) == qr(glm_matrix)$rank)

identical(names(train_glm), names(test_glm))

#fit the unregularised model as a baseline
glm_model <- multinom(target ~ .,
                      data = train_glm,
                      maxit = 2000,
                      MaxNWts = 10000,
                      trace = TRUE)

glm_model$convergence
dim(coef(glm_model))

deviance(glm_model)

AIC(glm_model)

#inspect coefficients and standard errors for signs of separation
glm_summary <- summary(glm_model)

range(coef(glm_model))

max(abs(coef(glm_model)))

range(glm_summary$standard.errors)
all(is.finite(coef(glm_model)))
all(is.finite(glm_summary$standard.errors))
table(train_processed$application_mode,
      train_processed$target)

table(train_processed$mother_s_occupation,
      train_processed$target)

table(train_processed$father_s_occupation,
      train_processed$target)

table(train_processed$previous_qualification,
      train_processed$target)
which(abs(coef(glm_model)) > 5,
      arr.ind = TRUE)

which(glm_summary$standard.errors > 5,
      arr.ind = TRUE)

#fit regularised multinomial logistic regression
set.seed(42)

glm_ridge <- multinom(target ~ .,
                      data = train_glm,
                      decay = 0.1,
                      maxit = 2000,
                      MaxNWts = 10000,
                      trace = TRUE)

#check model convergence
glm_ridge$convergence

#check the coefficient dimensions
dim(coef(glm_ridge))

#check the range of estimated coefficients
range(coef(glm_ridge))

#check the largest absolute coefficient
max(abs(coef(glm_ridge)))

#check that all coefficients are finite
all(is.finite(coef(glm_ridge)))

#compare coefficient magnitudes
coefficient_comparison <- data.frame(
  Model = c("Unregularised", "Regularised"),
  Min = c(min(coef(glm_model)),
          min(coef(glm_ridge))),
  Max = c(max(coef(glm_model)),
          max(coef(glm_ridge))),
  Max_Absolute = c(max(abs(coef(glm_model))),
                   max(abs(coef(glm_ridge))))
)

round(coefficient_comparison[, -1], 4)
print(coefficient_comparison)

#identify coefficients affected by separation
problem_vars <- c("application_mode.Other",
                  "mother_s_occupation.90",
                  "father_s_occupation.90",
                  "mother_s_occupation.191")

#compare the enrolled coefficients
rbind(
  Unregularised = coef(glm_model)["Enrolled", problem_vars],
  Regularised = coef(glm_ridge)["Enrolled", problem_vars]
)

#use the same five stratified folds for all four models
set.seed(42)

#create stratified cross-validation folds
cv_folds <- caret::createFolds(train_data$target,
                               k = 5,
                               list = TRUE)

#check the number of observations in each fold
sapply(cv_folds, length)

#check the total number of observations
sum(sapply(cv_folds, length))

#define regularisation values
decay_values <- c(0, 0.01, 0.1, 1, 10)

#repeat preprocessing within each fold to avoid validation data leakage
prepare_fold <- function(fold_train, fold_valid) {
  
  #identify categorical predictors
  factor_names <- names(fold_train)[
    sapply(fold_train, is.factor)
  ]
  
  factor_names <- setdiff(factor_names, "target")
  
  #group rare categories using fold training data
  for (variable in factor_names) {
    
    training_values <- as.character(fold_train[[variable]])
    validation_values <- as.character(fold_valid[[variable]])
    
    counts <- table(training_values)
    common_levels <- names(counts[counts >= 10])
    
    training_values[
      !training_values %in% common_levels
    ] <- "Other"
    
    validation_values[
      !validation_values %in% common_levels
    ] <- "Other"
    
    #handle previously unseen categories
    if (!"Other" %in% training_values) {
      validation_values[validation_values == "Other"] <-
        names(which.max(counts))
    }
    
    fold_train[[variable]] <- factor(training_values)
    
    fold_valid[[variable]] <- factor(
      validation_values,
      levels = levels(fold_train[[variable]])
    )
  }
  
  #remove constant predictors
  constant_vars <- names(fold_train)[
    sapply(fold_train, function(x) length(unique(x)) <= 1)
  ]
  
  fold_train <- fold_train[
    , !names(fold_train) %in% constant_vars
  ]
  
  fold_valid <- fold_valid[
    , !names(fold_valid) %in% constant_vars
  ]
  
  #dummy variable encoding
  encoder <- caret::dummyVars(target ~ .,
                              data = fold_train,
                              fullRank = TRUE)
  
  x_train <- stats::predict(encoder, newdata = fold_train)
  x_valid <- stats::predict(encoder, newdata = fold_valid)
  
  #remove zero-variance columns
  zero <- apply(x_train, 2, var) == 0
  
  x_train <- x_train[, !zero, drop = FALSE]
  x_valid <- x_valid[, !zero, drop = FALSE]
  
  #standardisation using fold training statistics
  means <- colMeans(x_train)
  sds <- apply(x_train, 2, sd)
  
  x_train <- scale(x_train, center = means, scale = sds)
  x_valid <- scale(x_valid, center = means, scale = sds)
  
  #prepare data frames
  model_train <- data.frame(target = fold_train$target,
                            x_train)
  
  model_valid <- data.frame(target = fold_valid$target,
                            x_valid)
  
  #identify linear dependencies
  design <- model.matrix(target ~ ., data = model_train)
  
  combos <- caret::findLinearCombos(design)
  
  redundant <- colnames(design)[combos$remove]
  
  #remove redundant columns
  model_train <- model_train[
    , !names(model_train) %in% redundant
  ]
  
  model_valid <- model_valid[
    , !names(model_valid) %in% redundant
  ]
  
  #return the processed datasets
  return(list(train = model_train,
              valid = model_valid))
}

#store cross-validation results
cv_results <- data.frame()

#repeat the process for each fold
for (i in seq_along(cv_folds)) {
  
  #create fold training and validation datasets
  fold_train <- train_data[-cv_folds[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  #preprocess both datasets
  processed <- prepare_fold(fold_train, fold_valid)
  
  #test each regularisation value
  for (d in decay_values) {
    
    #fit multinomial logistic regression
    model <- multinom(target ~ .,
                      data = processed$train,
                      decay = d,
                      maxit = 2000,
                      MaxNWts = 10000,
                      trace = FALSE)
    
    #predict validation classes
    predictions <- stats::predict(model,
                                  newdata = processed$valid)
    
    #calculate validation accuracy
    accuracy <- mean(
      predictions == processed$valid$target
    )
    
    #predict validation probabilities
    probabilities <- stats::predict(model,
                                    newdata = processed$valid,
                                    type = "probs")
    
    #extract probabilities of the true classes
    true_columns <- match(processed$valid$target,
                          colnames(probabilities))
    
    true_probs <- probabilities[
      cbind(seq_len(nrow(probabilities)), true_columns)
    ]
    
    #calculate multiclass log loss
    log_loss <- -mean(log(pmax(true_probs, 1e-15)))
    
    #store results
    cv_results <- rbind(
      cv_results,
      data.frame(Fold = i,
                 Decay = d,
                 Accuracy = accuracy,
                 Log_Loss = log_loss,
                 Convergence = model$convergence)
    )
    
    #display progress
    cat("Fold:", i,
        "| Decay:", d,
        "| Accuracy:", round(accuracy, 4),
        "| Log loss:", round(log_loss, 4), "\n")
  }
}

#display individual cross-validation results
cv_results

#check convergence across all models
table(cv_results$Convergence)
stopifnot(all(cv_results$Convergence == 0))

#calculate average validation performance
cv_summary <- aggregate(
  cbind(Accuracy, Log_Loss) ~ Decay,
  data = cv_results,
  FUN = mean
)

#convert accuracy to percentages
cv_summary$Accuracy <- cv_summary$Accuracy * 100

#display the summary
print(cv_summary)

#identify the best regularisation value
best_decay <- cv_summary$Decay[
  which.min(cv_summary$Log_Loss)
]

best_decay

#plot cross-validation accuracy
png("plots/glm_cv_accuracy.png", width = 1800, height = 1200, res = 180)
plot(seq_along(decay_values),
     cv_summary$Accuracy,
     type = "b",
     pch = 19,
     col = "deeppink",
     lwd = 2,
     xaxt = "n",
     main = "Cross-Validation Accuracy",
     xlab = "Decay Parameter",
     ylab = "Mean Validation Accuracy (%)")

axis(1,
     at = seq_along(decay_values),
     labels = decay_values)

#highlight the optimal decay
abline(v = which(decay_values == best_decay),
       col = "lightsalmon",
       lty = 2)
dev.off()

#plot cross-validation log loss
png("plots/glm_cv_log_loss.png", width = 1800, height = 1200, res = 180)
plot(seq_along(decay_values),
     cv_summary$Log_Loss,
     type = "b",
     pch = 19,
     col = "deeppink",
     lwd = 2,
     xaxt = "n",
     main = "Cross-Validation Log Loss",
     xlab = "Decay Parameter",
     ylab = "Mean Validation Log Loss")

axis(1,
     at = seq_along(decay_values),
     labels = decay_values)

#highlight the optimal decay
abline(v = which(decay_values == best_decay),
       col = "lightsalmon",
       lty = 2)
dev.off()

#fit the final multinomial logistic regression model
set.seed(42)

glm_final <- multinom(target ~ .,
                      data = train_glm,
                      decay = best_decay,
                      maxit = 2000,
                      MaxNWts = 10000,
                      trace = TRUE)

#check convergence
glm_final$convergence

#check coefficient dimensions
dim(coef(glm_final))

#check the coefficient range
range(coef(glm_final))

#check the maximum absolute coefficient
max(abs(coef(glm_final)))

#check that all coefficients are finite
all(is.finite(coef(glm_final)))

#compare the three multinomial regression models
glm_comparison <- data.frame(
  Model = c("Unregularised",
            "Initial Regularised",
            "Selected Regularised"),
  
  Decay = c(0, 0.1, best_decay),
  
  Min_Coefficient = c(min(coef(glm_model)),
                      min(coef(glm_ridge)),
                      min(coef(glm_final))),
  
  Max_Coefficient = c(max(coef(glm_model)),
                      max(coef(glm_ridge)),
                      max(coef(glm_final))),
  
  Max_Absolute = c(max(abs(coef(glm_model))),
                   max(abs(coef(glm_ridge))),
                   max(abs(coef(glm_final))))
)

print(glm_comparison)

#save cross-validation results
write.csv(cv_results,
          "results/glm_cv_results.csv",
          row.names = FALSE)

#save cross-validation summary
write.csv(cv_summary,
          "results/glm_cv_summary.csv",
          row.names = FALSE)

#save coefficient comparison
write.csv(glm_comparison,
          "results/glm_coefficient_comparison.csv",
          row.names = FALSE)

# 10. Random Forest 
# Fit a forest of decision trees and tune the number of predictors considered at each split.

#load required package
library(randomForest)

#set seed for reproducibility
set.seed(42)

#calculate the default mtry value
default_mtry <- floor(sqrt(ncol(train_glm) - 1))

default_mtry

#fit the initial random forest model
rf_model <- randomForest(target ~ .,
                         data = train_glm,
                         ntree = 300,
                         mtry = default_mtry,
                         importance = TRUE)

#display the model results
print(rf_model)

#display the final out-of-bag error
tail(rf_model$err.rate, 1)

#display the out-of-bag confusion matrix
rf_model$confusion

#plot the out-of-bag error
png("plots/rf_oob_error.png", width = 1800, height = 1200, res = 180)
plot(rf_model,
     col = c("black", "deeppink", "lightsalmon", "pink"),
     lwd = 2,
     main = "Random Forest Out-of-Bag Error")

#add the legend
legend("topright",
       legend = c("Overall", "Dropout",
                  "Enrolled", "Graduate"),
       col = c("black", "deeppink",
               "lightsalmon", "pink"),
       lty = 1,
       cex = 0.8)
dev.off()

#extract variable importance
rf_importance <- importance(rf_model)

rf_importance

#random forest hyperparameter tuning
set.seed(42)

#define candidate mtry values
mtry_values <- c(5, 10, 15, 20, 30)

#store cross-validation results
rf_cv_results <- data.frame()

#repeat the process for each fold
for (i in seq_along(cv_folds)) {
  
  #create fold training and validation datasets
  fold_train <- train_data[-cv_folds[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  #preprocess both datasets
  processed <- prepare_fold(fold_train, fold_valid)
  
  #test each mtry value
  for (m in mtry_values) {
    
    #fit the random forest model
    model <- randomForest(
      target ~ .,
      data = processed$train,
      ntree = 300,
      mtry = m,
      importance = FALSE
    )
    
    #predict validation classes
    predictions <- stats::predict(
      model,
      newdata = processed$valid
    )
    
    #calculate validation accuracy
    accuracy <- mean(
      predictions == processed$valid$target
    )
    
    #calculate the confusion matrix
    cm <- caret::confusionMatrix(
      predictions,
      processed$valid$target
    )
    
    #calculate macro f1-score
    macro_f1 <- mean(cm$byClass[, "F1"])
    
    #calculate class-specific recall
    recall <- cm$byClass[, "Sensitivity"]
    
    #store the results
    rf_cv_results <- rbind(
      rf_cv_results,
      data.frame(
        Fold = i,
        Mtry = m,
        Accuracy = accuracy,
        Macro_F1 = macro_f1,
        Dropout_Recall = recall[1],
        Enrolled_Recall = recall[2],
        Graduate_Recall = recall[3]
      )
    )
    
    #display progress
    cat("Fold:", i,
        "| Mtry:", m,
        "| Accuracy:", round(accuracy, 4),
        "| Macro F1:", round(macro_f1, 4), "\n")
  }
}

#summarise the cross-validation results
rf_cv_summary <- aggregate(
  cbind(Accuracy,
        Macro_F1,
        Dropout_Recall,
        Enrolled_Recall,
        Graduate_Recall) ~ Mtry,
  data = rf_cv_results,
  FUN = mean
)

#convert the results to percentages
rf_cv_summary[, -1] <- rf_cv_summary[, -1] * 100

#display the results
round(rf_cv_summary, 2)

#identify the best mtry using macro f1-score
best_mtry <- rf_cv_summary$Mtry[
  which.max(rf_cv_summary$Macro_F1)
]

best_mtry

#plot cross-validation accuracy and macro f1-score
png("plots/rf_hyperparameter_tuning.png", width = 1800, height = 1200, res = 180)
plot(rf_cv_summary$Mtry,
     rf_cv_summary$Accuracy,
     type = "b",
     pch = 19,
     col = "deeppink",
     lwd = 2,
     ylim = range(c(rf_cv_summary$Accuracy,
                    rf_cv_summary$Macro_F1)),
     main = "Random Forest Hyperparameter Tuning",
     xlab = "Mtry",
     ylab = "Performance (%)")

#add macro f1-score
lines(rf_cv_summary$Mtry,
      rf_cv_summary$Macro_F1,
      type = "b",
      pch = 19,
      col = "lightsalmon",
      lwd = 2)

#highlight the selected mtry
abline(v = best_mtry,
       col = "grey",
       lty = 2)

#add the legend
legend("bottomright",
       legend = c("Accuracy", "Macro F1"),
       col = c("deeppink", "lightsalmon"),
       lty = 1,
       pch = 19,
       cex = 0.8)
dev.off()

#fit the final random forest model
set.seed(42)

rf_final <- randomForest(target ~ .,
                         data = train_glm,
                         ntree = 300,
                         mtry = best_mtry,
                         importance = TRUE)

#display the final model
print(rf_final)

#display the final out-of-bag error
tail(rf_final$err.rate, 1)

#calculate the out-of-bag accuracy
rf_oob_accuracy <- 1 - tail(rf_final$err.rate[, "OOB"], 1)

rf_oob_accuracy * 100

#display the final out-of-bag confusion matrix
rf_final$confusion

#compare the initial and final random forest models
rf_comparison <- data.frame(
  Model = c("Initial Random Forest",
            "Final Random Forest"),
  
  Mtry = c(default_mtry, best_mtry),
  
  Trees = c(rf_model$ntree, rf_final$ntree),
  
  OOB_Error = c(tail(rf_model$err.rate[, "OOB"], 1),
                tail(rf_final$err.rate[, "OOB"], 1))
)

#calculate out-of-bag accuracy
rf_comparison$OOB_Accuracy <-
  (1 - rf_comparison$OOB_Error) * 100

#convert error rates to percentages
rf_comparison$OOB_Error <- rf_comparison$OOB_Error * 100

#display the model comparison
print(rf_comparison)

#extract final variable importance
rf_final_importance <- importance(rf_final, type = 1)

#select the 15 most important predictors
top_final_importance <- sort(rf_final_importance[, 1],
                             decreasing = TRUE)[1:15]

#save the variable importance plot
png("plots/rf_final_importance.png",
    width = 1800,
    height = 1200,
    res = 150)

#adjust plot margins
par(mar = c(5, 20, 4, 2))

#plot the most important predictors
barplot(rev(top_final_importance),
        horiz = TRUE,
        las = 1,
        col = "deeppink",
        border = NA,
        cex.names = 0.8,
        main = "Final Random Forest Variable Importance",
        xlab = "Mean Decrease Accuracy")

#close the graphics device
dev.off()

#display the most important predictors
print(top_final_importance)

#save cross-validation results
write.csv(rf_cv_results,
          "results/rf_cv_results.csv",
          row.names = FALSE)

#save cross-validation summary
write.csv(rf_cv_summary,
          "results/rf_cv_summary.csv",
          row.names = FALSE)

#save the model comparison
write.csv(rf_comparison,
          "results/rf_model_comparison.csv",
          row.names = FALSE)

#save variable importance
write.csv(rf_final_importance,
          "results/rf_variable_importance.csv")

# 11. Support Vector Machine
# Fit a radial kernel SVM and select cost and gamma using validation Macro F1.

#load required package
library(e1071)

#set seed for reproducibility
set.seed(42)

#calculate the default gamma value
default_gamma <- 1 / (ncol(train_glm) - 1)

default_gamma

#fit the initial svm model
svm_model <- svm(target ~ .,
                 data = train_glm,
                 type = "C-classification",
                 kernel = "radial",
                 cost = 1,
                 gamma = default_gamma,
                 scale = FALSE,
                 probability = TRUE)

#display the model summary
summary(svm_model)

#check the total number of support vectors
svm_model$tot.nSV

#check the number of support vectors per class
svm_model$nSV

#check the class labels
svm_model$levels

#predict the training outcomes
svm_train_pred <- stats::predict(svm_model,
                                 newdata = train_glm)

#calculate the training confusion matrix
svm_train_cm <- caret::confusionMatrix(
  svm_train_pred,
  train_glm$target
)

#display the confusion matrix
svm_train_cm

#calculate training accuracy
svm_train_accuracy <- mean(
  svm_train_pred == train_glm$target
)

svm_train_accuracy * 100

#calculate training macro f1-score
svm_train_macro_f1 <- mean(
  svm_train_cm$byClass[, "F1"]
)

svm_train_macro_f1 * 100

#svm hyperparameter tuning
set.seed(42)

#define candidate hyperparameters
cost_values <- c(0.1, 1, 10)
gamma_values <- c(0.001, 0.01, 0.1)

#create combinations of cost and gamma
svm_grid <- expand.grid(
  Cost = cost_values,
  Gamma = gamma_values
)

svm_grid

#store cross-validation results
svm_cv_results <- data.frame()

#repeat the process for each fold
for (i in seq_along(cv_folds)) {
  
  #create fold training and validation datasets
  fold_train <- train_data[-cv_folds[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  #preprocess both datasets
  processed <- prepare_fold(fold_train, fold_valid)
  
  #test each hyperparameter combination
  for (j in seq_len(nrow(svm_grid))) {
    
    #extract the hyperparameters
    c_value <- svm_grid$Cost[j]
    g_value <- svm_grid$Gamma[j]
    
    #fit the svm model
    model <- svm(
      target ~ .,
      data = processed$train,
      type = "C-classification",
      kernel = "radial",
      cost = c_value,
      gamma = g_value,
      scale = FALSE,
      probability = FALSE
    )
    
    #predict validation classes
    predictions <- stats::predict(
      model,
      newdata = processed$valid
    )
    
    #calculate validation accuracy
    accuracy <- mean(
      predictions == processed$valid$target
    )
    
    #calculate the confusion matrix
    cm <- caret::confusionMatrix(
      predictions,
      processed$valid$target
    )
    
    #calculate class-specific f1-scores
    f1_scores <- cm$byClass[, "F1"]
    
    #handle undefined f1-scores
    f1_scores[is.na(f1_scores)] <- 0
    
    #calculate macro f1-score
    macro_f1 <- mean(f1_scores)
    
    #calculate class-specific recall
    recall <- cm$byClass[, "Sensitivity"]
    
    #store the results
    svm_cv_results <- rbind(
      svm_cv_results,
      data.frame(
        Fold = i,
        Cost = c_value,
        Gamma = g_value,
        Accuracy = accuracy,
        Macro_F1 = macro_f1,
        Dropout_Recall = recall[1],
        Enrolled_Recall = recall[2],
        Graduate_Recall = recall[3]
      )
    )
    
    #display progress
    cat("Fold:", i,
        "| Cost:", c_value,
        "| Gamma:", g_value,
        "| Accuracy:", round(accuracy, 4),
        "| Macro F1:", round(macro_f1, 4), "\n")
  }
}

#summarise cross-validation results
svm_cv_summary <- aggregate(
  cbind(Accuracy,
        Macro_F1,
        Dropout_Recall,
        Enrolled_Recall,
        Graduate_Recall) ~ Cost + Gamma,
  data = svm_cv_results,
  FUN = mean
)

#convert performance metrics to percentages
svm_cv_summary[, -(1:2)] <-
  svm_cv_summary[, -(1:2)] * 100

#sort the results by macro f1-score
svm_cv_summary <- svm_cv_summary[
  order(svm_cv_summary$Macro_F1,
        decreasing = TRUE), ]

#display the results
round(svm_cv_summary, 4)

#identify the best hyperparameter combination
best_svm <- svm_cv_summary[1, ]

print(best_svm)

#extract the selected hyperparameters
best_cost <- best_svm$Cost
best_gamma <- best_svm$Gamma

best_cost
best_gamma

#check that all 45 models were evaluated
nrow(svm_cv_results)

#create a matrix of macro f1-scores
svm_f1_matrix <- xtabs(
  Macro_F1 ~ Cost + Gamma,
  data = svm_cv_summary
)

#plot the hyperparameter comparison
barplot(svm_f1_matrix,
        beside = TRUE,
        col = c("deeppink", "lightsalmon", "pink"),
        main = "SVM Hyperparameter Tuning",
        xlab = "Gamma",
        ylab = "Mean Validation Macro F1 (%)",
        ylim = c(0, 100),
        legend.text = paste("Cost =", cost_values),
        args.legend = list(x = "topright",
                           cex = 0.8))

#fit the final svm model
set.seed(42)

svm_final <- svm(target ~ .,
                 data = train_glm,
                 type = "C-classification",
                 kernel = "radial",
                 cost = best_cost,
                 gamma = best_gamma,
                 scale = FALSE,
                 probability = TRUE)

#display the final model summary
summary(svm_final)

#check the total number of support vectors
svm_final$tot.nSV

#calculate the percentage of support vectors
svm_final$tot.nSV / nrow(train_glm) * 100

#check the number of support vectors per class
svm_final$nSV

#check the selected hyperparameters
svm_final$cost
svm_final$gamma

#predict the training outcomes
svm_final_train_pred <- stats::predict(
  svm_final,
  newdata = train_glm
)

#calculate the training confusion matrix
svm_final_train_cm <- caret::confusionMatrix(
  svm_final_train_pred,
  train_glm$target
)

svm_final_train_cm

#calculate training accuracy
svm_final_train_accuracy <- mean(
  svm_final_train_pred == train_glm$target
)

svm_final_train_accuracy * 100

#calculate training macro f1-score
svm_final_f1 <- svm_final_train_cm$byClass[, "F1"]

#handle undefined f1-scores
svm_final_f1[is.na(svm_final_f1)] <- 0

svm_final_train_macro_f1 <- mean(svm_final_f1)

svm_final_train_macro_f1 * 100

#compare the initial and final svm models
svm_comparison <- data.frame(
  Model = c("Initial SVM", "Final SVM"),
  
  Cost = c(svm_model$cost,
           svm_final$cost),
  
  Gamma = c(svm_model$gamma,
            svm_final$gamma),
  
  Support_Vectors = c(svm_model$tot.nSV,
                      svm_final$tot.nSV),
  
  Training_Accuracy = c(svm_train_accuracy,
                        svm_final_train_accuracy) * 100,
  
  Training_Macro_F1 = c(svm_train_macro_f1,
                        svm_final_train_macro_f1) * 100
)

#display the model comparison
print(svm_comparison)

#save the svm hyperparameter tuning plot
png("plots/svm_hyperparameter_tuning.png",
    width = 1800,
    height = 1200,
    res = 200)

barplot(svm_f1_matrix,
        beside = TRUE,
        col = c("deeppink", "lightsalmon", "pink"),
        main = "SVM Hyperparameter Tuning",
        xlab = "Gamma",
        ylab = "Mean Validation Macro F1 (%)",
        ylim = c(0, 100),
        legend.text = paste("Cost =", cost_values),
        args.legend = list(x = "topright",
                           cex = 0.8))

dev.off()

#save cross-validation results
write.csv(svm_cv_results,
          "results/svm_cv_results.csv",
          row.names = FALSE)

#save cross-validation summary
write.csv(svm_cv_summary,
          "results/svm_cv_summary.csv",
          row.names = FALSE)

#save the model comparison
write.csv(svm_comparison,
          "results/svm_model_comparison.csv",
          row.names = FALSE)

# 12. Deep Neural Network 
# Compare two hidden-layer architectures, investigate overfitting and test dropout regularisation.

#select the Python environment before loading keras
library(reticulate)
use_virtualenv(Sys.getenv("STUDENT_DNN_ENV", unset = "student-dnn"),
               required = TRUE)

#load keras after selecting the Python environment
library(keras3)

#select tensorflow backend
use_backend("tensorflow")

#set seed for reproducibility
set.seed(42)
keras3::set_random_seed(42)

#prepare the training predictors
dnn_train_x <- as.matrix(
  train_glm[, -1]
)

#identify the outcome classes
dnn_classes <- levels(train_glm$target)

dnn_classes

#convert training labels to numerical values
dnn_train_labels <- as.integer(train_glm$target) - 1

#check numerical class labels
table(dnn_train_labels)

#one-hot encode the response variable
dnn_train_y <- to_categorical(
  dnn_train_labels,
  num_classes = 3
)

#check the dimensions
dim(dnn_train_x)
dim(dnn_train_y)

#check the encoded response
head(dnn_train_y)

#check that each observation belongs to one class
all(rowSums(dnn_train_y) == 1)

#construct the deep neural network
dnn_model <- keras_model_sequential(
  input_shape = c(ncol(dnn_train_x))
) |>
  layer_dense(units = 64,
              activation = "relu") |>
  layer_dense(units = 32,
              activation = "relu") |>
  layer_dense(units = 3,
              activation = "softmax")

#display the neural network architecture
summary(dnn_model)

#compile the neural network
dnn_model |> compile(
  optimizer = optimizer_adam(
    learning_rate = 0.001
  ),
  loss = "categorical_crossentropy",
  metrics = c("accuracy")
)

#create a function to construct and compile the neural network
build_dnn <- function(input_size, hidden1, hidden2) {
  
  model <- keras_model_sequential(
    input_shape = c(input_size)
  ) |>
    layer_dense(units = hidden1,
                activation = "relu") |>
    layer_dense(units = hidden2,
                activation = "relu") |>
    layer_dense(units = 3,
                activation = "softmax")
  
  model |> compile(
    optimizer = optimizer_adam(
      learning_rate = 0.001
    ),
    loss = "categorical_crossentropy",
    metrics = c("accuracy")
  )
  
  return(model)
}

#deep neural network hyperparameter tuning
set.seed(42)

#define candidate architectures
dnn_grid <- data.frame(
  Hidden1 = c(32, 64),
  Hidden2 = c(16, 32)
)

#store cross-validation results
dnn_cv_results <- data.frame()

#store training and validation histories
dnn_histories <- list()

#repeat the process for each fold
for (i in seq_along(cv_folds)) {
  
  fold_train <- train_data[-cv_folds[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  #preprocess both datasets
  processed <- prepare_fold(fold_train, fold_valid)
  
  #prepare input matrices
  x_train <- as.matrix(processed$train[, -1])
  x_valid <- as.matrix(processed$valid[, -1])
  
  #one-hot encode the outcomes
  y_train <- to_categorical(
    match(processed$train$target, dnn_classes) - 1,
    num_classes = 3
  )
  
  y_valid <- to_categorical(
    match(processed$valid$target, dnn_classes) - 1,
    num_classes = 3
  )
  
  #test each architecture
  for (j in seq_len(nrow(dnn_grid))) {
    
    keras3::set_random_seed(42 + i)
    
    model <- build_dnn(
      ncol(x_train),
      dnn_grid$Hidden1[j],
      dnn_grid$Hidden2[j]
    )
    
    #train the neural network
    history <- model |> fit(
      x_train,
      y_train,
      epochs = 30,
      batch_size = 32,
      validation_data = list(x_valid, y_valid),
      verbose = 0
    )
    
    #store the learning history
    dnn_histories[[paste(i, j, sep = "_")]] <- history
    
    #predict validation probabilities
    probabilities <- predict(
      model,
      x_valid,
      verbose = 0
    )
    
    #convert probabilities to predicted classes
    predictions <- factor(
      dnn_classes[max.col(probabilities,
                          ties.method = "first")],
      levels = dnn_classes
    )
    
    #calculate performance metrics
    cm <- caret::confusionMatrix(
      predictions,
      processed$valid$target
    )
    
    f1_scores <- cm$byClass[, "F1"]
    f1_scores[is.na(f1_scores)] <- 0
    
    recall <- cm$byClass[, "Sensitivity"]
    
    #store the results
    dnn_cv_results <- rbind(
      dnn_cv_results,
      data.frame(
        Fold = i,
        Hidden1 = dnn_grid$Hidden1[j],
        Hidden2 = dnn_grid$Hidden2[j],
        Accuracy = mean(
          predictions == processed$valid$target
        ),
        Macro_F1 = mean(f1_scores),
        Dropout_Recall = recall[1],
        Enrolled_Recall = recall[2],
        Graduate_Recall = recall[3]
      )
    )
    
    cat("Fold:", i,
        "| Architecture:",
        dnn_grid$Hidden1[j],
        dnn_grid$Hidden2[j],
        "| Accuracy:",
        round(mean(predictions ==
                     processed$valid$target), 4),
        "| Macro F1:",
        round(mean(f1_scores), 4), "\n")
  }
}

#summarise cross-validation results
dnn_cv_summary <- aggregate(
  cbind(Accuracy,
        Macro_F1,
        Dropout_Recall,
        Enrolled_Recall,
        Graduate_Recall) ~ Hidden1 + Hidden2,
  data = dnn_cv_results,
  FUN = mean
)

#convert performance metrics to percentages
dnn_cv_summary[, -(1:2)] <-
  dnn_cv_summary[, -(1:2)] * 100

#display cross-validation results
round(dnn_cv_summary, 2)

#select the architecture with the highest macro f1-score
best_dnn <- dnn_cv_summary[
  which.max(dnn_cv_summary$Macro_F1), ]

print(best_dnn)

#check the number of completed model fits
nrow(dnn_cv_results)

#identify the selected architecture
best_architecture <- which(
  dnn_grid$Hidden1 == best_dnn$Hidden1 &
    dnn_grid$Hidden2 == best_dnn$Hidden2
)

#extract the learning history from the first fold
selected_history <- dnn_histories[[
  paste(1, best_architecture, sep = "_")
]]

#extract training and validation loss
training_loss <- selected_history$metrics$loss
validation_loss <- selected_history$metrics$val_loss

#plot the learning curves
png("plots/dnn_initial_learning_curves.png", width = 1800, height = 1200, res = 180)
plot(training_loss,
     type = "l",
     col = "deeppink",
     lwd = 2,
     ylim = range(c(training_loss, validation_loss)),
     main = "Initial DNN Learning Curves (Fold 1)",
     xlab = "Epoch",
     ylab = "Categorical Cross-Entropy")

lines(validation_loss,
      col = "lightsalmon",
      lwd = 2)

legend("topright",
       legend = c("Training Loss", "Validation Loss"),
       col = c("deeppink", "lightsalmon"),
       lty = 1,
       lwd = 2,
       cex = 0.8)
dev.off()
#fit the initial neural network using the selected architecture
keras3::set_random_seed(42)

dnn_final <- build_dnn(
  ncol(dnn_train_x),
  best_dnn$Hidden1,
  best_dnn$Hidden2
)

#display the final architecture
summary(dnn_final)

#train using the complete training dataset
dnn_final_history <- dnn_final |> fit(
  dnn_train_x,
  dnn_train_y,
  epochs = 30,
  batch_size = 32,
  verbose = 2
)

#predict training probabilities
dnn_train_probs <- predict(
  dnn_final,
  dnn_train_x,
  verbose = 0
)

#convert probabilities to predicted classes
dnn_train_pred <- factor(
  dnn_classes[max.col(dnn_train_probs,
                      ties.method = "first")],
  levels = dnn_classes
)

#calculate the training confusion matrix
dnn_train_cm <- caret::confusionMatrix(
  dnn_train_pred,
  train_glm$target
)

dnn_train_cm

#calculate training accuracy
dnn_train_accuracy <- mean(
  dnn_train_pred == train_glm$target
)

dnn_train_accuracy * 100

#calculate training macro f1-score
dnn_f1 <- dnn_train_cm$byClass[, "F1"]
dnn_f1[is.na(dnn_f1)] <- 0

dnn_train_macro_f1 <- mean(dnn_f1)

dnn_train_macro_f1 * 100

dnn_initial_train_accuracy <- dnn_train_accuracy
dnn_initial_train_macro_f1 <- dnn_train_macro_f1

#save cross-validation results
write.csv(dnn_cv_results,
          "results/dnn_cv_results.csv",
          row.names = FALSE)

write.csv(dnn_cv_summary,
          "results/dnn_cv_summary.csv",
          row.names = FALSE)

#check whether any original predictor records appear in both sets
predictor_names <- setdiff(names(train_data), "target")

train_keys <- do.call(
  paste,
  c(train_data[, predictor_names], sep = "|")
)

test_keys <- do.call(
  paste,
  c(test_data[, predictor_names], sep = "|")
)

sum(test_keys %in% train_keys)
stopifnot(sum(test_keys %in% train_keys) == 0)

#add dropout to reduce overfitting and use fewer training epochs
build_regularised_dnn <- function(input_size) {
  
  model <- keras_model_sequential(
    input_shape = c(input_size)
  ) |>
    layer_dense(units = 64,
                activation = "relu") |>
    layer_dropout(rate = 0.3) |>
    layer_dense(units = 32,
                activation = "relu") |>
    layer_dropout(rate = 0.3) |>
    layer_dense(units = 3,
                activation = "softmax")
  
  model |> compile(
    optimizer = optimizer_adam(
      learning_rate = 0.001
    ),
    loss = "categorical_crossentropy",
    metrics = c("accuracy")
  )
  
  return(model)
}

#regularised neural network cross-validation
dnn_reg_cv <- data.frame()
dnn_reg_histories <- list()

for (i in seq_along(cv_folds)) {
  
  keras3::set_random_seed(42 + i)
  
  #prepare fold datasets
  fold_train <- train_data[-cv_folds[[i]], ]
  fold_valid <- train_data[cv_folds[[i]], ]
  
  processed <- prepare_fold(fold_train, fold_valid)
  
  x_train <- as.matrix(processed$train[, -1])
  x_valid <- as.matrix(processed$valid[, -1])
  
  y_train <- to_categorical(
    match(processed$train$target, dnn_classes) - 1,
    num_classes = 3
  )
  
  y_valid <- to_categorical(
    match(processed$valid$target, dnn_classes) - 1,
    num_classes = 3
  )
  
  #construct the regularised model
  model <- build_regularised_dnn(ncol(x_train))
  
  #train the model
  history <- model |> fit(
    x_train,
    y_train,
    epochs = 15,
    batch_size = 32,
    validation_data = list(x_valid, y_valid),
    verbose = 0
  )
  
  dnn_reg_histories[[i]] <- history
  
  #predict validation probabilities
  probabilities <- predict(model,
                           x_valid,
                           verbose = 0)
  
  #convert probabilities to classes
  predictions <- factor(
    dnn_classes[max.col(probabilities,
                        ties.method = "first")],
    levels = dnn_classes
  )
  
  #calculate performance metrics
  cm <- caret::confusionMatrix(
    predictions,
    processed$valid$target
  )
  
  f1_scores <- cm$byClass[, "F1"]
  f1_scores[is.na(f1_scores)] <- 0
  
  recall <- cm$byClass[, "Sensitivity"]
  
  #store cross-validation results
  dnn_reg_cv <- rbind(
    dnn_reg_cv,
    data.frame(
      Fold = i,
      Accuracy = mean(
        predictions == processed$valid$target
      ),
      Macro_F1 = mean(f1_scores),
      Dropout_Recall = recall[1],
      Enrolled_Recall = recall[2],
      Graduate_Recall = recall[3]
    )
  )
  
  cat("Fold:", i,
      "| Accuracy:", round(mean(predictions ==
                                  processed$valid$target), 4),
      "| Macro F1:", round(mean(f1_scores), 4),
      "\n")
}

#summarise regularised cross-validation results
dnn_reg_summary <- colMeans(
  dnn_reg_cv[, -1]
) * 100

round(dnn_reg_summary, 2)

#compare the neural network configurations
dnn_comparison <- data.frame(
  Model = c("Initial DNN", "Regularised DNN"),
  Epochs = c(30, 15),
  Dropout = c(0, 0.3),
  CV_Accuracy = c(best_dnn$Accuracy,
                  unname(dnn_reg_summary["Accuracy"])),
  CV_Macro_F1 = c(best_dnn$Macro_F1,
                  unname(dnn_reg_summary["Macro_F1"]))
)

print(dnn_comparison)

#select the final neural network configuration
keras3::set_random_seed(42)

if (dnn_reg_summary["Macro_F1"] >= best_dnn$Macro_F1) {
  
  dnn_final <- build_regularised_dnn(
    ncol(dnn_train_x)
  )
  
  final_epochs <- 15
  selected_dnn <- "Regularised DNN"
  
} else {
  
  dnn_final <- build_dnn(
    ncol(dnn_train_x),
    best_dnn$Hidden1,
    best_dnn$Hidden2
  )
  
  final_epochs <- 30
  selected_dnn <- "Initial DNN"
}

#fit the selected neural network
dnn_final_history <- dnn_final |> fit(
  dnn_train_x,
  dnn_train_y,
  epochs = final_epochs,
  batch_size = 32,
  verbose = 2
)

#display the selected configuration
print(selected_dnn)
final_epochs

#calculate final training performance
dnn_train_probs <- predict(
  dnn_final,
  dnn_train_x,
  verbose = 0
)

dnn_train_pred <- factor(
  dnn_classes[max.col(dnn_train_probs,
                      ties.method = "first")],
  levels = dnn_classes
)

dnn_train_cm <- caret::confusionMatrix(
  dnn_train_pred,
  train_glm$target
)

dnn_train_accuracy <- mean(
  dnn_train_pred == train_glm$target
)

dnn_train_accuracy * 100

#calculate macro f1 for the selected network rather than the initial network
dnn_f1 <- dnn_train_cm$byClass[, "F1"]
dnn_f1[is.na(dnn_f1)] <- 0
dnn_train_macro_f1 <- mean(dnn_f1)
dnn_train_macro_f1 * 100

#save regularised neural network results
write.csv(dnn_reg_cv,
          "results/dnn_regularised_cv.csv",
          row.names = FALSE)

#save neural network comparison
write.csv(dnn_comparison,
          "results/dnn_model_comparison.csv",
          row.names = FALSE)

#save the regularised network learning curves for the first validation fold
reg_history <- dnn_reg_histories[[1]]
reg_training_loss <- reg_history$metrics$loss
reg_validation_loss <- reg_history$metrics$val_loss

png("plots/dnn_regularised_learning_curves.png", width = 1800,
    height = 1200, res = 180)
plot(reg_training_loss, type = "l", col = "deeppink", lwd = 2,
     ylim = range(c(reg_training_loss, reg_validation_loss)),
     main = "Regularised DNN Learning Curves (Fold 1)",
     xlab = "Epoch", ylab = "Categorical Cross-Entropy")
lines(reg_validation_loss, col = "lightsalmon", lwd = 2)
legend("topright", legend = c("Training Loss", "Validation Loss"),
       col = c("deeppink", "lightsalmon"), lty = 1, lwd = 2, cex = 0.8)
dev.off()

# 13. Final Model Evaluation
# Evaluate all four selected models on the same held-out test observations using common metrics.

#identify the actual test outcomes
actual <- test_glm$target

class_levels <- levels(actual)

#check the test dataset
dim(test_glm)
table(actual)

#check that training and testing predictors match
stopifnot(identical(names(train_glm), names(test_glm)))

#multinomial logistic regression predictions
glm_test_pred <- stats::predict(
  glm_final,
  newdata = test_glm
)

glm_test_probs <- stats::predict(
  glm_final,
  newdata = test_glm,
  type = "probs"
)

#random forest predictions
rf_test_pred <- stats::predict(
  rf_final,
  newdata = test_glm
)

rf_test_probs <- stats::predict(
  rf_final,
  newdata = test_glm,
  type = "prob"
)

#support vector machine predictions
svm_test_pred <- stats::predict(
  svm_final,
  newdata = test_glm
)

svm_probability_pred <- stats::predict(
  svm_final,
  newdata = test_glm,
  probability = TRUE
)

svm_test_probs <- attr(
  svm_probability_pred,
  "probabilities"
)

#prepare neural network test predictors
dnn_test_x <- as.matrix(test_glm[, -1])

#deep neural network probabilities
dnn_test_probs <- predict(
  dnn_final,
  dnn_test_x,
  verbose = 0
)

colnames(dnn_test_probs) <- dnn_classes

#convert neural network probabilities to classes
dnn_test_pred <- factor(
  dnn_classes[max.col(dnn_test_probs,
                      ties.method = "first")],
  levels = class_levels
)

#check the number of predictions
length(glm_test_pred)
length(rf_test_pred)
length(svm_test_pred)
length(dnn_test_pred)

#create a function to evaluate classification models
evaluate_model <- function(model_name, predictions,
                           probabilities, actual) {
  
  #ensure consistent class levels
  predictions <- factor(
    predictions,
    levels = levels(actual)
  )
  
  #calculate the confusion matrix
  cm <- caret::confusionMatrix(
    predictions,
    actual
  )
  
  #extract class-specific metrics
  precision <- cm$byClass[, "Precision"]
  recall <- cm$byClass[, "Sensitivity"]
  f1 <- cm$byClass[, "F1"]
  
  #handle undefined scores
  precision[is.na(precision)] <- 0
  f1[is.na(f1)] <- 0
  
  #align probability columns with the outcome classes
  probabilities <- as.matrix(probabilities)
  probabilities <- probabilities[, levels(actual),
                                 drop = FALSE]
  
  #check probability estimates
  stopifnot(
    nrow(probabilities) == length(actual),
    all(is.finite(probabilities)),
    all(abs(rowSums(probabilities) - 1) < 1e-5)
  )
  
  #extract probabilities of the true outcomes
  true_probs <- probabilities[
    cbind(seq_along(actual),
          as.integer(actual))
  ]
  
  #calculate multiclass log loss
  log_loss <- -mean(log(pmax(true_probs, 1e-15)))
  
  #create a performance summary
  results <- data.frame(
    Model = model_name,
    Accuracy = mean(predictions == actual),
    Error_Rate = mean(predictions != actual),
    Macro_Precision = mean(precision),
    Macro_Recall = mean(recall),
    Macro_F1 = mean(f1),
    Kappa = unname(cm$overall["Kappa"]),
    Log_Loss = log_loss,
    Dropout_Recall = recall[1],
    Enrolled_Recall = recall[2],
    Graduate_Recall = recall[3],
    row.names = NULL
  )
  
  return(list(
    results = results,
    confusion = cm,
    class_metrics = cm$byClass
  ))
}

#evaluate multinomial logistic regression
glm_evaluation <- evaluate_model(
  "Multinomial Logistic Regression",
  glm_test_pred,
  glm_test_probs,
  actual
)

#evaluate random forest
rf_evaluation <- evaluate_model(
  "Random Forest",
  rf_test_pred,
  rf_test_probs,
  actual
)

#evaluate support vector machine
svm_evaluation <- evaluate_model(
  "Support Vector Machine",
  svm_test_pred,
  svm_test_probs,
  actual
)

#evaluate deep neural network
dnn_evaluation <- evaluate_model(
  "Deep Neural Network",
  dnn_test_pred,
  dnn_test_probs,
  actual
)

#combine the performance results
final_results <- rbind(
  glm_evaluation$results,
  rf_evaluation$results,
  svm_evaluation$results,
  dnn_evaluation$results
)

#identify metrics expressed as percentages
percentage_columns <- c(
  "Accuracy",
  "Error_Rate",
  "Macro_Precision",
  "Macro_Recall",
  "Macro_F1",
  "Dropout_Recall",
  "Enrolled_Recall",
  "Graduate_Recall"
)

#convert the relevant metrics to percentages
final_results[, percentage_columns] <-
  final_results[, percentage_columns] * 100

#display the final comparison
print(final_results, digits = 4,
      row.names = FALSE)

#identify the model with the highest accuracy
final_results$Model[
  which.max(final_results$Accuracy)
]

#identify the model with the highest macro f1-score
final_results$Model[
  which.max(final_results$Macro_F1)
]

#identify the model with the highest dropout recall
final_results$Model[
  which.max(final_results$Dropout_Recall)
]

#identify the model with the lowest log loss
final_results$Model[
  which.min(final_results$Log_Loss)
]

#display the glm confusion matrix
glm_evaluation$confusion$table

#display the random forest confusion matrix
rf_evaluation$confusion$table

#display the svm confusion matrix
svm_evaluation$confusion$table

#display the deep neural network confusion matrix
dnn_evaluation$confusion$table

# 14. Final Model Comparison 
# Save comparison plots, confusion matrices and prediction results for the report.

#define short model names
model_names <- c("GLM", "RF", "SVM", "DNN")

#create a matrix of performance metrics
performance_matrix <- rbind(
  final_results$Accuracy,
  final_results$Macro_Precision,
  final_results$Macro_Recall,
  final_results$Macro_F1
)

colnames(performance_matrix) <- model_names

#save the model performance comparison graph
png("plots/final_model_comparison.png",
    width = 2000,
    height = 1200,
    res = 180)

barplot(performance_matrix,
        beside = TRUE,
        col = c("deeppink", "lightsalmon",
                "pink", "gold"),
        border = NA,
        ylim = c(0, 110),
        main = "Final Model Performance Comparison",
        xlab = "Classification Model",
        ylab = "Performance (%)",
        legend.text = c("Accuracy", "Macro Precision",
                        "Macro Recall", "Macro F1"),
        args.legend = list(x = "topright",
                           cex = 0.8))

dev.off()

#create a matrix of class-specific recall
recall_matrix <- rbind(
  final_results$Dropout_Recall,
  final_results$Enrolled_Recall,
  final_results$Graduate_Recall
)

colnames(recall_matrix) <- model_names

#save the class-specific performance graph
png("plots/final_class_recall.png",
    width = 2000,
    height = 1200,
    res = 180)

barplot(recall_matrix,
        beside = TRUE,
        col = c("deeppink", "lightsalmon", "pink"),
        border = NA,
        ylim = c(0, 115),
        main = "Class-Specific Recall by Model",
        xlab = "Classification Model",
        ylab = "Recall (%)",
        legend.text = c("Dropout", "Enrolled", "Graduate"),
        args.legend = list(x = "topright",
                           cex = 0.8))

dev.off()

#save the log loss comparison graph
png("plots/final_log_loss.png",
    width = 1800,
    height = 1200,
    res = 180)

barplot(final_results$Log_Loss,
        names.arg = model_names,
        col = c("deeppink", "lightsalmon",
                "pink", "gold"),
        border = NA,
        main = "Multiclass Log Loss Comparison",
        xlab = "Classification Model",
        ylab = "Log Loss")

dev.off()

#save the final model comparison
write.csv(final_results,
          "results/final_model_comparison.csv",
          row.names = FALSE)

#save the confusion matrices
write.csv(glm_evaluation$confusion$table,
          "results/glm_test_confusion.csv")

write.csv(rf_evaluation$confusion$table,
          "results/rf_test_confusion.csv")

write.csv(svm_evaluation$confusion$table,
          "results/svm_test_confusion.csv")

write.csv(dnn_evaluation$confusion$table,
          "results/dnn_test_confusion.csv")

#save the individual predictions
final_predictions <- data.frame(
  Actual = actual,
  GLM = glm_test_pred,
  RF = rf_test_pred,
  SVM = svm_test_pred,
  DNN = dnn_test_pred
)

write.csv(final_predictions,
          "results/final_test_predictions.csv",
          row.names = FALSE)

# 15. Reproducibility 
# Record the software versions used so that the analysis can be reproduced.
writeLines(capture.output(sessionInfo()), "results/r_session_info.txt")
writeLines(capture.output(reticulate::py_config()), "results/python_config.txt")
print(final_results, digits = 4, row.names = FALSE)
