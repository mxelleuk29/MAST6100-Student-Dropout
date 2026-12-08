# 1. setup
library(readxl)


set.seed(42)

# 2. data importation

student_data <- read_excel("data/student_dropout.xlsx")

View(student_data)

# 3. initial data inspection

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

dim(student_data)

# 4.data cleaning

#check the name and that they correspond 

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

# 5. variables 
# Identify the categories 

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

# convert the into factors

student_clean[categorical_vars]<-
  lapply(student_clean[categorical_vars], as.factor)

str(student_clean)

levels(student_clean$target)

sum(sapply(student_clean, is.factor))

sum(sapply(student_clean, is.numeric))

# 6. exploratory analysis

class_colour <- c("deeppink", "lightsalmon", "pink")

target_counts <- table(student_clean$target)
target_counts

target_percentage <- prop.table(target_counts) * 100
round(target_percentage, 2)

barplot(target_counts,
        col = class_colour,
        main = "Distribution of Students Outcomes",
        xlab = "Student Outcomes",
        ylab = "Number of Students",
        ylim = c(0, 2500))

# summary of age by student 

tapply(student_clean$age_at_enrollment, 
       student_clean$target,
       summary)

boxplot(age_at_enrollment ~ target,
        data = student_clean,
        col = class_colour,
        main = "Age at Enrolment by Student Outcomes",
        xlab = "Student Outcomes",
        ylab = "Age at Enrolment")

#summary of first-semester grades
tapply(student_clean$sem1_grade,
       student_clean$target,
       summary)


boxplot(sem1_grade ~ target,
        data = student_clean,
        col = class_colour,
        main = "First-Semester Grades by Student Outcome",
        xlab = "Student Outcome",
        ylab = "First-Semester Grade")

#summary of approved curricular units
tapply(student_clean$sem1_approved,
       student_clean$target,
       summary)


boxplot(sem1_approved ~ target,
        data = student_clean,
        col = class_colour,
        main = "First-Semester Approved Units by Outcome",
        xlab = "Student Outcome",
        ylab = "Number of Approved Units")

#contingency table for tuition fee status
tuition_table <- table(student_clean$target,
                       student_clean$tuition_fees_up_to_date)

tuition_table

#calculate percentages within each tuition fee status
tuition_prop <- prop.table(tuition_table, margin = 2) * 100
round(tuition_prop, 2)

#stacked barplot of tuition fee status
barplot(tuition_prop,
        col = class_colour,
        main = "Student Outcome by Tuition Fee Status",
        xlab = "Tuition Fees Up to Date",
        ylab = "Percentage of Students",
        names.arg = c("No", "Yes"),
        legend.text = rownames(tuition_prop),
        args.legend = list(x = "topright"),
        ylim = c(0, 125))

# 7. Training and Testing Split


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


original_prop <- prop.table(table(student_clean$target)) * 100
train_prop <- prop.table(table(train_data$target)) * 100
test_prop <- prop.table(table(test_data$target)) * 100


split_comparison <- cbind(original_prop,
                          train_prop,
                          test_prop)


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


# 8. Data Preprocessing


factor_vars <- names(train_data)[sapply(train_data, is.factor)]


factor_vars <- setdiff(factor_vars, "target")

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

levels_comparison

sum(is.na(train_processed))
sum(is.na(test_processed))

lapply(train_processed[factor_vars], table)

all(sapply(factor_vars, function(x) {
  identical(levels(train_processed[[x]]),
            levels(test_processed[[x]]))
}))

levels_comparison

sum(is.na(train_processed))
sum(is.na(test_processed))

dummy_model <- dummyVars(target ~ .,
                         data = train_processed,
                         fullRank = TRUE)

train_x <- predict(dummy_model,
                   newdata = train_processed)

test_x <- predict(dummy_model,
                  newdata = test_processed)

train_y <- train_processed$target
test_y <- test_processed$target

dim(train_x)
dim(test_x)

colnames(train_x)

sum(is.na(train_x))
sum(is.na(test_x))

identical(colnames(train_x), colnames(test_x))

zero_var <- apply(train_x, 2, var) == 0

names(zero_var)[zero_var]

sum(zero_var)

train_x <- train_x[, !zero_var, drop = FALSE]
test_x <- test_x[, !zero_var, drop = FALSE]

dim(train_x)
dim(test_x)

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







