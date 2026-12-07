library(readxl)


set.seed(42)

#data

student_data <- read_excel("data/student_dropout.xlsx")

View(student_data)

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
