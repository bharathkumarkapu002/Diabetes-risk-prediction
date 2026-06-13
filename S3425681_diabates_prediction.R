# Load required libraries
library(tidyverse)
library(caret)
library(ROCR)
library(corrplot)
library(e1071)
library(class)
library(pROC)

# Loading the dataset
df <- "D:/teesside/diabetes_prediction_dataset.csv"
diabetes_data <- read.csv(df)

# Inspect the dataset
glimpse(diabetes_data)

# Data Cleansing
# Check for missing values
sum(is.na(diabetes_data))

# Replacing "No Info" in smoking history with NA
diabetes_data$smoking_history[diabetes_data$smoking_history == "No Info"] <- NA

# Conversion of categorical variables to factors
diabetes_data$gender <- as.factor(diabetes_data$gender)
diabetes_data$smoking_history <- as.factor(diabetes_data$smoking_history)
diabetes_data$diabetes <- as.factor(diabetes_data$diabetes)
diabetes_data$hypertension <- as.factor(diabetes_data$hypertension)
diabetes_data$heart_disease <- as.factor(diabetes_data$heart_disease)

# Impute missing values for smoking_history
diabetes_data$smoking_history <- as.factor(
  ifelse(is.na(diabetes_data$smoking_history), "unknown", as.character(diabetes_data$smoking_history))
)

# Outlier Detection and Removal
# Using Z-score for numerical variables
numeric_cols <- c("age", "bmi", "HbA1c_level", "blood_glucose_level")
z_scores <- diabetes_data %>%
  select(all_of(numeric_cols)) %>%
  scale()
outliers <- apply(abs(z_scores) > 3, 1, any)  # Identify rows with any outliers
diabetes_data <- diabetes_data[!outliers, ]

# Feature Scaling: Standardization (Z-score Normalization)
diabetes_data[numeric_cols] <- scale(diabetes_data[numeric_cols])

# Principal Component Analysis (PCA)
pca <- prcomp(diabetes_data %>% select(all_of(numeric_cols)), scale. = TRUE)
summary(pca)
diabetes_data_pca <- as.data.frame(pca$x)

# Rename PCA columns to their original categories
diabetes_data_pca <- diabetes_data_pca %>% 
  rename(
    age = PC1,
    bmi = PC2,
    HbA1c_level = PC3,
    blood_glucose_level = PC4
  )

# Combine PCA-transformed columns with the rest of the dataset
diabetes_data <- cbind(diabetes_data %>% select(-all_of(numeric_cols)), diabetes_data_pca)

# Exploratory Data Analysis (EDA)
# Summary statistics
summary(diabetes_data)

# Visualize distribution of numerical features
diabetes_data %>%
  select(age, bmi, HbA1c_level, blood_glucose_level) %>%
  gather(key = "variable", value = "value") %>%
  ggplot(aes(x = value)) +
  geom_histogram(binwidth = 0.5, fill = "skyblue", color = "black") +
  facet_wrap(~variable, scales = "free") +
  theme_minimal() +
  ggtitle("Feature Distribution after PCA")

# Correlation analysis
numeric_data <- diabetes_data %>%
  select(age, bmi, HbA1c_level, blood_glucose_level)
corrplot(cor(numeric_data), method = "circle")

# Bar plot: Gender distribution
diabetes_data %>%
  ggplot(aes(x = gender, fill = gender)) +
  geom_bar() +
  theme_minimal() +
  labs(title = "Gender Distribution in the Dataset", x = "Gender", y = "Count") +
  scale_fill_manual(values = c("skyblue", "pink"))

# Bar plot: Diabetes against other variables (e.g., gender)
diabetes_data %>%
  ggplot(aes(x = diabetes, fill = gender)) +
  geom_bar(position = "dodge") +
  theme_minimal() +
  labs(title = "Target Distribution by Gender", x = "Diabetes (0 = No, 1 = Yes)", y = "Count") +
  scale_fill_manual(values = c("skyblue", "pink"))


# Bar plot: Smoking history distribution by diabetes
diabetes_data %>%
  ggplot(aes(x = smoking_history, fill = diabetes)) +
  geom_bar(position = "dodge") +
  theme_minimal() +
  labs(title = "Smoking History by Diabetes", x = "Smoking History", y = "Count") +
  scale_fill_manual(values = c("skyblue", "orange"))


# Box plot: Age distribution by diabetes
diabetes_data %>%
  ggplot(aes(x = diabetes, y = age, fill = diabetes)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Age Distribution by Diabetes", x = "Diabetes (0 = No, 1 = Yes)", y = "Age") +
  scale_fill_manual(values = c("skyblue", "orange"))


# Box plot: BMI distribution by diabetes
diabetes_data %>%
  ggplot(aes(x = diabetes, y = bmi, fill = diabetes)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "BMI Distribution by Diabetes", x = "Diabetes (0 = No, 1 = Yes)", y = "BMI") +
  scale_fill_manual(values = c("skyblue", "orange"))


# Box plot: HbA1c level distribution by diabetes
diabetes_data %>%
  ggplot(aes(x = diabetes, y = HbA1c_level, fill = diabetes)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "HbA1c Level Distribution by Diabetes", x = "Diabetes (0 = No, 1 = Yes)", y = "HbA1c Level") +
  scale_fill_manual(values = c("skyblue", "orange"))


# Box plot: Blood glucose level distribution by diabetes
diabetes_data %>%
  ggplot(aes(x = diabetes, y = blood_glucose_level, fill = diabetes)) +
  geom_boxplot() +
  theme_minimal() +
  labs(title = "Blood Glucose Level Distribution by Diabetes", x = "Diabetes (0 = No, 1 = Yes)", y = "Blood Glucose Level") +
  scale_fill_manual(values = c("skyblue", "orange"))



# Data Splitting
set.seed(123)
trainIndex <- createDataPartition(diabetes_data$diabetes, p = 0.7, list = FALSE)
trainData <- diabetes_data[trainIndex, ]
testData <- diabetes_data[-trainIndex, ]

# Building the SVM Model
set.seed(123)
svm_model <- svm(diabetes ~ ., data = trainData, probability = TRUE)

# Evaluation of the SVM Model
prediction_svm <- predict(svm_model, newdata = testData)
conf_matrix_svm <- confusionMatrix(prediction_svm, testData$diabetes)
print(conf_matrix_svm)

# ROC Curve for SVM
svm_prob_predictions <- attr(predict(svm_model, newdata = testData, probability = TRUE), "probabilities")[, 2]
svm_pred <- prediction(svm_prob_predictions, as.numeric(as.character(testData$diabetes)))
svm_perf <- performance(svm_pred, "tpr", "fpr")
plot(svm_perf, col = "green", lwd = 2, main = "SVM ROC Curve")
abline(a = 0, b = 1, lty = 2, col = "red")

# Performance Metrics Summary
cat("SVM Accuracy:", conf_matrix_svm$overall["Accuracy"], "\n")


# Plot Confusion Matrix
conf_matrix_plot <- function(conf_matrix) {
  table <- as.data.frame(as.table(conf_matrix$table))
  ggplot(data = table, aes(x = Reference, y = Prediction, fill = Freq)) +
    geom_tile(color = "white") +
    scale_fill_gradient(low = "white", high = "blue") +
    geom_text(aes(label = Freq), color = "black", size = 5) +
    theme_minimal() +
    labs(title = "Confusion Matrix", x = "Reference", y = "Prediction") +
    theme(plot.title = element_text(hjust = 0.5))
}

# Display the Confusion Matrix Plot
conf_matrix_plot(conf_matrix_svm)

# AOC Curve with AUC
roc_obj <- roc(as.numeric(as.character(testData$diabetes)), svm_prob_predictions)
auc <- auc(roc_obj)

plot(roc_obj, col = "blue", lwd = 2, main = paste("SVM AOC Curve (AUC =", round(auc, 2), ")"))
abline(a = 0, b = 1, lty = 2, col = "red")
