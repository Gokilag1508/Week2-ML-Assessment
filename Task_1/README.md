# Week 2 ML Assessment

## Task 1: Concepts, Splits and Leakage

## 1. Train, Validation and Test Split

I split the dataset into three parts:

- Training data - 60%
- Validation data - 20%
- Test data - 20%

I kept the test data separately because the model should not see the test data while training. The test data is only used at the end to check the final model performance.

## 2. Decision Tree Overfitting

I trained a Decision Tree model with different max_depth values:

- 1
- 3
- 5
- 10
- None

When the depth increases, the training accuracy increases because the model learns more details from the training data.

At higher depth, the training accuracy becomes very high but the validation accuracy starts decreasing. This means the model is learning the training data too much and not generalizing well to new data.

This is called overfitting.

A good model should have a balance between training and validation performance.

## 3. Logistic Regression Cross-Validation

I used 5-fold cross-validation with Logistic Regression.

The average accuracy was 0.80 and the standard deviation was 0.01.

The low standard deviation means the model performance is almost similar in all 5 splits, so the model is stable.

## 4. Data Leakage Explanation

Data leakage happens when information from outside the training data is used while building the model.

If we scale the complete dataset before splitting, the scaler already gets information from the validation and test data.

The correct way is to fit the scaler only on the training data.

Then we use the same scaler to transform validation and test data.

## 5. ML Problem Classification

| Problem | Type |
|---|---|
| Spam detection | Supervised Learning - Classification |
| Customer segmentation | Unsupervised Learning - Clustering |
| House price prediction | Supervised Learning - Regression |
| Anomaly detection | Unsupervised Learning |

## 6. ML Workflow

1. Understand the problem and decide what we need to predict.
2. Collect and understand the data.
3. Clean the data and handle missing values.
4. Prepare the data using encoding and scaling.
5. Split the data into train, validation and test sets.
6. Train the model and check performance using evaluation metrics.
7. Improve the model, deploy it and monitor the results.