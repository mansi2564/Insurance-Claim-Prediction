# INSURANCE CLAIM PREDICTION

## Problem Statement 
Develop a machine learning model to predict insurance claim occurrence using customer and policy-related information. The analysis also aims to provide insights and recommendations to support the insurance marketing team.

## Objective 
An insurance company wants to understand customer behaviour and identify customers who are more likely to make an insurance claim.
Since the dataset does not contain direct customer purchase information, the marketing recommendations will be based on available customer and claim patterns rather than actual purchase behaviour.

## Dataset
- The project uses the Porto Seguro Safe Driver Prediction Dataset, containing approximately 595,212 records and 59 features.
- The target variable indicates whether a policyholder made an insurance claim.

## Technologies Used
- Python 3
- Pandas, NumPy
- Scikit-learn
- Jupyter Notebook

## Methodology
1. Data collection and understanding
2. Data Cleaning & Handling Missing Values (`-1`)
3. Preprocessing
4. Feature Scaling & Encoding
5. Machine learning model building
6. Addressing Class Imbalance (`class_weight='balanced'`)
7. Model Training & Evaluation

## Models Developed
Six machine learning models were developed:
- Logistic Regression
- Decision Tree
- Balanced Logistic Regression
- Random Forest
- Balanced Random Forest
- Balanced Decision Tree
  
Balanced Logistic Regression was selected as the preferred model, achieving 55.73% recall and an F1 score of 0.0970.
<img width="722" height="282" alt="image" src="https://github.com/user-attachments/assets/1ef9a95c-090d-47f8-84aa-9d154aacad3e" />

## Challenges and solutions

**1. Number of invalid(-1) values in the dataset**

Challenge: Several features contained -1 values, which represented unknown or missing information.

Solution: replacing -1 with unknown(Nan) so they would not be misinterpreted as valid negative measurements.

**2. Imbalance target variable class**

Challenge: The dataset contain more non-claim cases than claim cases.

Solution: To overcome this used class weight as "balanced" which automatically assigns higher penalty weights to misclassifying the minority class ensuring the model learns patterns from both classes effectively.

**3. Low recall in some models**

Challenge: Standard models mostly predicted the majority class and failed to identify many actual claim cases.

Solution: Evaluated balanced models to improve the identification of positive claim cases.

**4. Low Precision in balanced models**

Challenegs: While balancing class weights improved recall, it also increased false positives—causing the model to flag some non-claim customers as high risk and lowering precision

Solution: Solution: Compared precision, recall and F1 Score to understand between identifying claims and avoiding incorrect positive predictions.

**5.limitation information for recommendations and insights:**

Challenge:Because this dataset focuses on insurance claims rather than actual customer purchases or marketing responses, the recommendations are based on general insurance insights.

Solution: Prepared recommendations using available claim patterns and identified the need for actual purchase and campaign-response data for future purchase prediction.

## Future Scope
- Improve model performance by exploring better feature selection and model optimization techniques.
- Collect additional customer and policy-related information to improve prediction quality.
- Collect insurance purchase history and marketing campaign responses to develop a separate model for predicting customer purchase behaviour.

## Conclusion
The project demonstrates how machine learning can be used to predict insurance claim occurrence. It has six models implemented and evaluated from which the Tuned Balanced Random Forest is preferred model with highest F1 score of 0.1006 - it has 87.47% accuracy, 6.81% precision and 19.22% recall on the test dataset.

The tuning process provided a small improvement over the original Balanced Random Forest model. It demonstrated the importance of handling class imbalance and selecting suitable evaluation metrics instead of depending only on accuracy.

Overall, this project provided practical experience in data preprocessing, exploratory data analysis, machine learning, model evaluation, hyperparameter tuning and business insight generation.
