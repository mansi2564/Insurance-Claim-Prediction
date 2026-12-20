# INSURANCE CLAIM PREDICTION

## Problem Statement 
Create a predictive model which will help the insurance marketing team to know which customer will buy the product.

## Objective 
An insurance company wants to understand customer behaviour and identify customers who are more likely to make an insurance claim.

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
- Number of invalid(-1) values in the dataset Handled by replacing -1 with unknown(Nan) so they would not be misinterpreted as valid negative measurements.

- Imbalance target variable class To overcome this used class weight as "balanced" which automatically assigns higher penalty weights to misclassifying the minority class ensuring the model learns patterns from both classes effectively.

- Low recall in some models Standard models favored the majority class and yielded low recall on actual claim

- Low Precision in balanced models While balancing class weights improved recall, it also increased false positives—causing the model to flag some non-claim customers as high risk and lowering precision

- Information limitation for recommendations and insights: Because this dataset focuses on insurance claims rather than actual customer purchases or marketing responses, the recommendations are based on general insurance insights.

## Future Scope
- Improve model performance by exploring better feature selection and model optimization techniques.
- Collect additional customer and policy-related information to improve prediction quality.
- Collect insurance purchase history and marketing campaign responses to develop a separate model for predicting customer purchase behaviour.

## Conclusion
The project demonstrates how machine learning can be used to predict insurance claim occurrence. Balanced Logistic Regression performed best in identifying claim cases among the evaluated models. The project also highlights the importance of handling imbalanced datasets and using appropriate evaluation metrics.
