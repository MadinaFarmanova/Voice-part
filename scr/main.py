
"""
week 1 hangout mis
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import randint
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.model_selection import learning_curve, KFold
from sklearn.model_selection import GridSearchCV

RANDOM_STATE = 123857

if __name__ == "__main__":
    data_dir = './data'
    out_dir = './output'
    file_name = 'morrowind_weapons.csv'
    path = os.path.join(data_dir, file_name)

    df = pd.read_csv(path, encoding='latin1')
    #df.info()

    df = df.dropna()
    print("\nAfter dropna():")
    #print(df.info())

    df = df.drop(columns=['name'])

    categorical_cols = ['style', 'grip', 'make', 'magic']

    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le  # keep if you ever need to inverse_transform

    print("\nAfter encoding categoricals:")
    df.info()

    # plt.hist(df['value'], bins=20)
    # plt.title("Distribution of value")
    # plt.xlabel("value")
    # plt.ylabel("frequency")
    # plt.show()

    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True)
    file_name = 'CorrelationHeatmap.png'
    path = os.path.join(out_dir, file_name)
    plt.savefig(path)
    plt.close() 

    X = df.drop(columns=['value'])
    kmeans = KMeans(n_clusters=5, random_state=123857)
    df['cluster'] = kmeans.fit_predict(df.drop(columns=['value']))

    label_dummies = pd.get_dummies(df['cluster'], prefix='label')
    df = pd.concat([df, label_dummies], axis=1)

    label_cols = ['label_0','label_1','label_2','label_3','label_4']

    corr = df[['value'] + label_cols].corr()
    corr_with_value = corr['value'].drop('value')
    print("\nCorrelation with value:")
    print(corr_with_value)

    best_label = corr_with_value.abs().idxmax()
    print("\nBest predicting label:", best_label)

    # Take only input features (no output, no cluster/labels)
    input_features = df.drop(columns=['value'], errors='ignore')

    # If you already added 'cluster' or label_0..label_4 and want to exclude them:
    cols_to_drop = ['cluster', 'label_0', 'label_1', 'label_2', 'label_3', 'label_4']
    input_features = input_features.drop(columns=[c for c in cols_to_drop if c in input_features.columns])

    # Correlation matrix of input features
    collinearity_corr = input_features.corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(collinearity_corr, annot=True)
    file_name = 'CollinearityHeatmap.png'
    path = os.path.join(out_dir, file_name)
    plt.savefig(path)
    plt.close()

    # Drop output and any non-input columns (cluster, label_0-4)
    X = df.drop(columns=['value', 'cluster'] + [c for c in df.columns if c.startswith('label_')])
    y = df['value']

    selector = SelectKBest(score_func=f_regression, k='all')
    selector.fit(X, y)

# Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
    # ----- Scale inputs -----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ----- ElasticNet model -----
    elastic = ElasticNet(random_state=RANDOM_STATE)

    # ----- 5-fold cross validation -----
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    cv_results = cross_validate(
        elastic,
        X_train_scaled,
        y_train,
        cv=kf,
        return_train_score=True
    )

    print("Per-fold train scores:", cv_results['train_score'])
    print("Per-fold test scores: ", cv_results['test_score'])

    mean_train = cv_results['train_score'].mean()
    mean_test = cv_results['test_score'].mean()

    print(f"\nMean train score: {mean_train:.4f}")
    print(f"Mean test score:  {mean_test:.4f}")

    
    # Use a pipeline so scaling happens inside CV correctly
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', ElasticNet(random_state=RANDOM_STATE)),
    ])

    # Generate learning curve data
    train_sizes, train_scores, val_scores = learning_curve(
        pipe,
        X,                      # full feature set (unscaled)
        y,                      # full target set
        cv=kf,                  # same 5-fold CV you already defined
        train_sizes=np.linspace(0.1, 1.0, 5),
        scoring='r2'
    )

    # Average across folds
    train_scores_mean = train_scores.mean(axis=1)
    val_scores_mean = val_scores.mean(axis=1)

    # Plot learning curve
    plt.figure()
    plt.plot(train_sizes, train_scores_mean, marker='o', label='Train score')
    plt.plot(train_sizes, val_scores_mean, marker='s', label='Validation score')
    plt.xlabel("Training set size")
    plt.ylabel("R² score")
    plt.title("ElasticNet Learning Curve")
    plt.legend()

    file_name = 'ElasticNetLearningCurve.png'
    path = os.path.join(out_dir, file_name)
    plt.savefig(path)
    plt.close()


    elastic.fit(X_train_scaled, y_train)

    # ---------------- residuals ----------------
    y_pred = elastic.predict(X_test_scaled)
    residuals = y_test - y_pred   # actual - predicted

    # ---------------- residual plot ----------------
    plt.figure()
    plt.scatter(y_pred, residuals)
    plt.axhline(0, linestyle='--')
    plt.xlabel("Predicted value")
    plt.ylabel("Residual (y_test - y_pred)")
    plt.title("ElasticNet Residual Plot")

    file_name = "ElasticNetResiduals.png"
    path = os.path.join(out_dir, file_name)
    plt.savefig(path)
    plt.close()

    print(f"Residual plot saved to: {path}")

    alphas = np.linspace(0, 100, 101)   # 0, 1, 2, ..., 100

    elastic_grid = ElasticNet(random_state=RANDOM_STATE)

    param_grid = {
        'alpha': alphas
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        estimator=elastic_grid,
        param_grid=param_grid,
        cv=kf,
        scoring='r2'
    )

    # Fit on TRAINING data
    grid_search.fit(X_train_scaled, y_train)

    print("\nBest alpha from GridSearchCV:", grid_search.best_params_['alpha'])
    print("Best CV score for alpha:", grid_search.best_score_)

# # dropping useless columns, and rows with missing values
#     df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], axis=1)
#     df = df.dropna()

# #converting categorical columns to numeric 
#     le = LabelEncoder()

#     df['Sex'] = le.fit_transform(df['Sex'])
#     df['Embarked'] = le.fit_transform(df['Embarked'])  
#     #df.info()
    
# #EDA
# # pairplot to see relationships between features
#     sns.pairplot(df)
#     file_name = 'pairplot.png'
#     path = os.path.join(out_dir, file_name)
#    # plt.show()
#     plt.savefig(path)
#     plt.close() 
 

# # determining which feature shouldnt be included based on correlation  annot=True
#     corr = df.corr(numeric_only=True)
#     sns.heatmap(corr, annot=True)
#     file_name = 'CorrelationHeatmap.png'
#     path = os.path.join(out_dir, file_name)
#     plt.savefig(path)
#     plt.close() 
 
# # Collinearity check - absolute values of correlation
#     features_only = df.drop('Survived', axis=1)
#     corr = features_only.corr().abs()
#     sns.heatmap(corr, annot=True, cmap='coolwarm')
#     file_name = 'CollinearityHeatmap.png'
#     path = os.path.join(out_dir, file_name)
#     plt.savefig(path)
#     plt.close() 
 
# #Checking class balance
#     print("Class Counts:")
#     print(df['Survived'].value_counts())

#     print("\nClass Percentages:")
#     print((df['Survived'].value_counts(normalize=True) * 100).round(2))

# # Feature Engineering - FamilySize
#     df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
#     print("Preview of FamilySize:")
#     print(df[['SibSp', 'Parch', 'FamilySize']].head())
#     df.info()

# # Target and features
#     y = df['Survived']
#     feature_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize']
#     X = df[feature_cols]

#     X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=123321, stratify=y
# )
# # Standardizing features
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)
#     X_scaled_full = scaler.transform(X)

# # KNN Classifier



# # KNN tuning — random search
#     knn_param_dist = {
#         'n_neighbors': randint(1, 50),
#         'weights': ['uniform', 'distance'],
#         'metric': ['euclidean', 'manhattan']
#     }

#     knn_random = RandomizedSearchCV(
#         estimator=KNeighborsClassifier(),
#         param_distributions=knn_param_dist
#     )

#     knn_random.fit(X_train_scaled, y_train)
#     best_knn = knn_random.best_estimator_

#     print("CV score:", knn_random.best_score_)
#     print("KNN training score:", best_knn.score(X_train_scaled, y_train))
#     print("KNN test score:", best_knn.score(X_test_scaled, y_test))

#     print("KNN Classification Report (test):")
#     print(classification_report(y_test, best_knn.predict(X_test_scaled)))

#     # Confusion Matrix
#     cm_knn = confusion_matrix(y_test, best_knn.predict(X_test_scaled))
#     sns.heatmap(cm_knn, annot=True)
#     plt.title("KNN Confusion Matrix (tuned)")
#     plt.show()
 
#  #Decision Tree tuning — random search
#     dt_param_dist = {
#         'max_depth': randint(1, 20),
#         'min_samples_split': randint(2, 20),
#         'min_samples_leaf': randint(1, 20),
#         'criterion': ['gini', 'entropy']
#     }

#     dt_random = RandomizedSearchCV(
#         estimator=DecisionTreeClassifier(random_state=123321),
#         param_distributions=dt_param_dist
#     )

#     dt_random.fit(X_train, y_train)
#     best_dt = dt_random.best_estimator_

#     print("CV score:", dt_random.best_score_)
#     print("DT training score:", best_dt.score(X_train, y_train))
#     print("DT test score:", best_dt.score(X_test, y_test))

#     print(classification_report(y_test, best_dt.predict(X_test)))

#     # Confusion Matrix
#     cm_dt = confusion_matrix(y_test, best_dt.predict(X_test))
#     sns.heatmap(cm_dt, annot=True)
#     plt.title("Decision Tree Confusion Matrix (tuned)")
#     plt.show()

   

# # Gaussian Naive Bayes Classifier
#     gnb_param_dist = {
#         'var_smoothing': np.logspace(-12, -6, 100)
#     }

#     gnb_random = RandomizedSearchCV(
#         estimator=GaussianNB(),
#         param_distributions=gnb_param_dist
#     )

#     gnb_random.fit(X_train_scaled, y_train)
#     best_gnb = gnb_random.best_estimator_

#     print("CV score:", gnb_random.best_score_)
#     print("GaussianNB training score:", best_gnb.score(X_train_scaled, y_train))
#     print("GaussianNB test score:", best_gnb.score(X_test_scaled, y_test))

#     print(classification_report(y_test, best_gnb.predict(X_test_scaled)))

#     # Confusion Matrix
#     cm_gnb = confusion_matrix(y_test, best_gnb.predict(X_test_scaled))
#     sns.heatmap(cm_gnb, annot=True)
#     plt.title("GaussianNB Confusion Matrix (tuned)")
#     plt.show()
