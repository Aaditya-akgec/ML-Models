import pandas as pd
import warnings

warnings.filterwarnings('ignore')
df = pd.read_csv("student.csv")

print('--student performance:--')
highest = df["Previous_Marks"].idxmax()
print("highest marks:")
print("all student details:")
print(df.loc[highest])

lowest = df["Previous_Marks"].idxmin()
print("lowest marks:")
print("all student details:")
print(df.loc[lowest])

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["Performance"] = le.fit_transform(df["Performance"])
print(df.isnull().sum())
print("duplicates = ",df.duplicated().sum())
print(df["Performance"].unique())
print(df["Performance"].value_counts())
df["Student_ID"] = df["Student_ID"].str.replace("STU", "", regex=False).astype(int)
print(df.head())

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import f1_score
from sklearn.ensemble import StackingClassifier

X = df.drop("Performance",axis=1)
y = df["Performance"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
    
models = ({
    "logistic regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Decision tree": DecisionTreeClassifier(),
    "SVM": SVC()
})
result = []

for name,model in models.items():
    model.fit(X_train_scaled,y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")

    result.append({
        "model": name,
        "accuracy": round(acc,4),
        "f1_score": round(f1,4,)
    })
print(result)

from sklearn.neighbors import KNeighborsClassifier
model_knn = KNeighborsClassifier(n_neighbors=9)
model_knn.fit(X_train,y_train)
print(model_knn.score(X_test,y_test))

from sklearn.svm import SVC
model_svm = SVC(kernel= "linear",gamma="auto")
model_svm.fit(X_train,y_train)
print(model_svm.score(X_test,y_test))

#now lets use the grid search cv:--
from sklearn.model_selection import GridSearchCV
classifier = GridSearchCV(model_svm,{
    "C" : [1,10,20,30],
    "kernel" : ["rbf","linear"]
},cv = 5,return_train_score = False)
classifier.fit(scaler.transform(X_train), y_train)
print(classifier.cv_results_)
result = pd.DataFrame(classifier.cv_results_)
print(result)
print(result[["param_C","param_kernel","mean_test_score"]])

# randomized search cv 
from sklearn.model_selection import RandomizedSearchCV
classifier_r = RandomizedSearchCV(model_svm,{
    "C" : [1,10,20,30],
    "kernel" : ["rbf","linear"]
},n_iter = 4,cv = 5,return_train_score = False)
classifier_r.fit(scaler.transform(X_train), y_train)
results = pd.DataFrame(classifier_r.cv_results_)
print(results)
print(results[["param_C","param_kernel","mean_test_score"]])

#ensemble learning--
from sklearn.ensemble import StackingClassifier
base_learners = [
    ("dt", DecisionTreeClassifier(random_state=42)),
    ("svm", SVC(probability= True, kernel= "rbf", random_state=42)),
    ("lr",LogisticRegression(max_iter=1000, random_state=42))
]

meta_learner = LogisticRegression(max_iter = 1000, random_state=42)
stacking_clf = StackingClassifier(
    estimators=base_learners,
    final_estimator=meta_learner,
    cv=5
)
stacking_clf.fit(X_train,y_train)
y_pred = stacking_clf.predict(X_test)
print(accuracy_score(y_test, y_pred))

#bagging--
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42
)
rf_model.fit(X_train,y_train)
y_pred = rf_model.predict(X_test)
acc = accuracy_score(y_test,y_pred)
print(acc)

#boosting--
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
ada_model = AdaBoostClassifier(n_estimators=100, random_state=42)
ada_model.fit(X_train,y_train)
y_pred = ada_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

#gradientboost--
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
gb_model.fit(X_train,y_train)
y_pred = gb_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

#xgboost
xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    eval_metric="mlogloss",
    random_state=42,
)
xgb_model.fit(X_train, y_train)
y_pred = xgb_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)

#deep learning--(perceptron)
from sklearn.linear_model import Perceptron

per = Perceptron(max_iter = 1000,random_state=42)
per.fit(X_train_scaled, y_train)
y_pred_percep = per.predict(X_test_scaled)
print(accuracy_score(y_test,y_pred_percep))
print(classification_report(y_test,y_pred_percep))

# artificial neural network (optional dependency)
# try:
#     from tensorflow.keras.models import Sequential
#     from tensorflow.keras.layers import Dense
#     from tensorflow.keras.utils import to_categorical
# except ImportError:
#     print("Skipping the neural-network model: TensorFlow is not installed.")
# else:
#     class_count = len(le.classes_)
#     y_train_cat = to_categorical(y_train, num_classes=class_count)
#     y_test_cat = to_categorical(y_test, num_classes=class_count)

#     model = Sequential([
#         Dense(32, input_shape=(X_train_scaled.shape[1],), activation="relu"),
#         Dense(8, activation="relu"),
#         Dense(class_count, activation="softmax"),
#     ])
#     model.compile(
#         optimizer="adam",
#         loss="categorical_crossentropy",
#         metrics=["accuracy"],
#     )

#     model.fit(
#         X_train_scaled,
#         y_train_cat,
#         epochs=100,
#         batch_size=8,
#         validation_split=0.2,
#         verbose=1,
#     )
#     acc_ann = model.evaluate(X_test_scaled, y_test_cat, verbose=0)[1]
#     print(acc_ann)
