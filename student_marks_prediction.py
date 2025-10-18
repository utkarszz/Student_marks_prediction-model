import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score 

#  loading dataset
df = pd.read_csv("data.csv")

# Features & target
X = df[["Hours"]]  #Features
Y = df[["Marks"]]  #Target

#Train-test split
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

# Model training
model = LinearRegression()
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)
print("Predicted Marks:", Y_pred)
print("Actual Marks:", Y_test.values)
print("Actual hours(X_test):", X_test.values)

# Evaluation
print("Mean Squared Error :", mean_squared_error(Y_test,Y_pred))
print("R2 score:", r2_score(Y_test,Y_pred))

# Visualization
plt.scatter(X,Y, color ="blue", label = "Data points")
plt.plot(X,model.predict(X), color = "red", label = "Best fit line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("student marks prediction using linear regression")
plt.legend()
plt.show()

# Train set → Model ko train karta hai

# Test set → Model ki generalization ability check karta hai

# Random_state → Har run me same split guarantee karta hai (reproducibility)

# Linear Regression → Data ke liye best-fit line banata hai