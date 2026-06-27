# %%
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import sklearn.metrics as skm
import numpy as np
import pandas as pd


# %%
print("")
data = pd.read_csv('projects\\house price predictor\\Housing.csv')

print("--Dataset--")
print(data.head(50))
print("")
print("--Dataset Info--")
print(data.info())
print("")
print("No of columns: ", len(data.columns))
print("No of rows:    ", len(data))
print("")
print("--Dataset Description--")
print(data.describe())
print("")


# %% [markdown]
# **STEP 1**
# * exploring the dataset
# * dataset is clean with no missing values — ready to use

# %%
print("""step 1 : exploring the dataset
dataset is clean with no missing values — ready to use""")

# %% [markdown]
# **STEP 2**
# * formatting the dataset

# %%
print("step 2 : formatting the dataset...")

# %%
# binary yes/no columns → 1/0
data['mainroad']        = data['mainroad'].map({'yes': 1, 'no': 0})
data['guestroom']       = data['guestroom'].map({'yes': 1, 'no': 0})
data['basement']        = data['basement'].map({'yes': 1, 'no': 0})
data['hotwaterheating'] = data['hotwaterheating'].map({'yes': 1, 'no': 0})
data['airconditioning'] = data['airconditioning'].map({'yes': 1, 'no': 0})
data['prefarea']        = data['prefarea'].map({'yes': 1, 'no': 0})

# furnishingstatus → 3 binary columns via OneHotEncoder
ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe.set_output(transform='pandas')
data = pd.concat([data, ohe.fit_transform(data[['furnishingstatus']])], axis=1)
data.drop('furnishingstatus', axis=1, inplace=True)

print("categorical data has been converted to numerical data")
print("")
print("dataset now looks like:")
print(data.head(10))
print("")


# %% [markdown]
# **STEP 3**
# * splitting into training and testing data (80/20)

# %%
print("step 3 : splitting into training and testing data (80/20)...")

# %%
data_train, data_test = train_test_split(data, test_size=0.2, random_state=42)
print("training rows : ", len(data_train))
print("testing rows  : ", len(data_test))


# %% [markdown]
# **STEP 4**
# * training the linear regression model

# %%
print("step 4 : training the linear regression model")

# %%
X_train = data_train.drop('price', axis=1)
X_test  = data_test.drop('price', axis=1)
y_train = data_train['price']
y_test  = data_test['price']

scaler=StandardScaler()
scaled_X_train=scaler.fit_transform(X_train)
scaled_X_test=scaler.transform(X_test)

model = LinearRegression()
model.fit(scaled_X_train, y_train)
print("model has been trained")

predictions = model.predict(scaled_X_test)


# %% [markdown]
# **STEP 5**
# * evaluating the model

# %%
print("step 5 : evaluating the model")

# %%
MAE      = skm.mean_absolute_error(y_test, predictions)
RMSE     = np.sqrt(skm.mean_squared_error(y_test, predictions))
RSQUARED = skm.r2_score(y_test, predictions)

print(f"  MAE      : {round(MAE):,}    (average error in rupees)")
print(f"  RMSE     : {round(RMSE):,}  (penalises big mistakes more)")
print(f"  R² score : {round(RSQUARED, 4)}         (1.0 = perfect)")
print(f"  model explains {round(RSQUARED * 100, 1)}% of house price variation")
print("")

print("-- Unscaled Model Weights (Actual Impact in Rupees) --")
# Get the true feature names from X_train
feature_names = list(X_train.columns)

# Calculate the actual raw coefficients from the scaled ones
raw_coefficients = model.coef_ / scaler.scale_

# Print each feature with its true real-world financial weight
for feature, weight in zip(feature_names, raw_coefficients):
    print(f"  {feature:<35} = Rs {weight:,.2f}")

# Calculate the actual raw intercept (baseline price when all raw inputs are 0)
raw_intercept = model.intercept_ - np.sum((model.coef_ * scaler.mean_) / scaler.scale_)
print(f"  c (True baseline intercept)         = Rs {raw_intercept:,.2f}")


# %% [markdown]
# **PREDICTOR**
# * model is ready — let's predict some house prices!

# %%
print("model is ready — let's predict some house prices!")

# %%
while True:
    print("")
    try:
        area            = float(input("area (sq ft)                          : "))
        bedrooms        = int(input(  "bedrooms                              : "))
        bathrooms       = int(input(  "bathrooms                             : "))
        stories         = int(input(  "stories                               : "))
        parking         = int(input(  "parking spaces                        : "))

        mainroad        = input("on main road?        (yes/no)         : ").strip().lower()
        guestroom       = input("guest room?          (yes/no)         : ").strip().lower()
        basement        = input("basement?            (yes/no)         : ").strip().lower()
        hotwaterheating = input("hot water heating?   (yes/no)         : ").strip().lower()
        airconditioning = input("air conditioning?    (yes/no)         : ").strip().lower()
        prefarea        = input("preferred area?      (yes/no)         : ").strip().lower()
        furnishing      = input("furnishing status?   (furnished/semi-furnished/unfurnished) : ").strip().lower()

    except ValueError:
        print("")
        print("invalid input — please enter numbers where required. try again.")
        continue

    # convert yes/no to 1/0
    mainroad        = 1 if mainroad        == 'yes' else 0
    guestroom       = 1 if guestroom       == 'yes' else 0
    basement        = 1 if basement        == 'yes' else 0
    hotwaterheating = 1 if hotwaterheating == 'yes' else 0
    airconditioning = 1 if airconditioning == 'yes' else 0
    prefarea        = 1 if prefarea        == 'yes' else 0

    # furnishing → 3 columns (must match OHE column order exactly)
    furnished      = 1 if furnishing == 'furnished'      else 0
    semi_furnished = 1 if furnishing == 'semi-furnished' else 0
    unfurnished    = 1 if furnishing == 'unfurnished'    else 0
    
    # Pack raw inputs into the precise column sequence matching X_train
    raw_data = [
        area, bedrooms, bathrooms, stories,
        mainroad, guestroom, basement, hotwaterheating,
        airconditioning, parking, prefarea,
        furnished, semi_furnished, unfurnished
    ]
    
    # Scale inputs properly using the trained scaler configuration
    scaled_data = scaler.transform([raw_data])
    predicted_price = model.predict(scaled_data)[0]

    print("")
    print(f"  predicted price : Rs {round(predicted_price):,}")
    print("")

    again = input("predict another house? (yes/no) : ").strip().lower()
    if again != 'yes':
        print("")
        print("done. goodbye!")
        break
