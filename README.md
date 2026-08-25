# 🏠 House Price Prediction — Linear Regression

A Machine Learning project that uses **Linear Regression** to predict residential property prices from structural, location-related, and amenity-based features.

The project demonstrates a complete supervised learning workflow, including:

* Exploratory Data Analysis
* Data inspection
* Categorical feature encoding
* Feature preprocessing
* Train/test splitting
* Feature scaling
* Linear Regression
* Model evaluation
* Feature coefficient analysis
* Interactive house-price prediction

The project is designed as a practical introduction to **regression-based Machine Learning** and shows how real-world categorical and numerical property data can be transformed into a format suitable for predictive modeling.

---

# 🎯 Project Objective

The objective of this project is to estimate the selling price of a house based on information about the property's size, structure, location-related features, amenities, and furnishing status.

The prediction problem can be represented as:

```text
House Features
      ↓
Data Preprocessing
      ↓
Linear Regression Model
      ↓
Predicted House Price
```

The model uses multiple property characteristics simultaneously rather than relying on a single variable such as house area.

---

# 🧠 Machine Learning Task

This is a **supervised regression problem**.

The target variable is:

```text
price
```

The model attempts to learn a relationship of the form:

```text
Price =
f(
  Area,
  Bedrooms,
  Bathrooms,
  Stories,
  Location Features,
  Amenities,
  Parking,
  Furnishing
)
```

Unlike classification, the output is a continuous numerical value rather than a category.

For example:

```text
Predicted Price = Rs 7,250,000
```

---

# 📊 Dataset

The project uses the `Housing.csv` dataset stored in the repository.

```text
Housing.csv
```

The dataset contains residential property records with numerical and categorical attributes describing each house.

The EDA notebook loads the dataset and inspects its structure, columns, and values before model development.

---

# 🧾 Dataset Features

The dataset contains the following variables:

| Feature            | Description                                         |
| ------------------ | --------------------------------------------------- |
| `price`            | House selling price — prediction target             |
| `area`             | Property area in square feet                        |
| `bedrooms`         | Number of bedrooms                                  |
| `bathrooms`        | Number of bathrooms                                 |
| `stories`          | Number of stories                                   |
| `mainroad`         | Whether the property is connected to a main road    |
| `guestroom`        | Whether a guest room is available                   |
| `basement`         | Whether the property has a basement                 |
| `hotwaterheating`  | Whether hot-water heating is available              |
| `airconditioning`  | Whether air conditioning is available               |
| `parking`          | Number of parking spaces                            |
| `prefarea`         | Whether the property is located in a preferred area |
| `furnishingstatus` | Furnished, semi-furnished, or unfurnished           |

These are the same variables explored in the project's EDA and used as model inputs.

---

# 🔎 Exploratory Data Analysis

The repository includes:

```text
EDA.ipynb
```

which is used to inspect and understand the dataset before training the model.

The notebook includes steps such as:

* Loading the dataset
* Inspecting the first records
* Displaying column names
* Identifying the prediction target
* Identifying input features
* Examining the structure of the dataset

The target is identified as:

```text
price
```

while the remaining property attributes are treated as input variables.

---

# 🛠️ Data Preprocessing

The dataset contains both numerical and categorical variables, so preprocessing is required before Linear Regression can be applied.

---

## 1. Binary Feature Encoding

Several properties are represented using:

```text
yes
no
```

These are converted into numerical values:

```text
yes → 1
no  → 0
```

The project applies this transformation to:

```text
mainroad
guestroom
basement
hotwaterheating
airconditioning
prefarea
```

For example:

```python
data['mainroad'] = data['mainroad'].map(
    {'yes': 1, 'no': 0}
)
```

This allows the categorical values to be processed numerically by the regression model.

---

# 🏡 Furnishing Status Encoding

The `furnishingstatus` variable contains three categories:

```text
furnished
semi-furnished
unfurnished
```

Instead of assigning arbitrary numerical values to these categories, the project uses **One-Hot Encoding**.

This creates separate binary features corresponding to the furnishing categories.

Conceptually:

```text
furnishingstatus
       ↓
┌──────────────┬─────────────────┬───────────────┐
│ furnished    │ semi-furnished  │ unfurnished   │
└──────────────┴─────────────────┴───────────────┘
```

The preprocessing uses:

```python
OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)
```

The original `furnishingstatus` column is then removed.

---

# ✂️ Train/Test Split

The project divides the processed dataset into training and testing sets using an **80/20 split**:

```python
train_test_split(
    data,
    test_size=0.2,
    random_state=42
)
```

Conceptually:

```text
Housing Dataset
      │
      ├── 80% → Training Data
      │
      └── 20% → Testing Data
```

The training set is used to fit the Linear Regression model.

The testing set is kept separate for evaluating its predictions.

---

# 📏 Feature Scaling

After splitting the data, the numerical input matrix is standardized using:

```python
StandardScaler()
```

The scaler is fitted on the training data:

```python
scaled_X_train = scaler.fit_transform(X_train)
```

and then applied to the test data:

```python
scaled_X_test = scaler.transform(X_test)
```

This keeps preprocessing consistent between training and testing.

---

# 📐 Linear Regression

The main Machine Learning algorithm is:

```python
LinearRegression()
```

Linear Regression attempts to model the target price as a weighted combination of the input features.

Conceptually:

```text
Price =
β₀
+ β₁(Area)
+ β₂(Bedrooms)
+ β₃(Bathrooms)
+ ...
+ βₙ(Featureₙ)
```

The coefficients learned by the model represent the contribution of each input variable to the predicted price within the fitted linear model.

---

# 📊 Model Evaluation

The project evaluates the model using three regression metrics:

* Mean Absolute Error
* Root Mean Squared Error
* R² Score

---

## Mean Absolute Error — MAE

MAE measures the average absolute difference between actual and predicted house prices.

```text
MAE =
Average(
    |Actual Price − Predicted Price|
)
```

A lower MAE indicates smaller average prediction errors.

The program reports MAE in the dataset's price currency.

---

## Root Mean Squared Error — RMSE

RMSE measures the square root of the average squared prediction error.

```text
RMSE =
√(
  Average(
    (Actual − Predicted)²
  )
)
```

Unlike MAE, RMSE gives larger errors more weight.

This makes it particularly useful for seeing whether the model occasionally makes large prediction mistakes.

---

## R² Score

R² measures how much of the variation in house prices is explained by the fitted model.

Conceptually:

```text
R² = 1 −
      Unexplained Variation
      ----------------------
       Total Variation
```

A value closer to `1.0` indicates that the model explains more of the variation in the target data.

The program also converts the R² result into an approximate percentage of price variation explained.

---

# 🧮 Model Coefficients

One of the more useful parts of the project is its attempt to make the Linear Regression model interpretable.

After training on standardized features, the script converts the coefficients back into their approximate raw-feature scale:

```python
raw_coefficients = model.coef_ / scaler.scale_
```

The program then displays a financial weight for every feature.

This makes it easier to investigate questions such as:

```text
Which features have the largest positive relationship
with predicted house price?
```

and:

```text
Which variables have smaller or negative coefficients?
```

These coefficients describe the behavior of the fitted linear model; they should not automatically be interpreted as causal effects.

---

# 🔍 Feature Interpretation

The model uses several different categories of information.

## Property Size

```text
area
```

represents the property size in square feet.

This is an important numerical variable in the prediction model.

---

## Property Structure

The model also considers:

```text
bedrooms
bathrooms
stories
```

These variables describe the physical structure of the property.

---

## Property Amenities

The dataset includes:

```text
guestroom
basement
hotwaterheating
airconditioning
parking
```

These features provide additional information about the facilities available in the property.

---

## Location-Related Features

The dataset includes:

```text
mainroad
prefarea
```

which capture certain location or accessibility characteristics.

---

## Furnishing

The property furnishing condition is represented through one-hot encoded features for:

```text
furnished
semi-furnished
unfurnished
```

---

# 💻 Interactive Price Predictor

The repository includes an interactive predictor:

```text
predictor_perfected.py
```

This script allows a user to enter the characteristics of a house directly in the terminal.

The predictor asks for:

```text
Area
Bedrooms
Bathrooms
Stories
Parking
Main road
Guest room
Basement
Hot-water heating
Air conditioning
Preferred area
Furnishing status
```

The values are then transformed using the same preprocessing logic used during training.

Finally, the Linear Regression model generates a predicted house price.

---

# 🏠 Prediction Workflow

The interactive predictor follows this pipeline:

```text
User Input
    ↓
Validate Numeric Inputs
    ↓
Convert yes/no Features
    ↓
Encode Furnishing Status
    ↓
Arrange Features
    ↓
Apply Trained Scaler
    ↓
Linear Regression
    ↓
Predicted House Price
```

The script also allows the user to make multiple predictions in one session.

---

# 🧪 Example Input

A user might provide:

```text
area                     : 7500
bedrooms                 : 4
bathrooms                : 2
stories                  : 2
parking spaces           : 2

on main road?            : yes
guest room?              : no
basement?                : yes
hot water heating?       : no
air conditioning?        : yes
preferred area?          : yes

furnishing status?       : furnished
```

The program then returns a predicted price such as:

```text
predicted price : Rs X,XXX,XXX
```

The exact result depends on the trained model and the supplied property features.

---

# 🔄 Complete Machine Learning Pipeline

```text
                    Housing Dataset
                          │
                          ▼
                Exploratory Data Analysis
                          │
                          ▼
                  Identify Target
                          │
                          ▼
                   Data Preprocessing
                          │
             ┌────────────┴─────────────┐
             │                          │
             ▼                          ▼
       Binary Encoding           One-Hot Encoding
             │                          │
             └────────────┬─────────────┘
                          ▼
                     80/20 Split
                          │
                          ▼
                    StandardScaler
                          │
                          ▼
                  Linear Regression
                          │
                          ▼
                  Model Predictions
                          │
                          ▼
           ┌────────────┬─────────────┐
           │            │             │
           ▼            ▼             ▼
          MAE          RMSE           R²
           │            │             │
           └────────────┴─────────────┘
                          │
                          ▼
                 Interactive Predictor
```

---

# 📁 Project Structure

```text
House-Price-Prediction-Linear-Regression/
│
├── Housing.csv
│
├── EDA.ipynb
│
├── predictor_perfected.py
│
├── house_price_predictor(error prone).py
│
├── LICENSE
│
└── README.md
```

| File                                    | Description                                             |
| --------------------------------------- | ------------------------------------------------------- |
| `Housing.csv`                           | Housing dataset used by the project                     |
| `EDA.ipynb`                             | Exploratory Data Analysis notebook                      |
| `predictor_perfected.py`                | Main interactive house-price prediction implementation  |
| `house_price_predictor(error prone).py` | Earlier predictor implementation retained for reference |
| `LICENSE`                               | Project license                                         |
| `README.md`                             | Project documentation                                   |

These are the files currently present in the repository's `main` branch.

---

# 🛠️ Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-Learn**
* **Jupyter Notebook**

Scikit-Learn components include:

```text
LinearRegression
OneHotEncoder
StandardScaler
train_test_split
mean_absolute_error
mean_squared_error
r2_score
```

The main predictor script imports and uses these components directly.

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/syedsyedhady13-alt/House-Price-Prediction-Linear-Regression.git
```

Move into the project directory:

```bash
cd House-Price-Prediction-Linear-Regression
```

---

# 🐍 Create a Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
```

Activate:

```bash
source venv/bin/activate
```

---

# 📦 Install Dependencies

Install the required packages:

```bash
pip install numpy pandas scikit-learn jupyter
```

---

# 🚀 Running the Project

## Explore the Dataset

Start Jupyter:

```bash
jupyter notebook
```

Then open:

```text
EDA.ipynb
```

The notebook can be used to inspect the dataset and understand the available features before running the predictor.

---

## Run the Predictor

The recommended implementation is:

```text
predictor_perfected.py
```

Run:

```bash
python predictor_perfected.py
```

The script then starts an interactive command-line interface for entering house information and obtaining price predictions.

---

# ⚠️ Portability Note

The current `predictor_perfected.py` implementation reads the dataset using a development-machine-relative path:

```python
pd.read_csv('projects\\house price predictor\\Housing.csv')
```

This may not work when the repository is cloned into another directory.

For better portability, the dataset should ideally be loaded relative to the script's location, for example:

```python
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
data = pd.read_csv(BASE_DIR / "Housing.csv")
```

This would allow the predictor to work independently of the original development directory.

---

# 📚 Machine Learning Concepts Demonstrated

This project demonstrates several important concepts in practical supervised learning.

### Data Science

* Dataset inspection
* Exploratory Data Analysis
* Feature identification
* Target identification

### Data Preprocessing

* Binary categorical encoding
* One-hot encoding
* Numerical feature scaling

### Regression

* Linear Regression
* Model coefficients
* Continuous prediction

### Model Evaluation

* MAE
* RMSE
* R²

### Model Deployment Basics

* Saving preprocessing logic within the prediction workflow
* Accepting user inputs
* Transforming new data
* Generating model predictions

---

# 💡 Why This Project Matters

House-price prediction is a useful introductory regression problem because it combines several challenges commonly found in real datasets.

The model must handle:

```text
Numerical Data
      +
Categorical Data
      +
Feature Scaling
      +
Multiple Predictors
      ↓
Regression Model
      ↓
Continuous Prediction
```

This makes the project more representative of practical Machine Learning than a simple single-feature regression example.

---

## Cross-Validation

Instead of relying on one train/test split, use:

```python
cross_val_score()
```

or another cross-validation strategy to obtain a more robust estimate of model performance.

---

## Hyperparameter Tuning

For tree-based and boosting models, introduce:

* Grid Search
* Randomized Search
* Cross-validated parameter optimization

---

## Better Preprocessing Pipeline

A stronger implementation would use a Scikit-Learn `Pipeline` and `ColumnTransformer` so that:

```text
Encoding
   +
Scaling
   +
Model
```

are handled together consistently.

---

## Interactive Web Application

The command-line predictor could be converted into a **Streamlit application** with input widgets for:

* Area
* Bedrooms
* Bathrooms
* Stories
* Parking
* Amenities
* Furnishing

and an immediately displayed predicted price.

---

## Model Explainability

The project could be extended with:

* Feature-importance comparisons
* Coefficient visualization
* Prediction error analysis
* Residual plots

---

# ⚠️ Important Interpretation Note

The model's coefficients show how each feature contributes to the fitted Linear Regression equation.

They should not automatically be interpreted as causal effects.

For example, a positive coefficient for `area` means that, **within the fitted model and after accounting for its other included variables**, larger values of area are associated with higher predicted prices.

It does not by itself prove that increasing area causes a specific increase in market price.

---

# 📌 Project Learning Outcomes

This project demonstrates the progression from raw data to a working prediction system:

```text
Raw Housing Data
       ↓
Understand the Dataset
       ↓
Perform EDA
       ↓
Identify Features & Target
       ↓
Encode Categorical Variables
       ↓
Split Data
       ↓
Scale Features
       ↓
Train Linear Regression
       ↓
Evaluate Model
       ↓
Interpret Coefficients
       ↓
Predict New Houses
```

This workflow provides a solid foundation for moving from introductory regression toward more advanced Machine Learning systems.

---

# 👨‍💻 Author

**Syed Abdul Hadi**

Aspiring Machine Learning Engineer

Building practical projects to develop skills in:

* Python
* Data Science
* Machine Learning
* Artificial Intelligence

---

# ⭐ Support

If you found this project useful, consider giving the repository a ⭐ on GitHub.

---

## 📄 License

This project includes a `LICENSE` file in the repository.
