import numpy as np
import pandas as pd

"""Write your code here """
df = pd.read_csv("Life Expectancy Data.csv")

"""end of student code"""
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

total_df = df[
    [
        "Year",
        "GDP",
        "Adult Mortality",
        "Alcohol",
        " BMI ",
        "Schooling",
        "Life expectancy ",
        "Status",
        "Country",
    ]
]
total_df = total_df.dropna()

for status in ["Developing", "Developed"]:
    x_dim = 5
    # Step 1:You should define the train_x, each row of it represents a year of the 5 features of a country with 5 columns. The Year column should be used to select the samples.
    # Step 2:Define train_y, each row of it represents a year of Life expectancy of a country. The Year column should be used to select the samples.
    # Step 3:Define a LinearRegression model, and fit it using train_X and train_y.
    # Step 4:Calculate rmse and r2_score using the fitted model.
    # Step 5:Print the coefficients of the linear regression model
    """Write your code here """
    if status == "Developing":
        train_x = total_df[
            (total_df.Status == "Developing")
            & (total_df.Year >= 2000)
            & (total_df.Year <= 2013)
        ][
            [
                "GDP",
                "Adult Mortality",
                "Alcohol",
                " BMI ",
                "Schooling",
            ]
        ]
        train_y = total_df[
            (total_df.Status == "Developing")
            & (total_df.Year >= 2000)
            & (total_df.Year <= 2013)
        ][["Life expectancy "]]
    elif status == "Developed":
        train_x = total_df[
            (total_df.Status == "Developed")
            & (total_df.Year >= 2000)
            & (total_df.Year <= 2013)
        ][
            [
                "GDP",
                "Adult Mortality",
                "Alcohol",
                " BMI ",
                "Schooling",
            ]
        ]
        train_y = total_df[
            (total_df.Status == "Developed")
            & (total_df.Year >= 2000)
            & (total_df.Year <= 2013)
        ][["Life expectancy "]]
    model = LinearRegression().fit(train_x, train_y)
    r2_score = model.score(train_x, train_y)
    predicted = model.predict(train_x)
    rmse = np.sqrt(mean_squared_error(train_y, predicted))
    """end of student code"""
    print(f"Status = {status}, Training data, RMSE={rmse:.3f}, R2={r2_score:.3f}")
    for feature_i, feature in enumerate(
        ["GDP", "Adult Mortality", "Alcohol", " BMI ", "Schooling"]
    ):
        # Had to add .flatten() to fix the formatting error
        print(f"coef for {feature} = {model.coef_.flatten()[feature_i]:.7f}")
    # Step 1: Define test_x and test_y by selecting the remaining years of the data
    # Step 2: Use model.predict to generate the prediction
    # Step 3: Calculate rmse and r2_score on test_x and test_y.
    """Write your code here """
    if status == "Developing":
        test_x = total_df[(total_df.Status == "Developing") & (total_df.Year > 2013)][
            [
                "GDP",
                "Adult Mortality",
                "Alcohol",
                " BMI ",
                "Schooling",
            ]
        ]
        test_y = total_df[(total_df.Status == "Developing") & (total_df.Year > 2013)][
            ["Life expectancy "]
        ]
    elif status == "Developed":
        test_x = total_df[(total_df.Status == "Developed") & (total_df.Year > 2013)][
            [
                "GDP",
                "Adult Mortality",
                "Alcohol",
                " BMI ",
                "Schooling",
            ]
        ]
        test_y = total_df[(total_df.Status == "Developed") & (total_df.Year > 2013)][
            ["Life expectancy "]
        ]
    r2_score = model.score(test_x, test_y)
    predicted = model.predict(test_x)
    rmse = np.sqrt(mean_squared_error(test_y, predicted))
    """end of student code"""
    print(f"Status = {status}, Testing data, RMSE={rmse:.3f}, R2={r2_score:.3f}")
