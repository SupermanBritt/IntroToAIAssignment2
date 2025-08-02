import numpy as np
import pandas as pd

"""Write your code here """
df = pd.read_csv("Life Expectancy Data.csv")
from sklearn.preprocessing import PolynomialFeatures

"""end of student code"""
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

total_df = df[["Year", "GDP", "Life expectancy ", "Status", "Country"]]
total_df = total_df.dropna()

for status in ["Developing", "Developed"]:
    for degree in [1, 2, 3, 4]:
        # Step 1:You should define the train_x, each row of it represents a year of GDP of a country,
        # and each column of it represents a power of the GDP. The Year column should be used to select the samples.
        # Step 2:Define train_y, each row of it represents a year of Life expectancy of a country. The Year column should be used to select the samples.
        # Step 3:Define a LinearRegression model, and fit it using train_X and train_y.
        # Step 4:Calculate rmse and r2_score using the fitted model.
        """Write your code here"""
        if status == "Developing":
            train_x = total_df[
                (total_df.Status == "Developing")
                & (total_df.Year >= 2000)
                & (total_df.Year <= 2013)
            ][["GDP"]]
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
            ][["GDP"]]
            train_y = total_df[
                (total_df.Status == "Developed")
                & (total_df.Year >= 2000)
                & (total_df.Year <= 2013)
            ][["Life expectancy "]]
        if degree == 1:
            model = LinearRegression().fit(train_x, train_y)
            r2_score = model.score(train_x, train_y)
            predicted = model.predict(train_x)
            rmse = np.sqrt(mean_squared_error(train_y, predicted))
        elif degree > 1:
            x_ = PolynomialFeatures(degree=degree, include_bias=False).fit_transform(
                train_x
            )
            model = LinearRegression().fit(x_, train_y)
            r2_score = model.score(x_, train_y)
            predicted = model.predict(x_)
            rmse = np.sqrt(mean_squared_error(train_y, predicted))
        """end of student code"""
        print(
            f"Status = {status}, Training data, degree={degree}, RMSE={rmse:.3f}, R2={r2_score:.3f}"
        )
        # Step 1: Define test_x and test_y by selecting the remaining years of the data
        # Step 2: Use model.predict to generate the prediction
        # Step 3: Calculate rmse and r2_score on test_x and test_y.
        """Write your code here """
        if status == "Developing":
            test_x = total_df[
                (total_df.Status == "Developing") & (total_df.Year > 2013)
            ][["GDP"]]
            test_y = total_df[
                (total_df.Status == "Developing") & (total_df.Year > 2013)
            ][["Life expectancy "]]
        elif status == "Developed":
            test_x = total_df[
                (total_df.Status == "Developed") & (total_df.Year > 2013)
            ][["GDP"]]
            test_y = total_df[
                (total_df.Status == "Developed") & (total_df.Year > 2013)
            ][["Life expectancy "]]
        if degree == 1:
            r2_score = model.score(test_x, test_y)
            predicted = model.predict(test_x)
            rmse = np.sqrt(mean_squared_error(test_y, predicted))
        elif degree > 1:
            x_ = PolynomialFeatures(degree=degree, include_bias=False).fit_transform(
                test_x
            )
            r2_score = model.score(x_, test_y)
            predicted = model.predict(x_)
            rmse = np.sqrt(mean_squared_error(test_y, predicted))
        """end of student code"""
        print(
            f"Status = {status}, Testing data, degree={degree}, RMSE={rmse:.3f}, R2={r2_score:.3f}"
        )
