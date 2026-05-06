import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor


# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(
    page_title="Sales & Inventory Forecasting System",
    layout="wide"
)

# -----------------------------------
# User Storage
# -----------------------------------
USER_FILE="users.json"

def load_users():
    if os.path.exists(USER_FILE):
        with open(USER_FILE,"r") as f:
            return json.load(f)

    return {
        "admin":"admin123"
    }

def save_users(users):
    with open(USER_FILE,"w") as f:
        json.dump(users,f)

users=load_users()


# -----------------------------------
# Session State
# -----------------------------------
if "login" not in st.session_state:
    st.session_state.login=False


# -----------------------------------
# Login / Register
# -----------------------------------
if not st.session_state.login:

    st.title("🔐 Sales Forecasting System")

    menu=st.sidebar.selectbox(
        "Authentication",
        [
            "Login",
            "Create Account"
        ]
    )

    # -------- LOGIN --------
    if menu=="Login":

        username=st.text_input(
            "Username"
        )

        password=st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login"):

            if (
                username in users
                and users[username]==password
            ):
                st.session_state.login=True
                st.rerun()

            else:
                st.error(
                    "Invalid Login"
                )


    # -------- REGISTER --------
    else:

        st.subheader(
            "Create New Account"
        )

        new_user=st.text_input(
            "Create Username"
        )

        new_pass=st.text_input(
            "Create Password",
            type="password"
        )

        confirm=st.text_input(
            "Confirm Password",
            type="password"
        )

        if st.button(
            "Register"
        ):

            if new_user in users:
                st.warning(
                    "Username already exists"
                )

            elif new_pass!=confirm:
                st.error(
                    "Passwords do not match"
                )

            else:

                users[new_user]=new_pass

                save_users(users)

                st.success(
                    "Account Created Successfully"
                )


# -----------------------------------
# Main Application
# -----------------------------------
else:

    if st.sidebar.button(
        "Logout"
    ):
        st.session_state.login=False
        st.rerun()


    st.title(
        "📈 Product Wise Sales & Inventory Forecasting"
    )


    # --------------------------------
    # Upload Dataset
    # --------------------------------
    file=st.sidebar.file_uploader(
        "Upload CSV",
        type=["csv"]
    )


    # --------------------------------
    # Default Dataset
    # --------------------------------
    if file:

        data=pd.read_csv(file)

    else:

        dates=pd.date_range(
            "2023-01-01",
            periods=150
        )

        products=[
            "Laptop",
            "Mobile",
            "Tablet"
        ]

        rows=[]

        np.random.seed(42)

        for p in products:

            base={
                "Laptop":200,
                "Mobile":150,
                "Tablet":100
            }[p]

            for i,d in enumerate(dates):

                sale=(
                    base
                    + i*0.5
                    + 20*np.sin(i)
                    + np.random.normal(0,5)
                )

                rows.append(
                    [d,p,sale]
                )

        data=pd.DataFrame(
            rows,
            columns=[
                "Date",
                "Product",
                "Sales"
            ]
        )


    # --------------------------------
    # Select Product
    # --------------------------------
    selected_product=st.sidebar.selectbox(
        "Select Product",
        data["Product"].unique()
    )

    data=data[
        data["Product"]==selected_product
    ]


    # --------------------------------
    # Preprocessing
    # --------------------------------
    data["Date"]=pd.to_datetime(
        data["Date"]
    )

    data["Days"]=(
        data["Date"]
        -data["Date"].min()
    ).dt.days

    X=data[["Days"]]
    y=data["Sales"]


    # --------------------------------
    # Select Algorithm
    # --------------------------------
    algo=st.sidebar.selectbox(
        "Choose Algorithm",
        [
            "Linear Regression",
            "Random Forest",
            "Decision Tree"
        ]
    )

    if algo=="Linear Regression":

        model=LinearRegression()

    elif algo=="Random Forest":

        model=RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

    else:

        model=DecisionTreeRegressor()


    model.fit(X,y)


    # --------------------------------
    # Data Preview
    # --------------------------------
    st.subheader(
        f"{selected_product} Sales Data"
    )

    st.dataframe(
        data.head(10)
    )


    # --------------------------------
    # Forecast Days
    # --------------------------------
    option=st.selectbox(
        "Forecast Period",
        [
            "7 Days",
            "30 Days",
            "Custom"
        ]
    )

    if option=="7 Days":

        future_days=7

    elif option=="30 Days":

        future_days=30

    else:

        future_days=st.number_input(
            "Enter Days",
            min_value=1,
            max_value=365,
            value=30
        )


    # --------------------------------
    # Forecast
    # --------------------------------
    if st.button(
        "Generate Forecast"
    ):

        future_x=np.array(
            range(
                X["Days"].max()+1,
                X["Days"].max()+1+future_days
            )
        ).reshape(-1,1)

        preds=model.predict(
            future_x
        )

        future_dates=pd.date_range(
            start=data["Date"].max(),
            periods=future_days+1
        )[1:]

        forecast=pd.DataFrame(
            {
                "Date":future_dates,
                "Predicted Sales":preds
            }
        )


        # ------------------------
        # Forecast Table
        # ------------------------
        st.subheader(
            "Forecast Results"
        )

        st.dataframe(
            forecast
        )


        # ------------------------
        # Automatic Restock Analysis
        # ------------------------
        st.subheader(
            "📦 Inventory Restock Recommendation"
        )

        forecast_demand=int(
            forecast[
                "Predicted Sales"
            ].sum()
        )

        # Auto available stock (40%)
        current_stock=int(
            forecast_demand*0.40
        )

        # Safety stock 20%
        safety_stock=int(
            forecast_demand*0.20
        )

        # Restock formula
        restock_qty=max(
            (
                forecast_demand
                + safety_stock
                - current_stock
            ),
            0
        )

        reorder_point=int(
            forecast_demand*0.50
        )


        st.write(
            "Forecast Demand:",
            forecast_demand
        )

        st.write(
            "Available Stock:",
            current_stock
        )

        st.write(
            "Safety Stock:",
            safety_stock
        )

        st.write(
            "Recommended Restock Units:",
            restock_qty
        )

        st.write(
            "Suggested Reorder Point:",
            reorder_point
        )


        if restock_qty==0:

            st.success(
                "No Immediate Restocking Required"
            )

        elif restock_qty<100:

            st.warning(
                "Moderate Restocking Recommended"
            )

        else:

            st.error(
                "High Priority Restocking Required"
            )


        # ------------------------
        # Restock Report
        # ------------------------
        report=pd.DataFrame(
            {
                "Product":[selected_product],
                "Forecast Demand":[forecast_demand],
                "Available Stock":[current_stock],
                "Safety Stock":[safety_stock],
                "Restock Units":[restock_qty]
            }
        )

        st.subheader(
            "Restock Report"
        )

        st.dataframe(
            report
        )


        # ------------------------
        # Forecast Chart
        # ------------------------
        st.subheader(
            "Sales Forecast Chart"
        )

        fig,ax=plt.subplots(
            figsize=(12,5)
        )

        ax.plot(
            data["Date"],
            data["Sales"],
            label="Actual Sales"
        )

        ax.plot(
            forecast["Date"],
            forecast["Predicted Sales"],
            linestyle="--",
            label="Forecast"
        )

        ax.legend()

        st.pyplot(fig)
