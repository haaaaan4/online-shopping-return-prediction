import streamlit as st
import pandas as pd
import joblib


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Online Shopping Return Predictor",
    page_icon="📦",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(
        "return_prediction_model.pkl"
    )


try:

    model = load_model()

except Exception as e:

    st.error(
        "❌ Could not load the prediction model."
    )

    st.code(str(e))

    st.stop()


# ============================================================
# HEADER
# ============================================================

st.title(
    "📦 Online Shopping Return Prediction"
)

st.markdown(
    """
    Predict whether an online shopping order is likely to
    be **Returned** or **Not Returned** using machine learning.
    """
)

st.divider()


# ============================================================
# CUSTOMER INFORMATION
# ============================================================

st.subheader("👤 Customer Information")

col1, col2 = st.columns(2)


with col1:

    customer_age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=69,
        value=30,
        step=1
    )


with col2:

    customer_gender = st.selectbox(
        "Customer Gender",
        [
            "Male",
            "Female",
            "Other"
        ]
    )


# ============================================================
# ORDER INFORMATION
# ============================================================

st.subheader("🛒 Order Information")

col1, col2 = st.columns(2)


with col1:

    product_category = st.selectbox(
        "Product Category",
        [
            "Electronics",
            "Fashion",
            "Sports",
            "Home & Living",
            "Groceries",
            "Beauty"
        ]
    )


with col2:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Credit Card",
            "Debit Card",
            "Cash on Delivery",
            "UPI",
            "Wallet"
        ]
    )


# ============================================================
# ORDER DETAILS
# ============================================================

st.subheader("📊 Order Details")

col1, col2, col3 = st.columns(3)


with col1:

    order_value_usd = st.number_input(
        "Order Value (USD)",
        min_value=5.57,
        max_value=1499.37,
        value=500.0,
        step=10.0
    )


with col2:

    delivery_time_days = st.number_input(
        "Delivery Time (Days)",
        min_value=1,
        max_value=14,
        value=5,
        step=1
    )


with col3:

    customer_rating = st.slider(
        "Customer Rating",
        min_value=1.0,
        max_value=5.0,
        value=3.0,
        step=0.1
    )


# ============================================================
# ORDER DATE
# ============================================================

st.subheader("📅 Order Date")

order_date = st.date_input(
    "Select Order Date",
    value=pd.Timestamp("2022-01-01")
)


# ============================================================
# PREDICT BUTTON
# ============================================================

st.divider()

predict_button = st.button(
    "🔮 Predict Return",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    try:

        # ----------------------------------------------------
        # CREATE INPUT DATAFRAME
        # ----------------------------------------------------

        input_data = pd.DataFrame(
            {
                "customer_age": [
                    customer_age
                ],

                "customer_gender": [
                    customer_gender
                ],

                "product_category": [
                    product_category
                ],

                "payment_method": [
                    payment_method
                ],

                "order_value_usd": [
                    order_value_usd
                ],

                "delivery_time_days": [
                    delivery_time_days
                ],

                "customer_rating": [
                    customer_rating
                ],

                "order_year": [
                    order_date.year
                ],

                "order_month": [
                    order_date.month
                ],

                "order_day": [
                    order_date.day
                ],

                "order_dayofweek": [
                    order_date.weekday()
                ]
            }
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            input_data
        )[0]


        # ----------------------------------------------------
        # PROBABILITY
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            input_data
        )[0]


        classes = model.classes_


        probability_dict = dict(
            zip(
                classes,
                probabilities
            )
        )


        returned_probability = (
            float(
                probability_dict.get(
                    "Yes",
                    0
                )
            ) * 100
        )


        not_returned_probability = (
            float(
                probability_dict.get(
                    "No",
                    0
                )
            ) * 100
        )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.subheader(
            "🎯 Prediction Result"
        )


        if prediction == "Yes":

            st.error(
                "📦 This order is predicted to be **RETURNED**."
            )

        else:

            st.success(
                "✅ This order is predicted to be **NOT RETURNED**."
            )


        # ----------------------------------------------------
        # PROBABILITIES
        # ----------------------------------------------------

        col1, col2 = st.columns(2)


        with col1:

            st.metric(
                "📦 Return Probability",
                f"{returned_probability:.2f}%"
            )


        with col2:

            st.metric(
                "✅ Not Return Probability",
                f"{not_returned_probability:.2f}%"
            )


        # ----------------------------------------------------
        # PROBABILITY BAR
        # ----------------------------------------------------

        st.write(
            "### 📊 Return Probability"
        )

        st.progress(
            int(
                max(
                    0,
                    min(
                        100,
                        round(
                            returned_probability
                        )
                    )
                )
            )
        )


        # ----------------------------------------------------
        # INPUT SUMMARY
        # ----------------------------------------------------

        with st.expander(
            "📋 View Order Details"
        ):

            st.write(
                f"**Customer Age:** {customer_age}"
            )

            st.write(
                f"**Gender:** {customer_gender}"
            )

            st.write(
                f"**Product:** {product_category}"
            )

            st.write(
                f"**Payment:** {payment_method}"
            )

            st.write(
                f"**Order Value:** ${order_value_usd:.2f}"
            )

            st.write(
                f"**Delivery Time:** "
                f"{delivery_time_days} days"
            )

            st.write(
                f"**Customer Rating:** "
                f"{customer_rating:.1f}/5"
            )

            st.write(
                f"**Order Date:** "
                f"{order_date}"
            )


    except Exception as e:

        st.error(
            "❌ Prediction failed."
        )

        st.code(
            str(e)
        )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📦 About")

    st.write(
        """
        This application predicts whether an online
        shopping order is likely to be returned.

        ### Model

        Random Forest Classifier

        ### Dataset

        Ecommerce Customer Behavior Dataset

        ### Features

        • Customer age  
        • Customer gender  
        • Product category  
        • Payment method  
        • Order value  
        • Delivery time  
        • Customer rating  
        • Order date
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Built with Python • Scikit-learn • Streamlit"
)
