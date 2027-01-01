import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Food Delivery Time Predictor",
    page_icon= "🛵",
    layout="centered",
)

@st.cache_resource #Cache the pipeline so that app stays fast
def load_pipeline():
    return joblib.load("models/lgbm_delivery_pipeline.joblib")

pipeline= load_pipeline()

st.title("🛵 Food Delivery Time Predictor")
st.markdown("Predict expected delivery time (`Time_taken(min)`) using tuned **LightGBM**")
st.caption("Pipeline trained on 45,593 delivery orders (**Test MAE: ±3.14 min | R²: 0.8237**).")
st.divider()

with st.form("prediction_form"):
    st.subheader("Enter Order & Delivery Details")
    col1, col2 = st.columns(2)

    with col1:
        distance= st.number_input(
            "Distance (KM)", min_value=0.5, max_value= 30.0, value=6.5, step=0.5
        )
        prep_time= st.number_input(
            "Prep Time (Min)", min_value=0.0, max_value=60.0, value=15.0, step=1.0 
        )
        traffic= st.selectbox(
            "Road Traffic Density", ["Low", "Medium", "High", "Jam"], index=1
        )
        weather= st.selectbox(
            "Weather Conditions",
            ["Sunny", "Cloudy", "Windy", "Fog", "Stormy", "Sandstorms"], index=1
        )
        city= st.selectbox(
            "City Type", ["Metropolitian","Urban","Semi-Urban"], index=0
        )
        festival= st.selectbox("Festival Day?",["No","Yes"], index=0)
        order_type= st.selectbox(
            "Type of Order",["Meal", "Snack", "Drinks", "Buffet"],index=0
        )

    with col2:
        age= st.slider("Delivery Person Age", min_value=18, max_value=50, value=28)
        ratings= st.slider(
            "Delivery Person Rating", min_value=1.0, max_value=5.0, value=4.6, step=0.1
        )
        vehicle_type= st.selectbox(
            "Type of Vehicle",["motorcycle", "scooter", "electric_scooter", "bicycle"], index=0
        )
        vehicle_condition= st.selectbox(
            "Vehicle Condition (0=Poor, 1=Average, 2=Good)", [0,1,2], index=2
        )
        multiple_deliveries= st.selectbox(
            "Multiple Deliveries on Route", [0,1,2,3], index=0
        )
        day_of_week= st.selectbox(
            "Order Day of Week (0=Monday .... 6=Sunday)", [0,1,2,3,4,5,6], index=4
        )
        order_hour= st.slider("Order Hour (0-23)", min_value=0, max_value=23, value=19)
        submitted= st.form_submit_button("Predict Delivery Time",use_container_width=True)

if submitted:
    input_data= pd.DataFrame(
        [
            {
                "Delivery_person_Age": float(age),
                "Delivery_person_Ratings": float(ratings),
                "Weatherconditions": weather,
                "Road_traffic_density": traffic,
                "Vehicle_condition": int(vehicle_condition),
                "Type_of_order": order_type,
                "Type_of_vehicle": vehicle_type,
                "multiple_deliveries": float(multiple_deliveries),
                "Festival": festival,
                "City": city,
                "Order_DayOfWeek": int(day_of_week),
                "Order_Hour": float(order_hour),
                "Prep_Time(Min)": float(prep_time),
                "Distance(KM)": float(distance),
            }
        ]
    )
    prediction= pipeline.predict(input_data)[0]
    low_est= max(1.0, prediction-3.14)
    high_est= prediction+3.14

    st.success(f"### Estimated Delivery Time: **{prediction:.1f} minutes**")
    st.caption(
        f"Expected Range Based On Model MAE (±3.14 min): **{low_est:.1f} - {high_est:.1f} minutes**"
    )