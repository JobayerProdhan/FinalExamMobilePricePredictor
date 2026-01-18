import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import pickle
import gradio as gr  # type: ignore

# Load trained model
with open("Best_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

# Prediction function
def predict_price(
    battery_power, blue, clock_speed, dual_sim, fc, four_g,
    int_memory, m_dep, mobile_wt, n_cores, pc, px_height,
    px_width, ram, sc_h, sc_w, talk_time, three_g,
    touch_screen, wifi
):
    # Feature engineering (must match training)
    screen_area = sc_h * sc_w
    pixel_area = px_height * px_width
    battery_per_talk_time = battery_power / talk_time if talk_time != 0 else 0
    ram_per_core = ram / n_cores if n_cores != 0 else 0
    total_camera = pc + fc

    # Create DataFrame
    input_data = pd.DataFrame([[
        battery_power, blue, clock_speed, dual_sim, fc, four_g,
        int_memory, m_dep, mobile_wt, n_cores, pc,
        px_height, px_width, ram, sc_h, sc_w,
        talk_time, three_g, touch_screen, wifi,
        screen_area, pixel_area, battery_per_talk_time,
        ram_per_core, total_camera
    ]], columns=[
        'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
        'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc',
        'px_height', 'px_width', 'ram', 'sc_h', 'sc_w',
        'talk_time', 'three_g', 'touch_screen', 'wifi',
        'screen_area', 'pixel_area', 'battery_per_talk_time',
        'ram_per_core', 'total_camera'
    ])

    # Prediction
    prediction = loaded_model.predict(input_data)[0]

    price_map = {
        0: "Low Price",
        1: "Medium Price",
        2: "High Price",
        3: "Very High Price"
    }

    return price_map[prediction]

# Gradio inputs
inputs = [
    gr.Number(label="Battery Power (mAh)", value=1800),
    gr.Checkbox(label="Bluetooth"),
    gr.Number(label="Clock Speed (GHz)", value=2.2),
    gr.Checkbox(label="Dual SIM"),
    gr.Number(label="Front Camera (MP)", value=8),
    gr.Checkbox(label="4G"),
    gr.Number(label="Internal Memory (GB)", value=64),
    gr.Number(label="Mobile Depth (cm)", value=0.5),
    gr.Number(label="Mobile Weight (g)", value=160),
    gr.Number(label="CPU Cores", value=8),
    gr.Number(label="Primary Camera (MP)", value=16),
    gr.Number(label="Pixel Height", value=1200),
    gr.Number(label="Pixel Width", value=2400),
    gr.Number(label="RAM (MB)", value=4096),
    gr.Number(label="Screen Height (cm)", value=15),
    gr.Number(label="Screen Width (cm)", value=7),
    gr.Number(label="Talk Time (hrs)", value=18),
    gr.Checkbox(label="3G"),
    gr.Checkbox(label="Touch Screen"),
    gr.Checkbox(label="WiFi")
]

# Output
output = gr.Textbox(label="Predicted Mobile Price Range")

# Interface
app = gr.Interface(
    fn=predict_price,
    inputs=inputs,
    outputs=output,
    title="📱 Mobile Price Range Predictor",
    description="Enter mobile specifications to predict price category (Low / Medium / High / Very High)."
)

# Launch
app.launch()
