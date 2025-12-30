import pandas as pd
import numpy as np
import joblib

# MODEL:
# =============================================================
save_path = r"C:\Users\sivan\Desktop\ML_DATASET\K_MEANS\SHOPPING_MALL\CUSTOMER_SEGMENTATION.pkl"

model = joblib.load(save_path)

# USER:
# ===============================================================
user = input ("ENTER ==> Age,Gender,Annual_Income,Spending_Score")

# CONVERT_INPUT_STRING_TO_ARRAY
# ===============================================================
user =np.array (list(map(float,user.split(','))))

# 1DIA_2DIA:
# ================================================================
user_input = user.reshape(1,-1)

# PREDICTION:
# =================================================================
pred = model.predict(user_input)

print(f"YOU_R_OUR_ {pred[0]} CLASS_CUSTOMER,CONGRATULATIONS\n")