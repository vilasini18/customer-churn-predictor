import joblib
import pandas as pd

def predict_churn(age, tenure_months, monthly_charges, total_charges,
                  num_products, has_internet, has_phone, contract_type, payment_method):

    contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
    payment_map = {'Bank transfer': 0, 'Credit card': 1, 'Electronic check': 2}

    input_data = pd.DataFrame([{
        'age': age,
        'tenure_months': tenure_months,
        'monthly_charges': monthly_charges,
        'total_charges': total_charges,
        'num_products': num_products,
        'has_internet': has_internet,
        'has_phone': has_phone,
        'contract_type': contract_map[contract_type],
        'payment_method': payment_map[payment_method]
    }])

    model = joblib.load('model/churn_model.pkl')
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    return prediction, probability
