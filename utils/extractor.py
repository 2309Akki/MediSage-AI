import re
import pandas as pd

def extract_patient_data(text: str):
    # Define patterns for required features
    patterns = {
        'age': r'Age[:\-]?\s*(\d+)',
        'gender': r'Gender[:\-]?\s*(Male|Female|Other)',
        'blood_type': r'Blood Type[:\-]?\s*([ABO][+-]?)',
        'medical_condition': r'Medical Condition[:\-]?\s*(.*)',
        'date_of_admission': r'Date of Admission[:\-]?\s*(\d{4}-\d{2}-\d{2})',
        'hospital': r'Hospital[:\-]?\s*(.*)',
        'insurance_provider': r'Insurance Provider[:\-]?\s*(.*)',
        'billing_amount': r'Billing Amount[:\-]?\s*(\d+(\.\d{2})?)',
        'room_number': r'Room Number[:\-]?\s*(\w+)',
        'admission_type': r'Admission Type[:\-]?\s*(Emergency|Elective|Urgent)',
        'procedure': r'Procedure[:\-]?\s*(.*)',
        'length_of_stay': r'Length of Stay[:\-]?\s*(\d+)',
        'readmission': r'Readmission[:\-]?\s*(Yes|No)',
        'outcome': r'Outcome[:\-]?\s*(.*)',
        'satisfaction': r'Satisfaction[:\-]?\s*(\d+)',
        'treatments': r'Treatments[:\-]?\s*(.*)',
        'discharge_date': r'Discharge Date[:\-]?\s*(\d{4}-\d{2}-\d{2})'
    }

    data = {}
    # Extract data based on defined patterns
    for field, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        data[field] = match.group(1).strip() if match else None

    # Print out extracted data for debugging
    print("Extracted Data (before DataFrame):", data)

    # Now, convert the data into a DataFrame
    # If data is already a dictionary, wrapping it in a list should work
    df = pd.DataFrame([data])  # Wrap the dictionary in a list to ensure 2D structure

    print("DataFrame (after conversion):")
    print(df)

    return df
