import streamlit as st
import joblib
import pandas as pd
from utils.extractor import extract_patient_data
from datetime import datetime
from rag.rag_pipeline import load_medical_docs, get_vectorstore, ask_medical_bot
from rag.medical_image_analyzer import medical_analyzer
from database.db_manager import db
import os

# Page config
st.set_page_config(page_title="Surgerisk - AI Medical Assistant", layout="wide", initial_sidebar_state="collapsed")

# Load CSS
if os.path.exists("assets/styles.css"):
    with open("assets/styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'patient_profile_complete' not in st.session_state:
    st.session_state.patient_profile_complete = False
if 'chat_messages' not in st.session_state:
    st.session_state.chat_messages = []

# Load model and vectorstore once
@st.cache_resource
def load_models():
    pipeline = joblib.load("models/surgerisk_model.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")
    docs = load_medical_docs("data/medical_faq.csv")
    vectorstore = get_vectorstore(docs)
    return pipeline, label_encoder, vectorstore

# ========== AUTHENTICATION PAGES ==========

def show_login_page():
    st.markdown("""
    <div class="header">
        <h1>🏥 Surgerisk - AI Medical Assistant</h1>
        <p>Your intelligent healthcare companion for surgery outcomes and medical guidance</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        tab1, tab2 = st.tabs(["Login", "Register"])
        
        with tab1:
            st.subheader("🔐 Login to Your Account")
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            
            if st.button("Login", use_container_width=True):
                if username and password:
                    success, user_id = db.authenticate_user(username, password)
                    if success:
                        st.session_state.logged_in = True
                        st.session_state.user_id = user_id
                        st.session_state.username = username
                        
                        # Check if patient profile exists
                        profile = db.get_patient_profile(user_id)
                        if profile:
                            st.session_state.patient_profile_complete = True
                        
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Invalid username or password")
                else:
                    st.warning("Please enter both username and password")
        
        with tab2:
            st.subheader("📝 Create New Account")
            new_username = st.text_input("Username", key="reg_username")
            new_email = st.text_input("Email", key="reg_email")
            new_password = st.text_input("Password", type="password", key="reg_password")
            confirm_password = st.text_input("Confirm Password", type="password", key="reg_confirm")
            
            if st.button("Register", use_container_width=True):
                if new_username and new_email and new_password and confirm_password:
                    if new_password == confirm_password:
                        success, message = db.register_user(new_username, new_password, new_email)
                        if success:
                            st.success("Registration successful! Please login.")
                        else:
                            st.error(message)
                    else:
                        st.error("Passwords do not match")
                else:
                    st.warning("Please fill in all fields")

def show_patient_registration():
    st.markdown("""
    <div class="header">
        <h1>👤 Patient Profile Registration</h1>
        <p>Please complete your medical profile to get personalized predictions and assistance</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("🔒 All your medical data is encrypted and stored securely.")
    
    with st.form("patient_profile_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            blood_type = st.selectbox("Blood Type", ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
            medical_condition = st.text_area("Medical Condition(s)", "e.g., Hypertension, Diabetes")
        
        with col2:
            hospital = st.text_input("Preferred Hospital", "")
            admission_type = st.selectbox("Last Admission Type", ["Emergency", "Elective", "Urgent", "N/A"])
            procedure = st.text_input("Recent Procedure (if any)", "")
            treatments = st.text_area("Current Treatments", "e.g., Insulin therapy, Beta-blockers")
        
        submitted = st.form_submit_button("Save Profile", use_container_width=True)
        
        if submitted:
            patient_data = {
                'age': age,
                'gender': gender,
                'blood_type': blood_type,
                'medical_condition': medical_condition,
                'hospital': hospital,
                'admission_type': admission_type,
                'procedure': procedure,
                'treatments': treatments
            }
            
            success, message = db.save_patient_profile(st.session_state.user_id, patient_data)
            if success:
                st.session_state.patient_profile_complete = True
                st.success("Profile saved successfully!")
                st.rerun()
            else:
                st.error(message)
    
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.user_id = None
        st.session_state.patient_profile_complete = False
        st.rerun()

# ========== MAIN APPLICATION ==========

def show_main_app():
    pipeline, label_encoder, vectorstore = load_models()
    
    # Sidebar
    with st.sidebar:
        st.markdown(f"### 👤 Welcome, {st.session_state.username}!")
        
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.page = "home"
        if st.button("📊 My Predictions", use_container_width=True):
            st.session_state.page = "predictions"
        if st.button("💬 Chat Assistant", use_container_width=True):
            st.session_state.page = "chat"
        if st.button("🩺 Medical Image Analysis", use_container_width=True):
            st.session_state.page = "image_analysis"
        if st.button("👤 My Profile", use_container_width=True):
            st.session_state.page = "profile"
        
        st.markdown("---")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_id = None
            st.session_state.patient_profile_complete = False
            st.session_state.chat_messages = []
            st.rerun()
    
    # Initialize page if not set
    if 'page' not in st.session_state:
        st.session_state.page = "home"
    
    # Page routing
    if st.session_state.page == "home":
        show_home_page(pipeline, label_encoder)
    elif st.session_state.page == "predictions":
        show_predictions_page()
    elif st.session_state.page == "chat":
        show_chat_page(vectorstore)
    elif st.session_state.page == "image_analysis":
        show_image_analysis_page()
    elif st.session_state.page == "profile":
        show_profile_page()

def show_home_page(pipeline, label_encoder):
    st.markdown("""
    <div class="header">
        <h1>🔍 Surgerisk - Surgery Outcome Predictor</h1>
        <p>ML-powered surgery outcome prediction with personalized medical insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    input_method = st.radio("Select Input Method", ["Use My Profile", "Upload Patient Report", "Enter Custom Details"])
    
    if input_method == "Use My Profile":
        patient_profile = db.get_patient_profile(st.session_state.user_id)
        
        if patient_profile:
            st.subheader("📝 Your Current Profile")
            st.json(patient_profile)
            
            # Add additional required fields
            col1, col2 = st.columns(2)
            with col1:
                admission_date = st.date_input("Date of Admission", datetime.now())
                length_of_stay = st.number_input("Expected Length of Stay (days)", min_value=1, step=1, value=5)
            with col2:
                readmission = st.selectbox("Previous Readmission", ["No", "Yes"])
                satisfaction = st.slider("Satisfaction Score", 1, 10, 5)
            
            if st.button("Predict Outcome"):
                extracted_data = {
                    **patient_profile,
                    "date_of_admission": str(admission_date),
                    "length_of_stay": length_of_stay,
                    "readmission": readmission,
                    "satisfaction": satisfaction,
                    "discharge_date": "Unknown"
                }
                display_results(extracted_data, pipeline, label_encoder)
        else:
            st.warning("Please complete your profile first.")
    
    elif input_method == "Upload Patient Report":
        uploaded_file = st.file_uploader("📁 Upload Patient Report (.txt)", type=["txt"])
        if uploaded_file:
            raw_text = uploaded_file.read().decode("utf-8")
            extracted_data = extract_patient_data(raw_text)
            
            st.subheader("📝 Extracted Patient Details")
            st.json(extracted_data)
            display_results(extracted_data, pipeline, label_encoder)
    
    elif input_method == "Enter Custom Details":
        st.subheader("📝 Enter Patient Details")
        
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            blood_type = st.selectbox("Blood Type", ["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
            medical_condition = st.text_area("Medical Condition(s)", "Hypertension, Diabetes")
            admission_date = st.date_input("Date of Admission")
        
        with col2:
            hospital = st.text_input("Hospital Name", "St. Mary's Medical Center")
            admission_type = st.selectbox("Admission Type", ["Emergency", "Elective", "Urgent"])
            procedure = st.text_input("Procedure", "Coronary Artery Bypass Surgery")
            length_of_stay = st.number_input("Length of Stay (days)", min_value=1, step=1)
            readmission = st.selectbox("Readmission", ["No", "Yes"])
        
        satisfaction = st.slider("Satisfaction (1-10)", min_value=1, max_value=10, value=5)
        treatments = st.text_area("Treatments", "Insulin therapy, Beta-blockers")
        
        if st.button("Predict Outcome"):
            extracted_data = {
                "age": age,
                "gender": gender,
                "blood_type": blood_type,
                "medical_condition": medical_condition,
                "date_of_admission": str(admission_date),
                "hospital": hospital,
                "admission_type": admission_type,
                "procedure": procedure,
                "length_of_stay": length_of_stay,
                "readmission": readmission,
                "satisfaction": satisfaction,
                "treatments": treatments,
                "discharge_date": "Unknown"
            }
            
            st.subheader("📝 Entered Patient Details")
            st.json(extracted_data)
            display_results(extracted_data, pipeline, label_encoder)

def display_results(extracted_data, pipeline, label_encoder):
    df = pd.DataFrame([extracted_data])
    try:
        prediction = pipeline.predict(df)[0]
        predicted_class = label_encoder.inverse_transform([prediction])[0]
        predicted_class_display = (
            "Need Further Diagnosis" if pd.isna(predicted_class) or str(predicted_class).lower() == 'nan'
            else str(predicted_class).title()
        )
        
        proba = pipeline.predict_proba(df)[0]
        confidence = max(proba)
        
        suggest_diagnostics = predicted_class_display.lower() in ["complication", "high risk", "critical", "risk", "moderate", "complex"]
        base_days = int(extracted_data.get("length_of_stay", 5)) or 5
        recovery_days = base_days + (5 if suggest_diagnostics else 0)
        
        # Display results
        st.markdown("<div class='result-box'>", unsafe_allow_html=True)
        st.success(f"✅ **Surgery Outcome:** {predicted_class_display}")
        st.info(f"📈 **Confidence Score:** {confidence:.2f}")
        st.warning(f"⏳ **Estimated Recovery Days:** {recovery_days}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        advice = (
            "Additional diagnostics are **recommended**." if suggest_diagnostics or confidence < 0.75
            else "No further diagnostics needed at this time."
        )
        st.markdown(f"🧑‍⚕️ **Doctor's Advice:** {advice}")
        
        # Save prediction to database
        db.save_prediction(
            st.session_state.user_id,
            predicted_class_display,
            confidence,
            recovery_days,
            extracted_data
        )
        
        # Download report
        result_summary = f"""
🧾 Surgerisk Prediction Report
Patient: {st.session_state.username}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Predicted Outcome: {predicted_class_display}
Confidence Score: {confidence:.2f}
Estimated Recovery Days: {recovery_days}
Doctor's Advice: {advice}

Input Details:
{pd.DataFrame([extracted_data]).to_string()}
"""
        st.download_button(
            label="⬇️ Download Prediction Report",
            data=result_summary,
            file_name=f"surgerisk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

def show_predictions_page():
    st.markdown("""
    <div class="header">
        <h1>📊 My Prediction History</h1>
        <p>View your past surgery outcome predictions</p>
    </div>
    """, unsafe_allow_html=True)
    
    predictions = db.get_user_predictions(st.session_state.user_id, limit=20)
    
    if predictions:
        st.subheader(f"📋 Last {len(predictions)} Predictions")
        
        for idx, (outcome, confidence, recovery_days, created_at) in enumerate(predictions, 1):
            with st.expander(f"Prediction #{idx} - {created_at}"):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Outcome", outcome)
                with col2:
                    st.metric("Confidence", f"{confidence:.2f}")
                with col3:
                    st.metric("Recovery Days", recovery_days)
    else:
        st.info("No predictions yet. Make your first prediction on the Home page!")

def show_chat_page(vectorstore):
    st.markdown("""
    <div class="header">
        <h1>💬 Medical Chat Assistant</h1>
        <p>Ask questions about your health, treatments, and recovery</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load chat history from database
    if not st.session_state.chat_messages:
        chat_history = db.get_chat_history(st.session_state.user_id)
        st.session_state.chat_messages = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": msg}
            for i, (user_msg, bot_msg, _) in enumerate(chat_history)
            for msg in [user_msg, bot_msg]
        ]
    
    # Display chat history
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask about symptoms, surgery, or recovery..."):
        # Add user message
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get patient profile for context
        patient_profile = db.get_patient_profile(st.session_state.user_id)
        chat_history = db.get_chat_history(st.session_state.user_id, limit=10)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ask_medical_bot(prompt, vectorstore, patient_profile, chat_history)
                st.markdown(response)
        
        # Add assistant message
        st.session_state.chat_messages.append({"role": "assistant", "content": response})
        
        # Save to database
        db.save_chat(st.session_state.user_id, prompt, response)
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_messages = []
        st.rerun()

def show_image_analysis_page():
    st.markdown("""
    <div class="header">
        <h1>🩺 Medical Image & Report Analysis</h1>
        <p>Upload X-rays, scans, or medical reports for AI analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.warning("⚠️ **Disclaimer**: This analysis is for educational purposes only and should not replace professional medical advice. Always consult with your healthcare provider.")
    
    analysis_type = st.radio("Select Analysis Type", 
                             ["Medical Image (X-ray, CT, MRI)", "PDF Medical Report", "Scanned Document"])
    
    if analysis_type == "Medical Image (X-ray, CT, MRI)":
        uploaded_file = st.file_uploader("Upload Medical Image", type=["jpg", "jpeg", "png", "dcm"])
        
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded Medical Image", use_container_width=True)
            
            if st.button("🔍 Analyze Image"):
                with st.spinner("Analyzing image..."):
                    analysis = medical_analyzer.analyze_image(uploaded_file)
                    st.markdown("### 📋 Analysis Results")
                    st.markdown(analysis)
                    
                    # Save to database
                    db.save_image_analysis(st.session_state.user_id, "Medical Image", analysis)
                    
                    # Download button
                    st.download_button(
                        label="⬇️ Download Analysis",
                        data=analysis,
                        file_name=f"image_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
    
    elif analysis_type == "PDF Medical Report":
        uploaded_file = st.file_uploader("Upload PDF Report", type=["pdf"])
        
        if uploaded_file:
            if st.button("🔍 Analyze Report"):
                with st.spinner("Analyzing PDF report..."):
                    analysis = medical_analyzer.analyze_pdf_report(uploaded_file)
                    st.markdown("### 📋 Analysis Results")
                    st.markdown(analysis)
                    
                    # Save to database
                    db.save_image_analysis(st.session_state.user_id, "PDF Report", analysis)
                    
                    # Download button
                    st.download_button(
                        label="⬇️ Download Analysis",
                        data=analysis,
                        file_name=f"pdf_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
    
    elif analysis_type == "Scanned Document":
        uploaded_file = st.file_uploader("Upload Scanned Document", type=["jpg", "jpeg", "png"])
        
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded Scanned Document", use_container_width=True)
            
            if st.button("🔍 Analyze Document"):
                with st.spinner("Extracting and analyzing text..."):
                    analysis = medical_analyzer.analyze_scanned_document(uploaded_file)
                    st.markdown("### 📋 Analysis Results")
                    st.markdown(analysis)
                    
                    # Save to database
                    db.save_image_analysis(st.session_state.user_id, "Scanned Document", analysis)
                    
                    # Download button
                    st.download_button(
                        label="⬇️ Download Analysis",
                        data=analysis,
                        file_name=f"scan_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )

def show_profile_page():
    st.markdown("""
    <div class="header">
        <h1>👤 My Profile</h1>
        <p>View and update your medical information</p>
    </div>
    """, unsafe_allow_html=True)
    
    patient_profile = db.get_patient_profile(st.session_state.user_id)
    
    if patient_profile:
        st.subheader("📋 Current Profile Information")
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"**Age:** {patient_profile.get('age', 'N/A')}")
            st.info(f"**Gender:** {patient_profile.get('gender', 'N/A')}")
            st.info(f"**Blood Type:** {patient_profile.get('blood_type', 'N/A')}")
            st.info(f"**Medical Conditions:** {patient_profile.get('medical_condition', 'N/A')}")
        
        with col2:
            st.info(f"**Hospital:** {patient_profile.get('hospital', 'N/A')}")
            st.info(f"**Admission Type:** {patient_profile.get('admission_type', 'N/A')}")
            st.info(f"**Procedure:** {patient_profile.get('procedure', 'N/A')}")
            st.info(f"**Treatments:** {patient_profile.get('treatments', 'N/A')}")
        
        st.markdown("---")
        
        if st.button("🔄 Update Profile"):
            st.session_state.patient_profile_complete = False
            st.rerun()
    else:
        st.warning("No profile found. Please complete your profile.")
        if st.button("Create Profile"):
            st.session_state.patient_profile_complete = False
            st.rerun()

# ========== MAIN EXECUTION ==========

def main():
    if not st.session_state.logged_in:
        show_login_page()
    elif not st.session_state.patient_profile_complete:
        show_patient_registration()
    else:
        show_main_app()

if __name__ == "__main__":
    main()

# Footer
st.markdown("""
<div class="footer">
    Made with ❤️ for healthcare AI | © 2025 Surgerisk AI Labs
</div>
""", unsafe_allow_html=True)