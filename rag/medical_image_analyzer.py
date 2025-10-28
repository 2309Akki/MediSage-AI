import google.generativeai as genai
import os
from PIL import Image
from dotenv import load_dotenv
import PyPDF2
import pytesseract
import io

load_dotenv()

# Configure Gemini API
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

class MedicalImageAnalyzer:
    def __init__(self):
        self.model = genai.GenerativeModel('gemini-1.5-flash')
    
    def analyze_image(self, image_file):
        """Analyze medical images (X-ray, CT scan, MRI, etc.)"""
        try:
            image = Image.open(image_file)
            
            prompt = """You are a medical AI assistant. Analyze this medical image and provide:
            
1. **Type of Image**: Identify if it's an X-ray, CT scan, MRI, ultrasound, etc.
2. **Visible Structures**: Describe the anatomical structures visible
3. **Observations**: Note any abnormalities, lesions, or areas of concern
4. **Explanation in Simple Terms**: Explain what the image shows in easy-to-understand language for patients
5. **Recommendations**: Suggest if further medical consultation is needed

Important: This is for educational purposes only and should not replace professional medical advice."""
            
            response = self.model.generate_content([prompt, image])
            return response.text
        
        except Exception as e:
            return f"Error analyzing image: {str(e)}"
    
    def analyze_pdf_report(self, pdf_file):
        """Extract and analyze text from medical PDF reports"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            
            prompt = f"""You are a medical AI assistant. Analyze this medical report and provide:

1. **Report Type**: Identify the type of medical report
2. **Key Findings**: Summarize the main findings
3. **Test Results**: Highlight important test results and values
4. **Explanation in Simple Terms**: Explain the report in easy-to-understand language
5. **Action Items**: Suggest next steps or areas requiring attention

Medical Report:
{text}

Important: This is for educational purposes only and should not replace professional medical advice."""
            
            response = self.model.generate_content(prompt)
            return response.text
        
        except Exception as e:
            return f"Error analyzing PDF: {str(e)}"
    
    def analyze_scanned_document(self, image_file):
        """Use OCR to extract text from scanned documents and analyze"""
        try:
            image = Image.open(image_file)
            text = pytesseract.image_to_string(image)
            
            prompt = f"""You are a medical AI assistant. Analyze this scanned medical document and provide:

1. **Document Type**: Identify what type of medical document this is
2. **Key Information**: Extract and summarize important medical information
3. **Explanation in Simple Terms**: Explain the content in patient-friendly language
4. **Recommendations**: Suggest any follow-up actions

Extracted Text:
{text}

Important: This is for educational purposes only and should not replace professional medical advice."""
            
            response = self.model.generate_content(prompt)
            return response.text
        
        except Exception as e:
            return f"Error analyzing scanned document: {str(e)}"

# Initialize analyzer
medical_analyzer = MedicalImageAnalyzer()