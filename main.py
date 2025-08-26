import os
import functions_framework
import json
import re
import requests
# TODO check if we only install this lib to avoid all google cloud unused libs
from google.cloud import vision_v1
import google.generativeai as genai
from dotenv import load_dotenv

# --- Configuration ---

# Use environment variables or Google Secret Manager for secure handling.
# Load from .envs/.env first, then fallback to .env in the root
dotenv_loaded = load_dotenv(dotenv_path=os.path.join(
    os.path.dirname(__file__), ".envs/.env"))
if not dotenv_loaded:
    load_dotenv()  # fallback to .env in the project root

# Validate and assign GEMINI_API_KEY from environment
YOUR_ACTUAL_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not YOUR_ACTUAL_GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable not set. Please set it in your .env file, .envs/.env, or deployment environment.")


# Initialize Google Cloud Vision API client
vision_client = vision_v1.ImageAnnotatorClient()

# Initialize Gemini model with the raw API key for testing
try:
    # genai.configure()  # <<< No argument needed; it reads from GOOGLE_API_KEY env var
    genai.configure(api_key=YOUR_ACTUAL_GEMINI_API_KEY)

except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    # In a real function, you might want to return an error immediately here
    # rather than proceeding, as subsequent calls will fail.

gemini_text_model = genai.GenerativeModel('gemini-2.0-flash')


# --- Cloud Function Entry Point (Fully Synchronous) ---
@functions_framework.http
def extract_document_info(request):
    """
    Cloud Function that extracts specific information from document images
    from a public HTTP/HTTPS URL, using Google Cloud Vision for OCR and Gemini
    for structured extraction. This is a synchronous function.
    """
    request_json = request.get_json(silent=True)
    if not request_json:
        return json.dumps({"error": "No JSON payload provided in the request."}), 400

    image_url = request_json.get('image_url')
    if not image_url:
        return json.dumps({"error": "Missing 'image_url' in the request payload."}), 400

    # Validate and fetch the image from the public URL
    if not (image_url.startswith("http://") or image_url.startswith("https://")):
        return json.dumps({"error": "Invalid image_url format. Must be an http(s):// URL."}), 400

    image_content_bytes = None
    try:
        print(f"Attempting to download image from public URL: {image_url}")
        # Added timeout for safety
        response = requests.get(image_url, stream=True, timeout=10)
        response.raise_for_status()  # Raise an HTTPError for bad responses (4xx or 5xx)
        image_content_bytes = response.content  # Get the raw content bytes
        print(
            f"Successfully downloaded image from public URL. Size: {len(image_content_bytes)} bytes")
    except requests.exceptions.Timeout:
        print(f"Timeout occurred while downloading image from {image_url}")
        return json.dumps({"error": f"Image download timed out from URL: {image_url}"}), 408
    except requests.exceptions.RequestException as e:
        print(f"Error downloading image from public URL: {e}")
        return json.dumps({"error": f"Failed to download image from URL: {e}"}), 500
    except Exception as e:
        print(
            f"An unexpected error occurred while downloading from public URL: {e}")
        return json.dumps({"error": f"Unexpected error with URL download: {e}"}), 500

    if not image_content_bytes:
        return json.dumps({"error": "No image content received after download attempt."}), 400

    # --- Step 1: OCR optical character recognition with Google Cloud Vision API ---
    vision_image = vision_v1.Image(content=image_content_bytes)
    features = [vision_v1.Feature(
        type_=vision_v1.Feature.Type.DOCUMENT_TEXT_DETECTION)]
    request_vision = {"image": vision_image, "features": features}

    document_text = ""
    try:
        print("SETP 1: Calling Cloud Vision API for OCR optical character recognition...")
        response_vision = vision_client.batch_annotate_images(
            requests=[request_vision])
        full_text_annotation = response_vision.responses[0].full_text_annotation

        if full_text_annotation and full_text_annotation.text:
            document_text = full_text_annotation.text
            print(
                f"OCR optical character recognition successful. Extracted text length: {len(document_text)} characters.")
            print(
                f"Extracted text (first 500 chars): {document_text[:500]}...")
        else:
            return json.dumps({"error": "No significant text detected in the image by Cloud Vision API."}), 404

    except Exception as e:
        print(f"Error calling Cloud Vision API: {e}")
        return json.dumps({"error": f"Cloud Vision API failed to process image: {e}"}), 500

    # --- Step 2: Intelligent Extraction with Gemini Model ---
    gemini_prompt = f"""
    You are an expert at extracting structured information from various types of documents.
Analyze the following text from a document and determine its type.
Based on the document type, extract specific information and return it as a JSON object.

**Document Types and Fields to Extract:**

- **Passport or Documento Único de Identidad (DUI):**
    - 'document_type': "Passport" or "DUI".
    - 'full_name': The complete full name.
    - 'document_number': The unique identification number.
    - 'date_of_birth': The person's date of birth in DD/MM/YYYY format.
    - 'nationality': The person's nationality.
    - 'date_of_issue': The date the document was issued in DD/MM/YYYY format.
    - 'date_of_expiry': The date the document expires in DD/MM/YYYY format.
    - 'gender': The person's gender (e.g., "M", "F").
    - 'place_of_birth': The person's place of birth.
    - 'marital_status': (Only for DUI) The person's marital status. Set to null if not a DUI.
    - 'profession_or_occupation': (Only for DUI) The person's profession or occupation. Set to null if not a DUI.

- **Proof of Employment:**
    - 'document_type': "Proof of Employment".
    - 'employee_name': The full name of the employee.
    - 'employer_name': The name of the company or employer.
    - 'job_title': The employee's official job title.
    - 'salary': The employee's salary in number format (avoid currency like USD and symbol $).
    - 'date_of_hire': The start date of employment in DD/MM/YYYY format.
    - 'employment_status': (e.g., "Full-time", "Part-time", "Contract").
    - 'company_address': The address of the employer.
    - 'document_date': The date the proof of employment document was issued.

Strictly respond with only the JSON object. Do not include any additional text or formatting outside the JSON. If a field is not found or is ambiguous, set its value to `null`.

Document Text:
    ---
    {document_text}
    ---
    """

    extracted_data = {}
    try:
        print("STEP 2: Sending extracted text to Gemini model...")
        gemini_response = gemini_text_model.generate_content(gemini_prompt)

        if not gemini_response or not gemini_response.text:
            print("Gemini returned an empty or invalid response.")
            return json.dumps({"error": "Gemini model returned an empty response."}), 500

        extracted_json_string = gemini_response.text
        extracted_json_string = re.sub(
            r'```json\n(.*)```', r'\1', extracted_json_string, flags=re.DOTALL)
        extracted_json_string = extracted_json_string.strip()

        extracted_data = json.loads(extracted_json_string)
        print("Gemini extraction successful.")

    except json.JSONDecodeError as e:
        print(f"Gemini output was not valid JSON: {e}")
        print(
            f"Raw Gemini response (attempted to parse): {extracted_json_string}")
        return json.dumps({
            "error": "Gemini model did not return valid JSON.",
            "details": str(e),
            "gemini_raw_output_start": extracted_json_string[:500] + "..." if len(extracted_json_string) > 500 else extracted_json_string
        }), 500
    except Exception as e:
        print(f"Error with Gemini model or response: {e}")
        return json.dumps({"error": f"Gemini model processing failed: {e}"}), 500

    return json.dumps(extracted_data), 200
