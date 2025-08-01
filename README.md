# AI Document Image Reader to JSON

This project provides a Google Cloud Function that extracts structured information from document images (such as Salvadoran Passports and DUIs) using Google Cloud Vision for OCR and Gemini for intelligent data extraction. The function accepts a public image URL and returns a JSON object with the extracted fields.

## Features
- Accepts HTTP requests with a JSON payload containing an `image_url`.
- Downloads the image from the provided URL.
- Uses Google Cloud Vision API for OCR (text extraction).
- Uses Gemini (Google Generative AI) to extract structured data from the OCR text.
- Returns a JSON object with key fields (document type, name, number, dates, etc.).

## Requirements
- Python 3.8+
- Google Cloud account with Vision and Generative AI access
- API keys for Google Cloud Vision and Gemini

## Setup Instructions

### 1. Clone the repository
```sh
git clone <your-repo-url>
cd ai-document-image-reader-to-json
```

### 2. Create and activate a virtual environment
```sh
python3 -m venv venv
source venv/bin/activate
```


### 3. Install dependencies
```sh
pip install -r requirements.txt
```

### 4. (Optional) Set environment variable for macOS fork safety (fixes some memory issues)
```sh
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
```

### 5. Set up environment variables
Create a `.env` file in the project root or a `.envs/.env` file with the following content:
```
GEMINI_API_KEY=your-gemini-api-key-here
```

### 6. Run the function locally (for development)
You can use a tool like `functions-framework` to run the function locally:
```sh
functions-framework --target=extract_document_info --debug
```

## Usage
Send a POST request to the deployed endpoint with a JSON body:
```json
{
  "image_url": "https://example.com/path/to/document.jpg"
}
```

## Notes
- Never hardcode API keys in your code. Use environment variables or Google Secret Manager.
- For local development, the function will look for `.envs/.env` first, then `.env` in the root.
- The `OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES` export is recommended for macOS users to avoid certain memory issues with some Python libraries.

## License
MIT
