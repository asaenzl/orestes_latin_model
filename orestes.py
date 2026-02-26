import os
import time
from azure.cognitiveservices.vision.computervision import ComputerVisionClient
from dotenv import load_dotenv
from msrest.authentication import CognitiveServicesCredentials
from openai import AzureOpenAI

load_dotenv()

endpoint = os.getenv("ENDPOINT_URL", "put_your_variable")
deployment = os.getenv("DEPLOYMENT_NAME", "gpt-4o")
subscription_key = os.getenv("AZURE_OPENAI_API_KEY", "put_your_variable")
vision_endpoint = os.getenv("VISION_ENDPOINT", "put_your_variable")
vision_key = os.getenv("VISION_KEY", "put_your_variable")

client = AzureOpenAI(
    azure_endpoint=endpoint,
    api_key=subscription_key,
    api_version="2025-01-01-preview",
)

vision_client = ComputerVisionClient(
    vision_endpoint,
    CognitiveServicesCredentials(vision_key)
)


# ── OCR Function: Extract Text from Image ───────────────────────
def extract_text_from_image(image_path: str) -> str:
    print(f"Reading image: {image_path}")

    with open(image_path, "rb") as image_file:
        result = vision_client.read_in_stream(image_file, raw=True)

    # Get operation ID and wait for result
    operation_id = result.headers["Operation-Location"].split("/")[-1]

    while True:
        read_result = vision_client.get_read_result(operation_id)
        if read_result.status not in ["notStarted", "running"]:
            break
        time.sleep(1)

    # Extract all text lines
    extracted_text = ""
    if read_result.status == "succeeded":
        for page in read_result.analyze_result.read_results:
            for line in page.lines:
                extracted_text += line.text + " "

    return extracted_text.strip()


# ── Main Function: Analyze Latin Text ───────────────────────────
def analyze_latin(latin_text: str) -> str:
    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {
                "role": "system",
                "content": """You are an expert in Classical Latin and Ancient Roman history.
                When you receive a Latin text, respond in English with:
                1. TRANSCRIPTION: the clean and corrected text
                2. TRANSLATION: English translation
                3. LINGUISTIC ANALYSIS: key grammatical structure
                4. HISTORICAL CONTEXT: era, possible author or use, historical relevance
                Be precise and academic but accessible."""
            },
            {
                "role": "user",
                "content": f"Analyze this Latin text:\n\n{latin_text}"
            }
        ],
        temperature=0.3,
        max_tokens=1000
    )
    return response.choices[0].message.content


# ── Pipeline: Image → OCR → GPT-4o ──────────────────────────────
def analyze_image(image_path: str):
    print("─" * 50)
    print("STEP 1: Extracting text from image (OCR)...")
    latin_text = extract_text_from_image(image_path)

    if not latin_text:
        print("No text found in the image.")
        return

    print(f"Text extracted: {latin_text}")
    print("─" * 50)
    print("STEP 2: Analyzing with GPT-4o...")
    print("─" * 50)
    result = analyze_latin(latin_text)
    print(result)


# ── Run ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    analyze_image(r"sample8.jpg")