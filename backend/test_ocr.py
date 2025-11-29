# -*- coding: utf-8 -*-
"""Quick test script for Tesseract OCR with Arabic text"""

import pytesseract
from PIL import Image, ImageDraw, ImageFont
import os
import sys

# Fix encoding for Windows console
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'E:\kid_pot\tesseract.exe'

print("Testing Tesseract OCR...\n")

# Test 1: Check if Tesseract is accessible
try:
    version = pytesseract.get_tesseract_version()
    print(f"✓ Tesseract version: {version}")
except Exception as e:
    print(f"✗ Error accessing Tesseract: {e}")
    sys.exit(1)

# Test 2: Create a simple test image with Arabic text
print("\nCreating test image with Arabic text...")
try:
    # Create a white image
    img = Image.new('RGB', (800, 200), color='white')
    draw = ImageDraw.Draw(img)
    
    # Try to use a font that supports Arabic, fallback to default
    try:
        # Windows Arabic font
        font = ImageFont.truetype("arial.ttf", 40)
    except:
        font = ImageFont.load_default()
    
    # Draw Arabic text
    arabic_text = "مرحباً بك في اختبار تيسيراكت"
    english_text = "Hello World - Testing 123"
    
    draw.text((50, 50), arabic_text, fill='black', font=font)
    draw.text((50, 120), english_text, fill='black', font=font)
    
    # Save the image
    test_image_path = "test_arabic.png"
    img.save(test_image_path)
    print(f"✓ Test image created: {test_image_path}")
    
except Exception as e:
    print(f"✗ Error creating test image: {e}")
    sys.exit(1)

# Test 3: Extract text from the image
print("\nExtracting text from image...")
try:
    # Test with Arabic + English
    extracted_text = pytesseract.image_to_string(
        Image.open(test_image_path), 
        lang='ara+eng'
    )
    print("\nExtracted text (ara+eng):")
    print("=" * 50)
    print(extracted_text)
    print("=" * 50)
    
    # Test with Arabic only
    extracted_arabic = pytesseract.image_to_string(
        Image.open(test_image_path), 
        lang='ara'
    )
    print("\nExtracted text (ara only):")
    print("=" * 50)
    print(extracted_arabic)
    print("=" * 50)
    
    print("\n✓ OCR test completed successfully!")
    
except Exception as e:
    print(f"✗ Error during OCR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Cleanup
try:
    if os.path.exists(test_image_path):
        os.remove(test_image_path)
        print(f"\nCleaned up test image")
except:
    pass

print("\nAll tests passed! Tesseract is ready to use.")
