"""
Test Helper Utilities
Shared functions for integration testing
"""

import json
import time
from typing import Dict, Any, List


class TestLogger:
    """Logger for test execution"""
    
    def __init__(self, journey_name: str):
        self.journey_name = journey_name
        self.steps = []
        self.start_time = time.time()
    
    def log_step(self, step_name: str, status: str, details: str = ""):
        """Log a test step"""
        step = {
            "step": step_name,
            "status": status,
            "details": details,
            "timestamp": time.time() - self.start_time
        }
        self.steps.append(step)
        
        status_symbol = "[OK]" if status == "pass" else "[FAIL]"
        print(f"{status_symbol} {step_name}")
        if details:
            print(f"    {details}")
    
    def log_transformation(self, service: str, input_summary: str, output_summary: str):
        """Log data transformation"""
        print(f"  [{service}]")
        print(f"    Input:  {input_summary}")
        print(f"    Output: {output_summary}")
    
    def summary(self):
        """Print test summary"""
        passed = sum(1 for s in self.steps if s['status'] == 'pass')
        failed = sum(1 for s in self.steps if s['status'] == 'fail')
        total = len(self.steps)
        duration = time.time() - self.start_time
        
        print("\n" + "=" * 60)
        print(f"JOURNEY: {self.journey_name}")
        print("=" * 60)
        print(f"Total Steps: {total}")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")
        print(f"Duration: {duration:.2f}s")
        print("=" * 60)
        
        return failed == 0


def validate_response(response: Dict[str, Any], expected_keys: List[str]) -> bool:
    """Validate response contains expected keys"""
    for key in expected_keys:
        if key not in response:
            print(f"    Missing key: {key}")
            return False
    return True


def validate_text_quality(text: str, min_length: int = 10) -> bool:
    """Validate extracted text quality"""
    if not text or len(text) < min_length:
        return False
    
    # Check for Arabic characters
    has_arabic = any('\u0600' <= char <= '\u06FF' for char in text)
    
    return has_arabic or len(text) > min_length


def summarize_data(data: Any, max_length: int = 100) -> str:
    """Create summary of data for logging"""
    if isinstance(data, str):
        return f"'{data[:max_length]}...'" if len(data) > max_length else f"'{data}'"
    elif isinstance(data, bytes):
        return f"<bytes: {len(data)} bytes>"
    elif isinstance(data, dict):
        return f"<dict: {len(data)} keys>"
    elif isinstance(data, list):
        return f"<list: {len(data)} items>"
    else:
        return str(data)[:max_length]


def create_test_pdf_content() -> str:
    """Create Arabic test content for PDF"""
    return """
التمثيل الضوئي

التمثيل الضوئي هو عملية حيوية تقوم بها النباتات الخضراء والطحالب وبعض البكتيريا.
في هذه العملية، تستخدم النباتات ضوء الشمس لتحويل ثاني أكسيد الكربون والماء إلى جلوكوز وأكسجين.

المعادلة الكيميائية:
6CO₂ + 6H₂O + ضوء → C₆H₁₂O₆ + 6O₂

أهمية التمثيل الضوئي:
1. إنتاج الأكسجين اللازم للتنفس
2. توفير الغذاء للكائنات الحية
3. تنظيم نسبة ثاني أكسيد الكربون في الغلاف الجوي

المراحل الرئيسية:
- مرحلة التفاعلات الضوئية
- مرحلة التفاعلات اللاضوئية (دورة كالفن)
"""


def create_multi_question_text() -> str:
    """Create text for multi-question testing"""
    return """
الفيل الأفريقي

الفيل الأفريقي هو أكبر حيوان بري على وجه الأرض. يعيش في مناطق السافانا والغابات في أفريقيا.

الموطن:
يعيش الفيل الأفريقي في جنوب الصحراء الكبرى، خاصة في كينيا وتنزانيا وبوتسوانا.

الغذاء:
يتغذى الفيل على الأعشاب والأوراق واللحاء والفواكه. يستهلك الفيل البالغ حوالي 150 كيلوغرام من الطعام يومياً.

الخصائص:
- الوزن: 4000-7000 كيلوغرام
- الطول: 3-4 أمتار
- العمر: 60-70 سنة
- الخرطوم: يحتوي على أكثر من 40,000 عضلة
"""
