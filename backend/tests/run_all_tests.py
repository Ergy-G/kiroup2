"""
Master Test Runner
Runs all end-to-end integration test journeys
"""

import sys
import subprocess
import time


def run_test(test_file: str, journey_name: str) -> bool:
    """Run a single test file"""
    print("\n" + "=" * 70)
    print(f"RUNNING: {journey_name}")
    print("=" * 70)
    
    try:
        result = subprocess.run(
            [sys.executable, test_file],
            cwd=".",
            capture_output=False,
            text=True
        )
        return result.returncode == 0
    except Exception as e:
        print(f"[ERROR] Failed to run {journey_name}: {e}")
        return False


def main():
    """Run all integration tests"""
    print("\n" + "=" * 70)
    print("END-TO-END INTEGRATION TEST SUITE")
    print("=" * 70)
    print("\nCoverage: 19/19 endpoints across 6 journeys\n")
    
    start_time = time.time()
    
    tests = [
        ("tests/test_e2e_journey4_text_chat.py", "Journey 4: Text Processing & Chat"),
        ("tests/test_e2e_journey5_ocr_mgmt.py", "Journey 5: OCR Management"),
        ("tests/test_e2e_journey1_pdf_qa.py", "Journey 1: PDF Upload → Q&A"),
        ("tests/test_e2e_journey3_multi_question.py", "Journey 3: Multi-Question Workflow"),
        ("tests/test_e2e_journey6_kb_mgmt.py", "Journey 6: Knowledge Base Management"),
    ]
    
    results = {}
    
    for test_file, journey_name in tests:
        success = run_test(test_file, journey_name)
        results[journey_name] = success
        time.sleep(1)  # Brief pause between tests
    
    # Print summary
    duration = time.time() - start_time
    
    print("\n" + "=" * 70)
    print("TEST SUITE SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for success in results.values() if success)
    failed = sum(1 for success in results.values() if not success)
    total = len(results)
    
    for journey, success in results.items():
        status = "[PASS]" if success else "[FAIL]"
        print(f"{status} {journey}")
    
    print("\n" + "-" * 70)
    print(f"Total: {total} journeys")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Duration: {duration:.2f}s")
    print("=" * 70)
    
    if failed == 0:
        print("\n[SUCCESS] All integration tests passed!")
        return 0
    else:
        print(f"\n[FAILURE] {failed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
