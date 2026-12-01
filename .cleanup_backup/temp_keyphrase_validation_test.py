
import importlib.util

spec = importlib.util.spec_from_file_location(
    "phrase_experiment",
    "temp_keyphrase_type_experiment.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

test_cases = {
    "en": [
        ("Auxiliary Power Units", "concept"),
        ("University Grants Commission", "entity"),
        ("procure Auxiliary Power", "fragment"),
        ("Minister highlighted India", "fragment"),
        ("Post Matric Scholarship", "entity"),
        ("Coffee Development Programme", "concept"),
        ("purchasing power tiller", "fragment"),
    ],
    "hi": [
        ("श्री नरेन्‍द्र मोदी", "entity"),
        ("प्रधानमंत्री श्री नरेन्‍द्र मोदी", "entity"),
        ("कृषि मंत्री श्री", "fragment"),
        ("प्रधानमंत्री श्री नरेन्‍द्र", "fragment"),
        ("स्वच्छता सेवा वितरण", "concept"),
        ("टाइटेनियम मिश्र धातु", "concept"),
        ("प्रधानमंत्री श्री नरेन्‍द्र", "fragment"),
        ("मंत्री श्री शिवराज", "fragment"),
        ("प्राकृतिक कृषि मिशन", "concept"),
        ("आयुर्वेद दिवस", "concept"),
    ],
    "mr": [
        ("पंतप्रधान नरेंद्र मोदी", "entity"),
        ("पंडित दीनदयाल उपाध्याय", "entity"),
        ("उत्कृष्टता केंद्र", "concept"),
        ("भारतीय राज्यघटनेचे शिल्पकार", "concept"),
        ("अमिरातीच्या राजदूतांनी घेतली", "fragment"),
        ("संपन्न पंतप्रधान नरेंद्र", "fragment"),
        ("आशीर्वादाचा दिवा", "concept"),
        ("राज्यपालांनी घेतले", "fragment"),
        ("पंतप्रधान नरेंद्र मोदी", "entity"),
    ],
}

passed = 0
failed = 0

for language, cases in test_cases.items():
    print(f"\n{'=' * 60}\nLANGUAGE: {language.upper()}")

    for phrase, expected in cases:
        actual = module.phrase_type(phrase, language)
        status = "PASS" if actual == expected else "FAIL"

        print(
            f"{status:4} | expected={expected:8} "
            f"| actual={actual:8} | {phrase}"
        )

        if actual == expected:
            passed += 1
        else:
            failed += 1

print(f"\nRESULT: {passed} passed, {failed} failed")
