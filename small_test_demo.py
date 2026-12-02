import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

URL = "http://127.0.0.1:8000/predict"

# Beklenen kategoriler bu demo için elle belirlenmiştir.
# Bunlar resmi test kümesinin yerine geçmez.
tests = [
    (
        "I left my wallet on the airport bus with my bank card inside.",
        "lost_or_stolen_card",
    ),
    (
        "My new card arrived today. How do I activate it?",
        "activate_my_card",
    ),
    (
        "The ATM kept my card and would not return it.",
        "card_swallowed",
    ),
    (
        "I requested sixty pounds but the ATM only gave me twenty.",
        "wrong_amount_of_cash_received",
    ),
    (
        "My card works when inserted, but tapping it does nothing.",
        "contactless_not_working",
    ),
    (
        "I was charged twice for a single purchase at the bakery.",
        "transaction_charged_twice",
    ),
    (
        "I moved yesterday. How can I update my home address?",
        "edit_personal_details",
    ),
    (
        "Please tell me how to permanently close my account.",
        "terminate_account",
    ),
    (
        "How can I exchange euros for pounds inside the app?",
        "exchange_via_app",
    ),
    (
        "Why do you require me to verify my identity?",
        "why_verify_identity",
    ),
    (
        "Which documents should I upload to verify my identity?",
        "verify_my_identity",
    ),
    (
        "My card top-up is still pending after several hours.",
        "pending_top_up",
    ),
    (
        "My attempt to top up by card failed. What should I do?",
        "top_up_failed",
    ),
    ("", None),       # HTTP 422 bekliyoruz.
    ("   ", None),    # HTTP 422 bekliyoruz.
]

results = []

for number, (message, expected) in enumerate(tests, start=1):
    request = Request(
        URL,
        data=json.dumps({"text": message}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            status = response.status
            body = json.loads(response.read().decode("utf-8"))

    except HTTPError as error:
        status = error.code
        body = json.loads(error.read().decode("utf-8"))

    except URLError as error:
        raise SystemExit(
            f"API'ye ulaşılamadı. Sunucu açık mı?\n{error}"
        )

    predicted = body.get("category")
    confidence = body.get("confidence")

    if expected is None:
        passed = status == 422
    else:
        valid_score = (
            type(confidence) in (int, float)
            and 0 <= confidence <= 1
        )
        passed = (
            status == 200
            and predicted == expected
            and valid_score
        )

    result = {
        "test": number,
        "text": message,
        "expected": expected,
        "predicted": predicted,
        "confidence": confidence,
        "http_status": status,
        "passed": passed,
        "response": body,
    }
    results.append(result)

    print(f"\n{number:02d} | {'PASS' if passed else 'FAIL'}")
    print("Mesaj    :", repr(message))
    print("Beklenen :", expected if expected else "HTTP 422")
    print("Tahmin   :", predicted)
    print("Güven    :", confidence)
    print("HTTP     :", status)

with open("small_demo_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)

correct = sum(r["passed"] for r in results[:13])
validation_ok = sum(r["passed"] for r in results[13:])

print(f"\nKategori testleri: {correct}/13")
print(f"Boş mesaj kontrolleri: {validation_ok}/2")
print("Ayrıntılar small_demo_results.json dosyasına kaydedildi.")