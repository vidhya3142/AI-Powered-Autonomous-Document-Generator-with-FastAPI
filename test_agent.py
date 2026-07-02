"""
test_agent.py — smoke tests for the agent API.
Start the server first: python -m uvicorn main:app --reload
Then run: python test_agent.py
"""
import sys
import requests

BASE_URL = "http://localhost:8000"


def run_test(label: str, request: str, output_file: str) -> bool:
    print(f"\n{'='*55}\n{label}\n{'='*55}")

    resp = requests.post(f"{BASE_URL}/agent", json={"request": request}, timeout=180)

    if resp.status_code != 200:
        print(f"FAILED — HTTP {resp.status_code}: {resp.text}")
        return False

    # Metadata comes back in response headers
    print(f"Title:   {resp.headers.get('X-Document-Title')}")
    print(f"Summary: {resp.headers.get('X-Summary')}")
    print("Tasks:")
    for i, task in enumerate(resp.headers.get("X-Todo-List", "").split(" | "), 1):
        print(f"  {i}. {task}")

    # Response body is the raw .docx bytes
    with open(output_file, "wb") as f:
        f.write(resp.content)
    print(f"Saved → {output_file}")
    return True


if __name__ == "__main__":
    results = [
        run_test(
            "Test 1: Standard request",
            "Create a project proposal for a customer loyalty program for a retail company.",
            "test1_loyalty.docx",
        ),
        run_test(
            "Test 2: Ambiguous request",
            "We need a document for the new system. Cover technical details, costs, timeline and risks for both the tech team and executives.",
            "test2_system.docx",
        ),
    ]

    print(f"\n{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)
