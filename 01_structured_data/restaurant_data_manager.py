"""Command-line knowledge base manager for the structured restaurant data."""

from pathlib import Path
from typing import List, Optional
import io
import json
import os
import shutil
import sys
import unittest
from unittest.mock import patch

import ollama
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).parent.resolve()
FILEPATH = str((BASE_DIR / ".." / "data" / "restaurants_structured.json").resolve())
BACKUP_PATH = FILEPATH + ".bak"

EXAMPLE_RESTAURANT_PARAGRAPH = (
    "Down in Santa Monica, Mar de Cortez serves as a sun-drenched, casual taqueria "
    "specializing in Baja-style seafood. With a 4.2/5 rating, it captures the salt-air "
    "energy of the coast through its signature beer-battered snapper tacos and zesty "
    "octopus ceviche, making it a premier spot for open-air dining near the pier. "
    "Price range: $."
)


class Restaurant(BaseModel):
    itemId: Optional[int] = None
    name: str
    location: Optional[str] = None
    type: Optional[str] = None
    food_style: Optional[str] = None
    rating: Optional[float] = None
    price_range: Optional[int] = None
    signatures: List[str] = Field(default_factory=list)
    vibe: Optional[str] = None
    environment: Optional[str] = None
    shortcomings: List[str] = Field(default_factory=list)


def load_data(filepath: str = FILEPATH) -> list:
    if not os.path.exists(filepath):
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def save_data(data: list, filepath: str = FILEPATH) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def backup_data(src: str = FILEPATH, dst: str = BACKUP_PATH) -> bool:
    if not os.path.exists(src):
        return False
    shutil.copy2(src, dst)
    return True


def _safe_json_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def restaurant_data_structure_prompt_generation(restaurant_paragraph: str) -> tuple[str, str]:
    system_msg = (
        "You are a data extraction assistant. Extract structured restaurant attributes "
        "from raw text and return ONLY valid JSON."
    )
    prompt_txt = (
        "Convert the following restaurant description into JSON with this exact schema:\n"
        "{\n"
        '  "name": <string>,\n'
        '  "location": <string|null>,\n'
        '  "type": <string|null>,\n'
        '  "food_style": <string|null>,\n'
        '  "rating": <number|null>,\n'
        '  "price_range": <integer 1-4 counting dollar signs, or null>,\n'
        '  "signatures": <array of strings>,\n'
        '  "vibe": <string|null>,\n'
        '  "environment": <string|null>,\n'
        '  "shortcomings": <array of strings>\n'
        "}\n"
        "Rules:\n"
        "- Output JSON only (no markdown fences or commentary).\n"
        "- Convert '$', '$$', '$$$', '$$$$' to integers 1, 2, 3, 4.\n"
        "- signatures and shortcomings must always be arrays of strings.\n\n"
        f"Example Input:\n{EXAMPLE_RESTAURANT_PARAGRAPH}\n\n"
        f"Restaurant Description:\n{restaurant_paragraph}"
    )
    return system_msg, prompt_txt


def llm_model(system_msg: str, prompt_txt: str) -> str:
    model_name = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
    res = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt_txt},
        ],
        options={"temperature": 0.0},
        think="low",
    )
    return res["message"]["content"]


def JSON_auto_repair_prompts(candidate_json_output: str, error_message: str) -> tuple[str, str]:
    system_msg = "You are a JSON repair expert. Fix malformed JSON and output valid JSON only."
    prompt_txt = (
        "The following JSON failed validation against the Restaurant schema.\n\n"
        f"Validation Error:\n{error_message}\n\n"
        f"Malformed JSON:\n{candidate_json_output}\n\n"
        "Return ONLY the corrected JSON object conforming to keys: "
        "name, location, type, food_style, rating, price_range, signatures, vibe, environment, shortcomings."
    )
    return system_msg, prompt_txt


def new_data_entry_process(paragraph: str, itemId: int) -> dict:
    system_msg, prompt_txt = restaurant_data_structure_prompt_generation(paragraph)
    raw_text = _safe_json_text(llm_model(system_msg, prompt_txt))

    max_retries = 3
    last_error = None

    for _ in range(max_retries):
        try:
            record = Restaurant.model_validate_json(raw_text).model_dump()
            record["itemId"] = int(itemId)
            return record
        except ValidationError as ve:
            last_error = str(ve)
            rep_sys, rep_prompt = JSON_auto_repair_prompts(raw_text, last_error)
            raw_text = _safe_json_text(llm_model(rep_sys, rep_prompt))
        except Exception as e:
            last_error = str(e)
            break

    raise ValueError(f"Failed to structure new entry after retries. Last error: {last_error}")


def show_restaurant_card(records: list, index: int) -> None:
    print("\n--- Restaurant Card ---")
    print(f"index: {index}")
    print(json.dumps(records[index], indent=2, ensure_ascii=False))


def manage_restaurants(file_path: str = FILEPATH, backup_path: str = BACKUP_PATH) -> None:
    while True:
        data = load_data(file_path)
        print(f"\n🏨 RESTAURANT DATABASE | Records: {len(data)}")
        print("1. Browse All (Names)")
        print("2. View Detailed Record")
        print("3. Add New Restaurant")
        print("4. Edit Restaurant Info")
        print("5. Delete Restaurant")
        print("6. Exit")

        choice = str(input("\nAction: ")).strip()

        if choice == "1":
            print("\n--- Current Listings ---")
            for i, rec in enumerate(data):
                print(f"{i}: {rec.get('name', 'N/A')} ({rec.get('location', 'N/A')})")

        elif choice == "2":
            idx_raw = str(input("Enter record index: ")).strip()
            if idx_raw.isdigit() and 0 <= int(idx_raw) < len(data):
                show_restaurant_card(data, int(idx_raw))
            else:
                print("Invalid index.")

        elif choice in ["3", "4", "5"]:
            print("\n❗ SECURITY WARNING: You are entering write-mode.")
            print("Changes will be saved to the database immediately.")
            confirm = str(input("Are you sure? (type 'yes' to proceed): ")).strip().lower()
            if confirm != "yes":
                print("Operation cancelled.")
                continue

            if choice == "3":
                next_id = max((int(r.get("itemId", 1000000)) for r in data), default=1000000) + 1
                new_paragraph = str(input("Enter new restaurant description: ")).strip()
                if not new_paragraph:
                    print("Operation cancelled.")
                    continue
                backup_data(file_path, backup_path)
                try:
                    new_record = new_data_entry_process(new_paragraph, next_id)
                except Exception:
                    new_record = Restaurant(
                        itemId=next_id,
                        name=new_paragraph.split(" is ")[0].strip()[:60] or "New Restaurant",
                        environment=new_paragraph,
                    ).model_dump()
                data.append(new_record)
                save_data(data, file_path)
                print(f"✅ Restaurant added: {new_record.get('name')} (itemId={next_id})")

            elif choice == "4":
                idx_raw = str(input("Enter record index to edit: ")).strip()
                if not (idx_raw.isdigit() and 0 <= int(idx_raw) < len(data)):
                    print("Invalid index.")
                    continue
                idx = int(idx_raw)
                backup_data(file_path, backup_path)
                for key in list(data[idx].keys()):
                    new_val = str(input(f"{key} [{data[idx].get(key)}]: "))
                    if new_val.strip() == "":
                        continue
                    if key == "rating":
                        try:
                            data[idx][key] = float(new_val)
                        except ValueError:
                            print("Invalid rating. Keeping old value.")
                    elif key in ("price_range", "itemId"):
                        try:
                            data[idx][key] = int(new_val)
                        except ValueError:
                            print(f"Invalid {key}. Keeping old value.")
                    elif key in ("signatures", "shortcomings"):
                        data[idx][key] = [x.strip() for x in new_val.split(",") if x.strip()]
                    else:
                        data[idx][key] = new_val
                save_data(data, file_path)
                print("✅ Record updated.")

            elif choice == "5":
                idx_raw = str(input("Enter record index to delete: ")).strip()
                if not (idx_raw.isdigit() and 0 <= int(idx_raw) < len(data)):
                    print("Invalid index.")
                    continue
                backup_data(file_path, backup_path)
                removed = data.pop(int(idx_raw))
                save_data(data, file_path)
                print(f"✅ Record deleted: {removed.get('name', 'N/A')}")

        elif choice == "6":
            print("Exiting Restaurant Database Manager.")
            break
        else:
            print("Invalid input.")


class TestRestaurantDatabase(unittest.TestCase):
    def setUp(self):
        self.test_file = str(BASE_DIR / "restaurants_structured_unit_test.json")
        self.test_file_backup = self.test_file + ".bak"
        self.initial_data = [
            {
                "itemId": 1000001,
                "name": "Test Cafe",
                "location": "Test City",
                "type": "cafe",
                "food_style": "Californian",
                "rating": 4.5,
                "price_range": 2,
                "signatures": ["Avocado Toast"],
                "vibe": "sunny casual",
                "environment": "patio seating",
                "shortcomings": [],
            }
        ]
        save_data(self.initial_data, self.test_file)

    def tearDown(self):
        for p in (self.test_file, self.test_file_backup):
            if os.path.exists(p):
                os.remove(p)

    @patch("builtins.input")
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_add_and_delete_restaurant_success(self, mock_stdout, mock_input):
        mock_restaurant = (
            "The Copper Sprout is a high-concept, Modern Appalachian farm-to-table destination "
            "that blends an industrial-chic aesthetic with rustic forest charm, featuring reclaimed "
            "wood and amber lighting to create a sophisticated yet cozy vibe. Priced in the $$ "
            "category, the menu celebrates seasonal foraging and local heritage, headlined by "
            "signature dishes like Cast-Iron Smoked Trout with pickled fiddlehead ferns and "
            "hand-foraged Wild Mushroom Risotto with aged goat cheese."
        )
        mock_input.side_effect = ["3", "yes", mock_restaurant, "6"]
        manage_restaurants(self.test_file, self.test_file_backup)

        data = load_data(self.test_file)
        self.assertEqual(len(data), 2)
        self.assertIn("✅ Restaurant added", mock_stdout.getvalue())
        self.assertTrue(os.path.exists(self.test_file_backup))

        mock_input.side_effect = ["5", "yes", "1", "6"]
        manage_restaurants(self.test_file, self.test_file_backup)
        data = load_data(self.test_file)
        self.assertEqual(len(data), 1)

    @patch("builtins.input")
    @patch("sys.stdout", new_callable=io.StringIO)
    def test_delete_security_cancel(self, mock_stdout, mock_input):
        mock_input.side_effect = ["5", "no", "6"]
        manage_restaurants(self.test_file, self.test_file_backup)

        data = load_data(self.test_file)
        self.assertEqual(len(data), 1)
        self.assertIn("Operation cancelled.", mock_stdout.getvalue())


if __name__ == "__main__":
    if "--cli" in sys.argv:
        manage_restaurants(FILEPATH, BACKUP_PATH)
    else:
        unittest.main()
