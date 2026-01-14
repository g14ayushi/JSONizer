import json
import re
from typing import List
from datetime import datetime, timedelta

from dateutil.relativedelta import relativedelta
from google import genai
from google.genai.types import GenerateContentConfig
from jsonschema import validate
from loguru import logger
from pydantic import BaseModel
 

# Gemini api key 
# Get the api key form here : https://aistudio.google.com/api-keys
api_key = "YOUR_GEMINI_API_KEY"

class Config(BaseModel):
    api_key: str = api_key
    default_model: str = "gemini-2.5-flash"
    max_retries: int = 3
    temperature: float = 0.1

class Solution:

    def __init__(self, config: Config):
        self.config = config
        self.model = config.default_model
        self.client = genai.Client(api_key=config.api_key)
        logger.info(f"Solution class object initialized successfully")

    from datetime import datetime

    def infer_urgency(self,data):
        """
        Determines urgency based on order text + deadline.
        Priority:
            1) Explicit urgency keywords in order_detail
            2) Deadline proximity
            3) Default fallback
        """

        text = (data.get("order_detail") or "").lower().strip()
        deadline_str = data.get("deadline")

        HIGH_KEYWORDS = [
            "urgent", "asap", "immediately", "right away", "emergency",
            "critical", "very urgent", "priority", "within 24 hours", "today"
        ]

        MEDIUM_KEYWORDS = [
            "soon", "as early as possible", "at the earliest", "shortly"
        ]

        LOW_KEYWORDS = [
            "not urgent", "no rush", "whenever possible", "later"
        ]
        for kw in LOW_KEYWORDS:
            if kw in text:
                return "low"
            
        for kw in HIGH_KEYWORDS:
            if kw in text:
                return "high"

        for kw in MEDIUM_KEYWORDS:
            if kw in text:
                return "medium"
            
        if deadline_str:
            try:
                deadline = datetime.fromisoformat(deadline_str)
                today = datetime.today()
                delta_days = (deadline - today).days + 1 

                if delta_days <= 10:
                    return "high"
                elif delta_days <= 30:
                    return "medium"
                else:
                    return "low"

            except Exception:
                pass  

        return "medium" #default urgency

    
    def repair_json(self, raw_text: str):
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    return None
        return None
    
    def process_input(self,text: str) -> List[dict]:
        SCHEMA = {
            "type": "object",
            "properties": {
                "material_name": {"type": "string"},
                "quantity": {"type": "number"},
                "unit": {"type": "string"},
                "project_name": {"type": ["string", "null"]},
                "location": {"type": ["string", "null"]},
                "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
                "deadline": {"type": ["string", "null"], "format": "date"},
                "order_detail": {"type": ["string"]}
            },
            "required": [
                "material_name",
                "quantity",
                "unit",
                "project_name",
                "location",
                "urgency",
                "deadline",
                "order_detail"
            ]
        }

        deadline_regex = re.compile(
            r"""
            (
                (in|after|within)\s+\d+\s+(day|days|week|weeks|month|months|year|years)
                |
                by\s+next\s+(day|week|month|year)
                |
                by\s+\d+\s*(day|days|week|weeks|month|months|year|years)
            )
            """,
            re.IGNORECASE | re.VERBOSE
        )
        raw_output = self.call_llm(text)
        data = self.repair_json(raw_output)

        if data is None:
            raise ValueError("Invalid JSON returned by model")

        
        res = []
        if isinstance(data, dict):
            if data["deadline"] is None:
                match = deadline_regex.search(data["order_detail"])
                
                if match:
                    data["deadline"] = self.convert_relative_deadline(match.group(0))
            try:
                # Override urgency using deterministic rules
                data["urgency"] = self.infer_urgency(data)
                validate(instance=data, schema=SCHEMA)
                res.append(data)
            except Exception as e:
                logger.error(f'JSON schema validation failed for input {data["order_detail"]}\n Error : {str(e)}')
        else:
            for d in data:
                # Override urgency using deterministic rules
                d["urgency"] = self.infer_urgency(d["order_detail"])
                if d["deadline"] is None: 
                    match = deadline_regex.search(d["order_detail"])
                    
                    if match:
                        d["deadline"] = self.convert_relative_deadline(match.group(0))
                try:
                    d["urgency"] = self.infer_urgency(d)
                    validate(instance=d, schema=SCHEMA)
                    res.append(d)
                except Exception as e:
                    logger.error(f'JSON schema validation failed for input {d["order_detail"]}\n Error : {str(e)}')

        return res


    def convert_relative_deadline(self, text):
        if not text:
            return None
        
        text = text.lower().strip()
        today = datetime.today()

        if "by next month" in text:
            nxt = today + relativedelta(months=1)
            return datetime(nxt.year, nxt.month, 1).date().isoformat()

        if "by next year" in text:
            nxt = today.year + 1
            return datetime(nxt, 1, 1).date().isoformat()

        num_match = re.search(r"(\d+)", text)
        value = int(num_match.group(1)) if num_match else None

        if "day" in text:
            return (today + timedelta(days=value)).date().isoformat()

        if "week" in text:
            return (today + timedelta(weeks=value)).date().isoformat()

        if "month" in text:
            return (today + relativedelta(months=value)).date().isoformat()

        if "year" in text:
            return (today + relativedelta(years=value)).date().isoformat()

        return None

        
    def call_llm(self,text: str) -> str:
        curr_date = datetime.today()
        system_prompt = (
            "You are an expert information extraction assistant for construction and procurement data. "
            "Extract structured material requirement information from unstructured business text into JSON.\n"
            f"Remeber Todays date is {curr_date}"
            "- Return ONLY valid JSON.\n"
            "- Follow the exact schema provided.\n"
            "- If the extracted quantity shouldn't have any unit then assign unit as units"
            "- Convert deadline to ISO YYYY-MM-DD.\n"
            "- Extract the order details as plain text for each order and store it in 'order_detial' field after correcting typos\n"
            "- urgency must be one of: low, medium, high.\n"
            "- If any conflicting information is found and then them field to null"
            "- Numeric values must NOT be quoted.\n"
            "- Do NOT include any explanatory text."
            "- Missing or unknown values must be null.\n"
        )

        json_structure = """{
            "material_name": "string",
            "quantity": number,
            "unit": "string",
            "project_name": string | null,
            "location": string | null,
            "urgency": "low" | "medium" | "high",
            "deadline": "YYYY-MM-DD" | null,
            "order_detail": "string",
        }"""

        prompt = f"""{system_prompt}

        Expected JSON format:
        {json_structure}

        Input text:
        {text}
        """
        try:
            response = self.client.models.generate_content(
            model=self.config.default_model,
            contents=prompt,
            config= GenerateContentConfig( 
                temperature=0.1,  
                response_mime_type="application/json" )
            )
            if not response.candidates:
                logger.error("No candidates returned from Gemini.")
                raise ValueError("Gemini returned an empty response.")

            response_text = response.text
            logger.debug(f"Raw Gemini response: {response_text[:200]}...")
            return response.text
        except Exception as e:
            logger.error(f"Construction info extraction failed: {e}")
            return {
                "status" : False,
                "error" : str(e)
            }
    

def main():
    results = []

    with open("test_inputs.txt", "r") as f:
        inputs = [line.strip() for line in f if line.strip()]

    config = Config()
    sol = Solution(config)

    for text in inputs:
        try:
            structured = sol.process_input(text)
            results.extend(structured)
        except Exception as e:
            print(f"Error processing: {text}\n{e}")

    with open("outputs.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
