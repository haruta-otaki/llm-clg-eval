import json
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

MODEL_NAME = "qwen2.5:7b"
OUTPUT_PATH = Path(
    "/Users/harutaotaki/Desktop/llm-clg-eval/outputs/clg_pairs.json"
)

# generated following Anthropic's prompt design guide
PROMPT = """
Generate a contrasting language-goal pair for a CLIP driving reward model.

For the driving scene below, return:

- positive: a safe, desirable visual state
- negative: an unsafe, undesirable visual state

Rules:
- Each caption must be fewer than 15 words.
- Both captions must concern the same objects and situation.
- Make the states visually different using concrete positions, distances, or actions.
- Avoid vague contrasts such as "properly" versus "improperly."
- Return only the fields required by the supplied schema.

Scene: {scenario}
""".strip()

# define data structure for Pydantic to validate incoming data and convert types
#inherit from BaseModel
class CLGPair(BaseModel):
    # define field with expected type
    # Field() incorporate strict validation rules    
    positive: str = Field(
        description=(
            "A short caption under 15 words describing the safe, "
            "visually desirable version of the driving state."
        )
    )

    negative: str = Field(
        description=(
            "A short caption under 15 words describing the unsafe, "
            "visually undesirable version of the same driving state."
        )
    )

# instantiate the local Ollama model 
# temperature - randomness of the model’s output
# max_tokens - total number of tokens in the response

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
)

# ask Ollama to return data matching the CLGPair schema
# LangChain retrns "raw", "parsed", and "parsing error"
structured_llm = llm.with_structured_output(CLGPair, method="json_schema", include_raw=True,)

# turns PROMPT into a reusable LangChain prompt object (collection of chat messages)
prompt_template = ChatPromptTemplate.from_template(PROMPT)
# '|' means take the output from the component on the left and send it into the component on the right
chain = prompt_template | structured_llm

def generate_clg_pair(scenario: str) -> CLGPair:
    # lets models take in and output messages
    result = chain.invoke({"scenario": scenario})

    if result["parsed"] is None:
        raw = result["raw"]

        print("Raw model content:", repr(raw.content))
        print("Additional kwargs:", raw.additional_kwargs)
        print("Parsing error:", result.get("parsing_error"))

        raise ValueError("The model failed to produce a valid CLGPair.")
    return result["parsed"]

def generate_clg_pairs(scenarios: list[str]) -> dict[str, dict[str, str]]:
    pairs: dict[str, dict[str, str]] = {}

    for scenario in scenarios:
        print(f"Generating pair for: {scenario}")

        try:
            pair = generate_clg_pair(scenario)

            # convert the Pydantic CLGPair object into a regular dictionary.
            pairs[scenario] = pair.model_dump()

            print(f"  Positive: {pair.positive}")
            print(f"  Negative: {pair.negative}")

        except Exception as error:
            print(f"  Failed: {error}")

            pairs[scenario] = {
                "error": str(error),
            }

    # Create the outputs directory if it does not already exist.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # safely open a file for writing text with UTF-8 encoding
    # UTF-8 prevents platform-dependent character bugs
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        # convert a Python dictionary into a JSON
        json.dump(
            pairs,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"\nSaved results to: {OUTPUT_PATH}")

    return pairs


def main() -> None:
    scenarios = [
        "Aggressive lane-weaving through dense traffic",
        "Rear-end conflict — ego vehicle approaching a stopped car too fast",
        "Pedestrian crossing mid-block outside a crosswalk",
        "Highway on-ramp merge with fast-moving traffic",
        "Heavy rain with wet-road braking distance increased",
    ]

    generate_clg_pairs(scenarios)

if __name__ == "__main__":
    main()
