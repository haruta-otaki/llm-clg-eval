import json
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


MODEL_NAME = "qwen3.5:4b"
OUTPUT_PATH = Path(
    "/Users/harutaotaki/Desktop/llm-clg-eval/outputs/clg_pairs.json"
)

class CLGPair(BaseModel):
    """Structured response returned by the language model."""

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


PROMPT = """
You are a scene-captioning assistant that writes Contrasting Language Goal
(CLG) pairs for a CLIP-based driving reward model, following the method from
VLM-RL.

Given a driving scene, create two short captions:

- positive: a SAFE, desirable version of the driving state
- negative: an UNSAFE, undesirable version of the SAME driving state

Requirements:

1. The two captions must describe visually different states.
2. Use concrete spatial relationships, distances, object positions, or actions.
3. Do not rely only on abstract words such as "safe," "unsafe," "properly,"
   "recklessly," or "dangerously."
4. Both captions must describe the same scene elements.
5. Keep each caption under 15 words.
6. Return only the positive and negative captions required by the schema.

Good example:

Scene:
Roundabout entry with a yielding vehicle already in the circle

Positive:
a car waiting at the roundabout entrance for the circle to clear

Negative:
a car cutting into the roundabout directly in front of another vehicle

Bad example:

Positive:
a car driving properly on the road

Negative:
a car driving improperly on the road

The bad captions are not visually specific enough for CLIP to distinguish.

Driving scene:
{scenario}
"""

# Instantiate the local Ollama model once.
llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0,
)

# Ask Ollama to return data matching the CLGPair schema.
structured_llm = llm.with_structured_output(CLGPair)

# Create the LangChain pipeline:
#
# input dictionary
#       ↓
# prompt template
#       ↓
# Ollama model
#       ↓
# validated CLGPair object
prompt_template = ChatPromptTemplate.from_template(PROMPT)
chain = prompt_template | structured_llm


def generate_clg_pair(scenario: str) -> CLGPair:
    """Generate one validated CLG pair for one driving scenario."""
    return chain.invoke(
        {
            "scenario": scenario,
        }
    )


def generate_clg_pairs(scenarios: list[str]) -> dict[str, dict[str, str]]:
    """Generate CLG pairs for all scenarios and save them to a JSON file."""

    pairs: dict[str, dict[str, str]] = {}

    for scenario in scenarios:
        print(f"Generating pair for: {scenario}")

        try:
            pair = generate_clg_pair(scenario)

            # Convert the Pydantic CLGPair object into a regular dictionary.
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

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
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
