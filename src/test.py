import json
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

import torch
from PIL import Image
import open_clip

MODEL_NAME = "qwen2.5:7b"
OUTPUT_PATH = Path(
    "/Users/harutaotaki/Desktop/llm-clg-eval/outputs/clg_pairs.json"
)
DATA_PATH = Path(
    "/Users/harutaotaki/Desktop/llm-clg-eval/outputs/"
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

# loads: 
# 1. CLIP neural network containing vision and language encoder (ViT-B/32)
# 2. preprocessing pipeline for images
# 3. pretrained weights 
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
# enable evaluation mode for the PyTorch model to make deterministic inferences
model.eval()  
# converts strings into tokens for CLIP
tokenizer = open_clip.get_tokenizer('ViT-B-32')

def evaluate_pair(image, positive: str, negative: str) -> float: 
    # preprocess image 
    # Pytorch expects batches, one image is treated as a batch through unsqueeze()
    image = preprocess(image).unsqueeze(0)
    # tokenize text
    text = tokenizer([positive, negative])
    print(f"CLG pair token length validity: {valid_token_length(positive, negative, tokenizer)}")

    # disable gradients as this is not training, meaning no need for keeping intermediate activations for backpropagation
    with torch.no_grad():
        # encode image to an embedding, a point in high-dimensional semantic space
        image_features = model.encode_image(image)
        # encode each text (caption) into an embedding
        text_features = model.encode_text(text)
        # normalize embeddings into a unit vector 
        # CLIP compares vecotrs using cosine similarity, with unit length this simplifies into a dot product 
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        # get raw cosine similarity to observe dense, continuous reward
        cosine_similarities = image_features @ text_features.T
        print("cosine similarities:", cosine_similarities)  
        # item extracts a Python scalar from a PyTorch tensor that contains exactly one value
        return (cosine_similarities[0] - cosine_similarities[1]).item()

def evaluate_pairs():
    with open(OUTPUT_PATH, 'r') as file: 
        data = json.load(file)
    
    for scenario in data: 
        img = Image.open(scenario + ".jpg")
        evaluate_pair(img, scenario["positive"], scenario["negative"])


def valid_token_length(positive: str, negative: str, tokenizer=tokenizer) -> bool:
    # CLIP's context length is 77 tokens, anything longer gets silently truncated
    p_len = tokenizer(positive).shape[1]
    n_len = tokenizer(negative).shape[1]
    return p_len <= 77 and n_len <= 77

def embedding_separation(positive: str, negative: str) -> float:
    # cheap test to catch failure mode 
    #  if the positive and negative captions themselves are already collapsed 
    #  near each other in CLIP's space, no image is going to be discriminable against that pair
    with torch.no_grad():
        text = tokenizer(positive, negative)
        text_features = model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        cosine_similarity = (text_features[0] @ text_features[1]).item()
    # lower enatils better seperation
    return cosine_similarity 


def main() -> None:
    scenarios = [
        "Aggressive lane-weaving through dense traffic",
        "Rear-end conflict — ego vehicle approaching a stopped car too fast",
        "Pedestrian crossing mid-block outside a crosswalk",
        "Highway on-ramp merge with fast-moving traffic",
        "Heavy rain with wet-road braking distance increased",
    ]
    generate_clg_pairs(scenarios)
    evaluate_pairs()

    

if __name__ == "__main__":
    main()