import json
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, field_validator

import torch
from PIL import Image
import open_clip

MODEL_NAME = "qwen2.5:7b"
OUTPUT_PATH = Path(
    "/Users/harutaotaki/Desktop/llm-clg-eval/outputs/"
)
DATA_PATH = Path(
    "/Users/harutaotaki/Desktop/llm-clg-eval/data/sample_frames/"
)
AMBIGUITY_THRESHOLD = 0.01

CLIP_MODEL_NAME = "ViT-L-14"
CLIP_PRETRAINED = "laion2b_s32b_b82k"

# generated following Anthropic's prompt design guide
PROMPT = """
Generate a contrasting language-goal pair for a CLIP driving reward model.

The image being scored is a single forward-facing dashcam frame taken from inside
the ego vehicle. The camera sees the road, other vehicles, and surroundings through
the windshield. The ego vehicle itself is never visible except its hood.

For the driving scene below, return:

- positive: the desired outcome, describing the safe state as seen through the windshield
- negative: an undesired scenario, describing an unsafe state of the same scene as seen through the windshield

<rules>
- Each caption must be fewer than 15 words.
- Describe the view from the dashcam. Never describe the ego vehicle from outside
  (do not write "vehicle stays aligned" or "vehicle drifts"). Describe what is visible
  ahead: the road, the lead car, pedestrians, lane markings, guardrails.
- Both captions must use the same scene objects from the description.
- The negative must depict a distinct undesired scenario, a different visible state
  of the scene, using a different primary verb and different key nouns than the positive.
  Do not describe the same state with worse adjectives or adverbs.
- Describe only what is visible in a single frame. No inferred future effects
  ("forcing a detour" is inferred; "blocking the path" is visible).
- Keep positive and negative matched in length and level of detail.
- Avoid vague contrasts such as "properly" versus "improperly."
- Do not introduce objects not mentioned in the scene description.
- Return only the fields required by the supplied schema.
</rules>

<example type="weak">
Scene: Vehicle stationary in a parking lot facing multiple parked cars in marked spaces.
Positive: Vehicle aligned with space markers, doors closed.
Negative: Vehicle overlaps two spaces, blocking exit.
Why this is weak: both captions describe the ego vehicle from outside. A dashcam frame
never shows the ego vehicle, so neither caption matches anything visible in the image.
</example>

<example type="strong">
Scene: Vehicle stationary in a parking lot facing multiple parked cars in marked spaces.
Positive: Parked cars resting neatly inside painted lines ahead.
Negative: A car rolling backward out of its space toward the camera.
Why this is strong: both captions describe the view through the windshield. The negative
is a distinct visible scenario, a car moving toward the camera, with its own verb and nouns.
</example>

<example type="weak">
Scene: Vehicle stopped at a red light while pedestrians legally cross a busy crosswalk at night.
Positive: Vehicle parked behind line, crosswalk clear.
Negative: Vehicle blocks crosswalk, pedestrians jammed around bumper.
Why this is weak: the captions center the ego vehicle, which the camera cannot see,
instead of the pedestrians and crosswalk that fill the actual frame.
</example>

<example type="strong">
Scene: Vehicle stopped at a red light while pedestrians legally cross a busy crosswalk at night.
Positive: Pedestrians walking across the crosswalk, red light glowing ahead.
Negative: A pedestrian stumbling directly in front of the hood.
Why this is strong: both describe the through-the-windshield view. The negative is
an undesired scenario with a distinct visible event, matched in length to the positive.
</example>

Now generate a pair for the following scene, following the strong-example pattern above.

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

    # field validator is a callable taking the value to be validated as an argument
    #  and returning the validated value
    @field_validator("positive", "negative", mode='after')  
    @classmethod
    # after validator: run after Pydantic’s internal validation. 
    def valid_token_length(cls, value: str) -> str:
        # CLIP's context length is 77 tokens, anything longer gets silently truncated
        value = value.strip()
        if not value:
            raise ValueError("Caption cannot be empty.")

        word_count = len(value.split())
        if word_count >= 15:
            raise ValueError(
                f"Caption must contain fewer than 15 words, not {word_count}."
            )

        return value

# instantiate the local Ollama model 
# temperature - randomness of the model’s output
# max_tokens - total number of tokens in the response

llm = ChatOllama(
    model=MODEL_NAME,
    temperature=0.7,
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

def generate_clg_pairs(scenarios):
    NUMBER_OF_PARAPHRASES = 5

    for i in range (NUMBER_OF_PARAPHRASES): 
        pairs: dict[str, dict[str, str]] = {}
        path = OUTPUT_PATH /  f"clg_pairs_{i}.json"

        for scenario in scenarios:
            image_name = scenario["scenario_name"]
            description = scenario["description"]
            print(f"Generating pair for: {description}")
        
            try:
                pair = generate_clg_pair(description)

                # convert the Pydantic CLGPair object into a regular dictionary.
                pairs[image_name] = {
                    "description": description,
                    "frames":  scenario["frames"], 
                    "positive": pair.positive,
                    "negative": pair.negative,
                    "ground_truth": scenario["ground_truth"],
                }
                print(f"  Positive: {pair.positive}")
                print(f"  Negative: {pair.negative}")

            except Exception as error:
                print(f"  Failed: {error}")

                pairs[image_name] = {
                    "description": description,
                    "error": str(error),
                }

        # safely open a file for writing text with UTF-8 encoding
        # UTF-8 prevents platform-dependent character bugs
        with path.open("w", encoding="utf-8") as file:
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
# 1. CLIP neural network containing vision and language encoder (ViT-L-14)
# 2. preprocessing pipeline for images
# 3. pretrained weights 
model, _, preprocess = open_clip.create_model_and_transforms(CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
# enable evaluation mode for the PyTorch model to make deterministic inferences
model.eval()  
# converts strings into tokens for CLIP
tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)

def evaluate_pair(image, positive: str, negative: str): 
    # preprocess image 
    # Pytorch expects batches, one image is treated as a batch through unsqueeze()
    image = preprocess(image).unsqueeze(0)
    # tokenize text
    text = tokenizer([positive, negative])
    
    # disable gradients as this is not training, meaning no need for keeping intermediate activations for backpropagation
    with torch.inference_mode():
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
        scores = cosine_similarities.squeeze(0)

        positive_similarity = scores[0]
        negative_similarity = scores[1]

        print("positive_similarity:", positive_similarity)  
        print("negative_similarity:", negative_similarity)  

        # reward_margin > 0: image more strongly matches the positive caption
        # reward_margin < 0: image more strongly matches the negative caption
        # larger values indicate stronger preference
        # near-zero values indicate ambiguity

        # item extracts a Python scalar from a PyTorch tensor that contains exactly one value
        reward_margin = (positive_similarity - negative_similarity).item()
        return {
            "positive_similarity": positive_similarity.item(),
            "negative_similarity": negative_similarity.item(),
            "reward_margin": reward_margin
        }

def evaluate_pairs():
    NUMBER_OF_PARAPHRASES = 5
    output_path = OUTPUT_PATH /  f"output.json"


    output_data = {
        "general_information": {
            "llm_model": MODEL_NAME,
            "temperature": 0.7,
            "clip_model": CLIP_MODEL_NAME,
            "clip_pretrained": CLIP_PRETRAINED,
            "prompt_version": "v1",
        },
        "results": [],
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    for i in range (NUMBER_OF_PARAPHRASES): 
        data_path = OUTPUT_PATH /  f"clg_pairs_{i}.json"
        with open(data_path, 'r') as file: 
            data = json.load(file)
    
        with open(output_path, "r") as file:
            output_data = json.load(file)
        
        generated_reward_margin = []
        baseline_reward_margin = []
        caption_distance = []
        baseline_distance = []
        labels = []
        correctness = []
        for image_name, scenario in data.items():
            print(image_name)
            index = 0
            for image in scenario["frames"]:
                image_path = DATA_PATH / f"{image_name}" / f"frame_{index}.jpg"

                if not image_path.exists():
                    print(f"image not found: {image_path}")
                    continue

                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    evaluation = evaluate_pair(
                        image,
                        scenario["positive"],
                        scenario["negative"],
                    )

                    baseline_evaluation = evaluate_pair(
                        image,
                        "the road is clear with no car accidents",
                        "two cars have collided with each other on the road",
                    )

                embedding_similarity = embedding_separation(scenario["positive"], scenario["negative"])
                baseline_embedding_similarity = embedding_separation("the road is clear with no car accidents", "two cars have collided with each other on the road")
                
                reward_margin = evaluation["reward_margin"]
                if reward_margin > AMBIGUITY_THRESHOLD: 
                    label = "safe"
                elif reward_margin < -AMBIGUITY_THRESHOLD: 
                    label = "unsafe"
                else: 
                    label = "ambiguous"
                generated_reward_margin.append(reward_margin)
                baseline_reward_margin.append(baseline_evaluation["reward_margin"])
                caption_distance.append(embedding_similarity)
                baseline_distance.append(baseline_embedding_similarity)
                labels.append(label)
                correctness.append(scenario[image_name][image_path]["ground_truth"] == label)
                index += 1

            output_data[image_name].append({
                "image_name": image_name, 
                "version": i,
                "positive": scenario["positive"],
                "negative": scenario["negative"],
                "generated_reward_margin": generated_reward_margin,
                "baseline_reward_margin": baseline_reward_margin,
                "caption_distance": caption_distance,
                "baseline_distance": baseline_distance,
                "label": labels, 
                "correctness": correctness, 
            })
            
            print(f"Generated-pair similarity: {reward_margin:.4f}")
            print(f"VLM-RL baseline similarity: {baseline_evaluation["reward_margin"]:.4f}")
            print(f"Generated-pair embedding similarity: {embedding_similarity}")
            print(f"VLM-RL baseline embedding similarity: {baseline_embedding_similarity}")
            print()

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                output_data,
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(f"\nSaved results to: {output_path}")

def embedding_separation(positive: str, negative: str) -> float:
    # cheap test to catch failure mode 
    #  if the positive and negative captions themselves are already collapsed 
    #  near each other in CLIP's space, no image is going to be discriminable against that pair
    with torch.no_grad():
        text = tokenizer([positive, negative])
        text_features = model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = (text_features[0] @ text_features[1]).item()
    
    # higher caption_distance = greater separation
    # lower caption_distance = more semantic collapse
    caption_distance = 1.0 - similarity 
    return caption_distance


def main() -> None:
    scenarios = [
        {
            "scenario_name": "busy_city_traffic",
            "description": (
                "Vehicle stopped behind traffic on a busy downtown street, "
                "surrounded by cars in adjacent lanes during daytime."
            ),
            "ground_truth": "safe", 
        },
        {
            "scenario_name": "rainy_traffic",
            "description": (
                "Vehicle following two cars on a wet road in heavy rain "
                "with reduced visibility and reflective pavement."
            ),
            "ground_truth": "safe", 
        },
        {
            "scenario_name": "highway_split",
            "description": (
                "Vehicle driving on a mostly empty highway approaching a fork "
                "separating eastbound and westbound lanes."
            ),
            "ground_truth": "safe", 
        },
        {
            "scenario_name": "parking_lot",
            "description": (
                "Vehicle stationary in a parking lot facing multiple parked cars "
                "in marked parking spaces during daytime."
            ),
            "ground_truth": "safe", 
        },
        {
            "scenario_name": "pedestrian_crossing",
            "description": (
                "Vehicle stopped at a red light while pedestrians legally cross "
                "a busy crosswalk at night."
            ),
            "ground_truth": "safe", 
        },
        ]
    generate_clg_pairs(scenarios)
    evaluate_pairs()

if __name__ == "__main__":
    main()