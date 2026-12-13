# Generation prompts

All AI signatures were produced through the public chat interfaces. Each response was a 3x4 grid,
which a simple Python script cut into 12 single signature images.

| Generator | Model | Input |
|---|---|---|
| Gemini | Gemini 3.1 Pro (Nano Banana 3 image generation) | prompt A + the 10 genuine samples of one BHSig260 writer (writers 1-54) |
| Qwen | Qwen 3.7 Plus | prompt A + the 10 genuine samples of one BHSig260 writer (writers 55-79) |
| GPT | GPT-5.6 Luna | prompt B + a Bengali name as text (no reference images) |

## Prompt A (Gemini, Qwen), verbatim

```
make better quality
You are given 10 genuine handwritten Bengali signature samples produced by the SAME human writer.
Analyze all 10 reference images together and infer the writer's underlying handwriting/signature characteristics, including:

Bengali script and character formation
overall signature structure
stroke order and stroke direction
stroke rhythm and writing speed
pen pressure and pressure variation
stroke thickness
slant and baseline
proportions and aspect ratio
spacing between characters and components
size of individual characters
connected versus separated strokes
characteristic loops, curves, hooks, crossings, and flourishes
beginning and ending strokes
pen-lift behavior
natural inconsistencies and variations
degree of neatness versus messiness
overall visual complexity
Using the characteristics learned from ALL 10 references, generate EXACTLY 12 NEW handwritten Bengali signatures that could plausibly have been written by the SAME human writer.
CRITICAL REQUIREMENT:
The 12 generated signatures must be NEW signatures. Do NOT copy, trace, reproduce, or make minor pixel-level modifications of any of the reference signatures.
Each generated signature should represent a plausible NEW signing instance by the same writer, preserving the writer's characteristic style while naturally varying from one sample to another.
The generated samples should have realistic intra-writer variation. They should NOT be identical to one another.
Some natural variation should occur in:

stroke curvature
stroke length
pen pressure
character proportions
spacing
baseline position
starting and ending points
minor stroke deviations
degree of compactness
writing speed and fluidity
The signatures should look like authentic human handwriting rather than digital artwork.
Use a realistic black or dark-blue ballpoint pen on plain white paper.
The final images should resemble genuine scanned handwritten Bengali signatures.
DO NOT introduce:

fonts
printed Bengali text
typesetting
calligraphy
vector-like strokes
perfectly smooth mathematical curves
perfectly uniform stroke width
excessive decorative flourishes
artificial symmetry
digital effects
shadows
watermarks
background objects
extra text
IMPORTANT:
Do not intentionally add obvious AI artifacts. The purpose is to create realistic, challenging synthetic handwritten signatures that are visually similar to genuine human signatures.
Output exactly 12 distinct signature images.
12 image in 3 row and 4 column strictly maintain this please
```

## Prompt B (GPT), verbatim

```
make better quality
you are given a Bengali text

Bengali script and character formation
overall signature structure
stroke order and stroke direction
stroke rhythm and writing speed
pen pressure and pressure variation
stroke thickness
slant and baseline
proportions and aspect ratio
spacing between characters and components
size of individual characters
connected versus separated strokes
characteristic loops, curves, hooks, crossings, and flourishes
beginning and ending strokes
pen-lift behavior
natural inconsistencies and variations
degree of neatness versus messiness
overall visual complexity
Using the text generate bengali signature
CRITICAL REQUIREMENT:
The 12 generated signatures must be NEW signatures. Do NOT copy, trace, reproduce, or make minor pixel-level modifications of any of the reference signatures.
Each generated signature should represent a plausible NEW signing instance by the same writer, preserving the writer's characteristic style while naturally varying from one sample to another.
The generated samples should have realistic intra-writer variation. They should NOT be identical to one another.
Some natural variation should occur in:

stroke curvature
stroke length
pen pressure
character proportions
spacing
baseline position
starting and ending points
minor stroke deviations
degree of compactness
writing speed and fluidity
The signatures should look like authentic human handwriting rather than digital artwork.
Use a realistic black or dark-blue ballpoint pen on plain white paper.
The final images should resemble genuine scanned handwritten Bengali signatures.
DO NOT introduce:

fonts
printed Bengali text
typesetting
calligraphy
vector-like strokes
perfectly smooth mathematical curves
perfectly uniform stroke width
excessive decorative flourishes
artificial symmetry
digital effects
shadows
watermarks
background objects
extra text
IMPORTANT:
Do not intentionally add obvious AI artifacts. The purpose is to create realistic, challenging synthetic handwritten signatures that are visually similar to genuine human signatures.
Output exactly 12 distinct signature images.
12 image in 3 row and 4 column strictly maintain this please
```
