"""Multi-modal signal: provenance metadata for non-text content.

Provenance Guard cannot analyze image pixels, but a creative platform almost
always has the file's metadata, and metadata is where the strongest provenance
evidence usually lives. Generative tools stamp their name into EXIF/XMP or write
a C2PA content-credential manifest; cameras stamp make, model, lens, and
exposure. This signal reads those structured fields.

What it measures, given a metadata dict:
  - generator / software / ai_tool fields naming a known AI image tool -> AI
  - a `prompt` field (someone prompted a generator) -> AI
  - a C2PA / content_credentials manifest flagged as AI-generated -> AI
  - camera make/model and real EXIF exposure fields -> camera/human
  - empty or absent metadata -> neutral (0.5)

What it misses: metadata is trivially stripped or forged, so absence proves
nothing and a confident "human" verdict from metadata alone is unsafe. It is
treated as one signal, combined with caption-text analysis, never as proof.

Output: {p_ai, available, features, notes}.
"""

AI_IMAGE_TOOLS = (
    "dall-e", "dalle", "midjourney", "stable diffusion", "stablediffusion",
    "firefly", "imagen", "flux", "gpt", "gemini", "ideogram", "leonardo",
    "nightcafe", "generative", "ai",
)
CAMERA_MAKES = (
    "canon", "nikon", "sony", "fujifilm", "panasonic", "leica", "olympus",
    "apple", "samsung", "google", "pixel", "iphone",
)


def _contains_ai_tool(value: str) -> bool:
    v = (value or "").lower()
    return any(tool in v for tool in AI_IMAGE_TOOLS)


def score(metadata: dict) -> dict:
    if not metadata or not isinstance(metadata, dict):
        return {
            "p_ai": 0.5,
            "available": True,
            "features": {"metadata_present": False},
            "notes": ["no metadata provided; metadata signal neutral"],
        }

    md = {str(k).lower(): v for k, v in metadata.items()}
    p = 0.5
    notes = []
    features = {"metadata_present": True}

    # Direct AI-tool tells.
    for field in ("generator", "ai_tool", "software", "creator_tool", "model"):
        val = md.get(field)
        if val and _contains_ai_tool(str(val)):
            p += 0.40
            notes.append(f"{field} names an AI tool: {val}")
            features[field] = val
            break

    if md.get("prompt"):
        p += 0.30
        notes.append("a generation prompt is present in metadata")
        features["prompt"] = True

    cc = md.get("content_credentials") or md.get("c2pa")
    if isinstance(cc, dict):
        if str(cc.get("ai_generated")).lower() in ("true", "1", "yes"):
            p += 0.40
            notes.append("C2PA manifest flags AI generation")
        elif cc.get("ai_generated") is False:
            p -= 0.25
            notes.append("C2PA manifest asserts human capture")
        features["content_credentials"] = True

    # Camera tells.
    make = str(md.get("make") or md.get("camera_make") or "").lower()
    if any(m in make for m in CAMERA_MAKES) and not _contains_ai_tool(make):
        p -= 0.25
        notes.append(f"camera make present: {make}")
        features["camera_make"] = make
    if any(md.get(k) for k in ("iso", "aperture", "f_number", "exposure_time", "lens")):
        p -= 0.15
        notes.append("real exposure/EXIF fields present")
        features["exif_exposure"] = True

    p = max(0.0, min(1.0, p))
    return {"p_ai": round(p, 3), "available": True, "features": features, "notes": notes}
