import torch
from pathlib import Path
from diffusers import StableDiffusionXLPipeline

# =========================
# НАСТРОЙКИ
# =========================
BASE_DIR = Path(__file__).resolve().parent
LORA_DIR = BASE_DIR / "outputs" / "sdxl_me_lora"
SAVE_DIR = BASE_DIR / "outputs" / "generated"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"

TOKEN = "ivxperson"
SUBJECT_CLASS = "man"   # или woman

IMAGES_PER_PROMPT = 4
GUIDANCE_SCALE = 7.0
NUM_INFERENCE_STEPS = 40

# SDXL лучше всего чувствует себя на 1024x1024
WIDTH = 1024
HEIGHT = 1024

PROMPTS = [
    # обязательные для задания — по токену
    ("token_forest", f"portrait photo of {TOKEN} {SUBJECT_CLASS} in a forest, high quality, realism, detailed face"),
    ("token_city",   f"portrait photo of {TOKEN} {SUBJECT_CLASS} in a city, high quality, realism, detailed face"),
    ("token_beach",  f"portrait photo of {TOKEN} {SUBJECT_CLASS} on a beach, high quality, realism, detailed face"),

    # обязательные для задания — по полу
    ("class_forest", f"portrait photo of a {SUBJECT_CLASS} in a forest, high quality, realism, detailed face"),
    ("class_city",   f"portrait photo of a {SUBJECT_CLASS} in a city, high quality, realism, detailed face"),
    ("class_beach",  f"portrait photo of a {SUBJECT_CLASS} on a beach, high quality, realism, detailed face"),

    # дополнительные красивые варианты
    ("token_cyberpunk", f"portrait photo of {TOKEN} {SUBJECT_CLASS} in a cyberpunk city at night, high quality, realism, cinematic lighting, detailed face"),
    ("token_elf_city",  f"portrait photo of {TOKEN} {SUBJECT_CLASS} in an elven city, high quality, realism, fantasy architecture, detailed face"),
    ("token_metal",     f"portrait photo of {TOKEN} {SUBJECT_CLASS} as a metallic android, high quality, realism, polished metal details, detailed face"),
]

if not LORA_DIR.exists():
    raise FileNotFoundError(f"Не найдена папка LoRA: {LORA_DIR}")

print("Загружаю SDXL base...")
pipe = StableDiffusionXLPipeline.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
).to("cuda")

print("Подключаю LoRA...")
pipe.load_lora_weights(str(LORA_DIR))

# Можно попробовать чуть слабее/сильнее:
# pipe.set_adapters(["default"], adapter_weights=[0.9])

for prompt_name, prompt in PROMPTS:
    prompt_dir = SAVE_DIR / prompt_name
    prompt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nГенерация: {prompt_name}")
    print(prompt)

    for i in range(IMAGES_PER_PROMPT):
        seed = 1000 + i
        generator = torch.Generator(device="cuda").manual_seed(seed)

        image = pipe(
            prompt=prompt,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            width=WIDTH,
            height=HEIGHT,
            generator=generator,
        ).images[0]

        out_path = prompt_dir / f"{prompt_name}_{i:02d}_seed{seed}.png"
        image.save(out_path)
        print(f"saved: {out_path}")

print("\nГотово.")
print(f"Все изображения сохранены в: {SAVE_DIR}")