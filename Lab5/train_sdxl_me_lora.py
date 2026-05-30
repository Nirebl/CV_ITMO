import subprocess
import sys
from pathlib import Path

# =========================
# НАСТРОЙКИ
# =========================
BASE_DIR = Path(__file__).resolve().parent

DIFFUSERS_DIR = BASE_DIR / "../diffusers"
TRAIN_SCRIPT = DIFFUSERS_DIR / "examples" / "dreambooth" / "train_dreambooth_lora_sdxl.py"

INSTANCE_DIR = BASE_DIR / "../my_face_dataset"   # твои фото
CLASS_DIR = BASE_DIR / "data" / "class"         # может быть пустой
OUTPUT_DIR = BASE_DIR / "outputs" / "sdxl_me_lora"

MODEL_NAME = "stabilityai/stable-diffusion-xl-base-1.0"

# Уникальный токен и класс
TOKEN = "ivxperson"
SUBJECT_CLASS = "man"   # замени на "woman", если нужно

INSTANCE_PROMPT = f"photo of {TOKEN} {SUBJECT_CLASS}"
CLASS_PROMPT = f"photo of a {SUBJECT_CLASS}"

# Параметры под RTX 4080 Super 16 GB
RESOLUTION = 1024
TRAIN_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 4
LEARNING_RATE = 1e-4
MAX_TRAIN_STEPS = 100
CHECKPOINTING_STEPS = 200
NUM_CLASS_IMAGES = 200
RANK = 16
SEED = 42

# Если у тебя есть bitsandbytes и хочешь чуть экономнее по памяти — включи True.
# Если нет, оставь False.
USE_8BIT_ADAM = False

# =========================
# ПРОВЕРКИ
# =========================
if not TRAIN_SCRIPT.exists():
    raise FileNotFoundError(
        f"Не найден официальный training script:\n{TRAIN_SCRIPT}\n"
        f"Сначала клонируй diffusers в папку {DIFFUSERS_DIR}"
    )

if not INSTANCE_DIR.exists():
    raise FileNotFoundError(f"Не найдена папка с твоими фото: {INSTANCE_DIR}")

instance_images = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
    instance_images.extend(INSTANCE_DIR.glob(ext))

if len(instance_images) < 8:
    raise RuntimeError(
        f"Найдено только {len(instance_images)} изображений в {INSTANCE_DIR}. "
        f"Я советую хотя бы 8-10 фото."
    )

CLASS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# КОМАНДА ОБУЧЕНИЯ
# =========================
cmd = [
    sys.executable, "-m", "accelerate.commands.launch",
    str(TRAIN_SCRIPT),

    "--pretrained_model_name_or_path", MODEL_NAME,
    "--instance_data_dir", str(INSTANCE_DIR),
    "--class_data_dir", str(CLASS_DIR),
    "--output_dir", str(OUTPUT_DIR),

    "--instance_prompt", INSTANCE_PROMPT,
    "--class_prompt", CLASS_PROMPT,

    "--with_prior_preservation",
    "--prior_loss_weight", "1.0",
    "--num_class_images", str(NUM_CLASS_IMAGES),

    "--resolution", str(RESOLUTION),
    "--train_batch_size", str(TRAIN_BATCH_SIZE),
    "--gradient_accumulation_steps", str(GRAD_ACCUM_STEPS),
    "--gradient_checkpointing",
    "--learning_rate", str(LEARNING_RATE),
    "--lr_scheduler", "constant",
    "--lr_warmup_steps", "0",
    "--max_train_steps", str(MAX_TRAIN_STEPS),

    "--checkpointing_steps", str(CHECKPOINTING_STEPS),
    "--checkpoints_total_limit", "3",

    "--mixed_precision", "fp16",
    "--rank", str(RANK),
    "--seed", str(SEED),
]

if USE_8BIT_ADAM:
    cmd.append("--use_8bit_adam")

print("Запускаю обучение:\n")
print(" ".join(f'"{x}"' if " " in x else x for x in cmd))
print()

subprocess.run(cmd, check=True)

print("\nГотово.")
print(f"LoRA сохранена в: {OUTPUT_DIR}")