import torch
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
import time

# 1. Настройки
model_id = "Qwen/Qwen2-VL-2B-Instruct"

print("Loading model...")

# Указываем лимиты памяти для каждой видеокарты (оставляя по 1 ГБ про запас для системы)
# 0 - это первая карта (например, 2080 Super на 8GB)
# 1 - это вторая карта (например, 2060 на 6GB)
# "cpu" - это резерв в вашей оперативной памяти (48 ГБ)
max_memory_mapping = {
    0: "7GB", 
    1: "5GB", 
    "cpu": "30GB" 
}

# 2. Загрузка модели
# device_map="auto" автоматически распределит слои модели по картам согласно max_memory
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id, 
    torch_dtype="auto", 
    device_map="auto",
    max_memory=max_memory_mapping
)

processor = AutoProcessor.from_pretrained(model_id)

def analyze_with_qwen(image_path, text_prompt):
    try:
        # Проверяем картинку
        image = Image.open(image_path)
        
        # Формируем запрос в стиле диалога
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]

        start_time = time.time()

        # Подготовка данных 
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        # Генерируем тензоры
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        
        # ВАЖНО: При использовании device_map="auto", мы отправляем входные данные 
        # не на жесткий "cuda:0", а туда, где физически находится первый слой модели
        inputs = inputs.to(model.device)

        print("Proccessing...")
        
        # Генерация ответа
        generated_ids = model.generate(**inputs, max_new_tokens=256)
        
        # Отрезаем промпт от ответа
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        
        print(f"--- Ready in {time.time() - start_time:.2f} sec ---")
        return output_text[0]
        
    except Exception as e:
        return f"❌ Error: {e}"

# 3. Запуск
img_path = r"C:\Users\admin\Downloads\Снимок экрана 2026-02-25 091030.png"
prompt = "What is it?"

print(f"\nQuestion: {prompt}")
result = analyze_with_qwen(img_path, prompt)
print(f"\nAnswer from Qwen2-VL:\n{result}")