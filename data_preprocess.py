import csv
import json

TRAIN_PATH = "data/Данные_для_кандидатов/train.csv"
VAL_PATH = "data/Данные_для_кандидатов/val.csv"
OUTPUT_PATH = "data/Данные_для_кандидатов/train_final.jsonl"

BASE_SYSTEM = (
    "Определи итоговую максимальную цену по тексту. "
    "Если указано несколько цен, выбрать наибольшую. "
    "Если указан диапазон, выбрать верхнюю границу. "
    "Верни только текст цены, скопируй её дословно из диалога "
    "без преобразования чисел и единиц. "
    "Если нет подходящей цены, верни NONE."
)

SERVICES_SYSTEM = (
    "Определи ценовой ориентир покупателя: его бюджет, максимальную "
    "желаемую цену или финальное ценовое предложение. "
    "Учитывай не только слово «бюджет», но и формулировки "
    "«рассчитываю на», «хочу уложиться», «готов заплатить», "
    "«ближе к», «в районе», «максимум». "
    "Не требуй, чтобы продавец согласился с этой ценой. "
    "Если указан диапазон, выбери верхнюю границу. "
    "Не считай подходящей ценой стоимость у конкурентов или других "
    "исполнителей, прошлых покупок, материалов, замеров и "
    "сопутствующих работ. Не используй даты, размеры, количество, "
    "номера моделей и другие числа, не обозначающие цену. "
    "Если собственный ценовой ориентир покупателя не указан, верни NONE. "
    "Верни только подходящий фрагмент цены дословно из текста, "
    "без преобразования чисел и единиц."
)

def get_system_prompt(vertical):
    return SERVICES_SYSTEM if vertical == "Services" else BASE_SYSTEM

def main():
    seen_chat_ids = set()
    written = 0
    duplicates = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as dst:
        for path in [TRAIN_PATH, VAL_PATH]:
            with open(
                path,
                encoding="utf-8-sig",
                newline="",
            ) as src:
                for row in csv.DictReader(src):
                    chat_id = str(row["chat_id"])

                    if chat_id in seen_chat_ids:
                        duplicates += 1
                        continue

                    seen_chat_ids.add(chat_id)

                    messages = json.loads(row["payload"])
                    dialogue = "\n".join(
                        message["text"]
                        for message in messages
                        if not message["side"]
                    )

                    example = {
                        "prompt": [
                            {
                                "role": "system",
                                "content": get_system_prompt(
                                    row["vertical"]
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Категория: {row['vertical']}\n\n"
                                    f"{dialogue}"
                                ),
                            },
                        ],
                        "completion": [{
                            "role": "assistant",
                            "content": row["target"],
                        }],
                    }

                    dst.write(
                        json.dumps(
                            example,
                            ensure_ascii=False,
                        ) + "\n"
                    )
                    written += 1

if __name__ == "__main__":
    main()