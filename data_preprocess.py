import csv
import json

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

with (
    open("data/Данные_для_кандидатов/train.csv", encoding="utf-8", newline="") as src,
    open("data/Данные_для_кандидатов/train.jsonl", "w", encoding="utf-8") as dst,
):
    for row in csv.DictReader(src):
        messages = json.loads(row["payload"])
        dialogue = []
        for m in messages:
            if not m["side"]:
                dialogue.append(m['text'])
        dialogue = "\n".join(dialogue)

        # dialogue = "\n".join(
        #     f"{'Продавец' if m['side'] else 'Покупатель'}: {m['text']}"
        #     for m in messages
        # )

        example = {
            "prompt": [
                {
                    "role": "system",
                    "content": get_system_prompt(row["vertical"]),
                },
                {
                    "role": "user",
                    "content": f"Категория: {row['vertical']}\n\n{dialogue}",
                },
            ],
            "completion": [
                {"role": "assistant", "content": row["target"]}
            ],
        }
        dst.write(json.dumps(example, ensure_ascii=False) + "\n")