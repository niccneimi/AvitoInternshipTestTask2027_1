import csv
import json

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
                    "content": (
                        "Определи итоговую максимальную цену по тексту."
                        "Если указано несколько цен, выбрать наибольшую."
                        "Если указан диапозон, выбрать верхнюю границу."
                        "Верни только текст цены, скопируй её дословно из диалога без преобразования чисел и единиц."
                        "Если нет подходящей цены, верни NONE."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Категория: {row['vertical']}\n\n{dialogue}",
                },
            ],
            "completion": [
                {"role": "assistant", "content": row["target"]}
            ]
        }
        dst.write(json.dumps(example, ensure_ascii=False) + "\n")