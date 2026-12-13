**experiment_id** : baseline
**baseline_id** : -
**hypothesis** :  В данных есть объекты в которых target_price не соответсвует лексически цене из диалога. Decoder-only модель может предсказывать лучшую цену более гибко, если сделать SFT на данных.

**change :** сделаем LORA-SFT open-source decoder-only модели на размеченных данных, где промпт это текст диалога, а ожидаемый ответ, это истинная цена которую нужно предсказать(target_price)

**config / code :** 
Не используем side: true (тексты продавца)
Qwen/Qwen3-4B-Instruct-2507
2000 объектов из train
1 эпоха
loss только по таргету(response only)
https://github.com/niccneimi/AvitoInternshipTestTask2027_1/commit/b401e90ac73df2411c5cdf5f606ff8ab9f63684b

**folds / seeds :** 42
**train / val :** (mean_token_accuracy / Macro-F1) ? / 0.803583
**LB :** Макро-F1 = 0.78286 (Goods 0.893, Realty 0.851, Services 0.477, Transport 0.910)

**decision :** Принять решение как baseline. Основное ограничение - Services - модель плохо отличает цену предложенную покупателем от посторонних чисел, разрыв val/LB небольшой, признаков переобучения нет. 
**next_step :**  Адаптировать системный промпт под Services, для учета неочевидных формулировок бюджета (50-60 бюджет, хотелось бы уложиться в, ближе к 60), а также устранения ошибочных принятий за target цен конкурентов, дат, размеров, колличества, просто упомянутых цен не относящихся к объявлению или бюджету покупателя.

---

**experiment_id** : model_a
**baseline_id** : baseline
**hypothesis** : специфичный промпт под services может дать прирост
**change:** отдельный system prompt для services

**config / code :** 
baseline +
отдельный system prompt для services
https://github.com/niccneimi/AvitoInternshipTestTask2027_1/commit/3da8cb493853ceea293e8e6a20f7bb4756d67d58

**folds / seeds :** 42
**train / val mean :** ? / 0.828662
**LB :** -
**decision :** принять model_a. recall по Services вырос, однако precision все ещё низкий
**next_step :**  обучить модель на всех данных services

---

**experiment_id** : model_b
**baseline_id** : model_a
**hypothesis** : добавление большего количество данных по категории services может дать прирост именно по precision
**change:** отдельный system prompt для services

**config / code :** 
model_a +
все данные services
https://github.com/niccneimi/AvitoInternshipTestTask2027_1/commit/0f7ee4a3739f329506bea3116ec6fee7f770ef10

**folds / seeds :** 42
**train / val mean :** ? / 0.842737
**LB :** -
**decision :** Принимаем.  Добавление данных дало прирост, стоит использовать все данные
**next_step :**  использовать все доступные данные train

---

**experiment_id** : model_c
**baseline_id** : model_b
**hypothesis** : использование всех доступных данных может дать общий прирос в каждой из vertical
**change:** использование всех данных

**config / code :** 
model_a +
все данные
https://github.com/niccneimi/AvitoInternshipTestTask2027_1/commit/c0f08fbf516709d16f29c9c9f3642ecd83d7379e

**folds / seeds :** 42
**train / val mean :** ? / 0.879282
**LB :** Макро-F1 = 0.89163 (Goods 0.924, Realty 0.896, Services 0.800, Transport 0.947)
**decision :**  Принять. Видно что почти все target лежат у покупателя, поэтому только данных покупателя достаточно. Однако модель допускает ошибки в генерации при найденном нужном target. Есть резерв для роста качества в этом
**next_step :**  сопоставлять сгенерированный target с наиболее похожем фрагментом цены в тексте покупателя и возращать этот фрагмент дословно

---

**experiment_id** : final
**baseline_id** : model_c
**hypothesis** : постпроцессинг может убрать ошибку генерации похожих но не точных по target ответов. обучение на train + val даст дополнительную информацию

**change :**  обучение на train+val, построцессинг 

**config / code :**
model_a +
все данные
в master last commit

**folds / seeds :** 42
**train / val mean :** ? / 0.882910
**LB :** Макро-F1 = 0.89863 (Goods 0.927, Realty 0.905, Services 0.816, Transport 0.948)
**decision :** Принять как финальное решение
**next_step :** -

| **experiment_id** | vertical  | val_metric | baseline_val | Δ        |
| ----------------- | --------- | ---------- | ------------ | -------- |
| baseline          | Goods     | 0.890263   | -            | 0.890263 |
| baseline          | Transport | 0.896321   | -            | 0.896321 |
| baseline          | Realty    | 0.835913   | -            | 0.835913 |
| baseline          | Services  | 0.591837   | -            | 0.591837 |
| model_a           | Goods     | 0.884793   | 0.890263     | -0.00546 |
| model_a           | Transport | 0.896873   | 0.896321     | 0.00055  |
| model_a           | Realty    | 0.828221   | 0.835913     | -0.00769 |
| model_a           | Services  | 0.704762   | 0.591837     | 0.11292  |
| model_b           | Goods     | 0.867176   | 0.884793     |          |
| model_b           | Transport | 0.910644   | 0.896873     |          |
| model_b           | Realty    | 0.856287   | 0.828221     |          |
| model_b           | Services  | 0.736842   | 0.704762     |          |
| model_c           | Goods     | 0.934375   | 0.867176     |          |
| model_c           | Transport | 0.947791   | 0.910644     |          |
| model_c           | Realty    | 0.890282   | 0.856287     |          |
| model_c           | Services  | 0.744681   | 0.736842     |          |

