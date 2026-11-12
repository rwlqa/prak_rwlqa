# Разбор источников

[English version](LINKREVIEW.en.md) · [Обзор литературы](RELATED_WORK.md) · [BibTeX](paper/references.bib)

Тематическая подборка из 44 работ к проекту. Названия, авторы и даты 40 исходных препринтов сверены со страницами arXiv. Для MID, Leapfrog Diffusion, MotionDiffuser, DDIM, DPM-Solver и Consistency Models в библиографии приведены данные опубликованных версий. Добавлены FlowChain, источник Energy Score и две работы о пешеходных данных. Заметки описывают связь каждой работы с постановкой проекта. Приведённые ссылки на код взяты из прежней подборки, их запуск отдельно не проверялся.

## Потоковое обновление и обратная связь

**[1] Streaming Diffusion Policy: Fast Policy Synthesis with Variable Noise Diffusion Models** (Høeg и др., 2024). Буфер частично расшумлённых действий обновляется по новым наблюдениям. Это аналог повторного использования незавершённой генерации в управлении. [Первоисточник](https://arxiv.org/abs/2406.04806).

**[2] CL-DiffPhyCon: Closed-loop Diffusion Control of Complex Physical Systems** (Wei и др., 2024). Разные моменты физического времени имеют разные уровни шума. Асинхронное расшумление включает обратную связь при расчёте будущих управляющих воздействий. [Первоисточник](https://arxiv.org/abs/2408.03124), [GitHub](https://github.com/AI4Science-WestlakeU/CL_DiffPhyCon).

**[3] Accelerated Sequential Flow Matching: A Bayesian Filtering Perspective** (Huang и др., 2026). Обучает перенос от предыдущего прогнозного распределения к следующему. Здесь полезен как альтернатива использованию отдельного промежуточного тензора MID. [Первоисточник](https://arxiv.org/abs/2602.05319), [GitHub](https://github.com/Graph-COM/Sequential_Flow_Matching).

**[4] Real-Time Iteration Scheme for Diffusion Policy** (Duan и др., 2025). Использует предыдущую последовательность действий как начальное приближение нового расчёта. Для сравнения полезно различать такой перенос и продолжение того же незавершённого расчёта. [Первоисточник](https://arxiv.org/abs/2508.05396).

**[5] Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion** (Chen и др., 2024). Обучает расшумление последовательности с разными уровнями шума у элементов. Такая модель допускает гибкие расписания, тогда как в опыте с MID параметры генератора фиксированы. [Первоисточник](https://arxiv.org/abs/2407.01392).

**[6] Real-Time Execution of Action Chunking Flow Policies** (Black и др., 2025). Строит следующий фрагмент команд во время исполнения текущего и согласует их на стыке. Важен для сравнения вычислительной задержки и задержки исполнения. [Первоисточник](https://arxiv.org/abs/2506.07339).

**[7] Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation** (Xue и др., 2025). Разделяет медленное визуальное планирование и быструю зрительно-тактильную коррекцию. Это способ сократить время реакции, оставив тяжёлый генератор в более медленном контуре. [Первоисточник](https://arxiv.org/abs/2503.02881).

**[8] FA-RDP: A Frequency-Adaptive Reactive Diffusion Policy for Contact-Rich Manipulation** (Zhuo и др., 2026). Подстраивает частоту обновлений и число шагов под неоднозначность действия. Это близкая идея адаптивного бюджета в задаче контактной робототехники. [Первоисточник](https://arxiv.org/abs/2607.28596).

## Прогноз траекторий и планирование

**[9] Stochastic Trajectory Prediction via Motion Indeterminacy Diffusion** (Gu и др., 2022). Диффузионный прогноз пешеходов учитывает историю и взаимодействия. В проекте MID служит замороженной базой для всех вариантов обновления. [Первоисточник](https://openaccess.thecvf.com/content/CVPR2022/html/Gu_Stochastic_Trajectory_Prediction_via_Motion_Indeterminacy_Diffusion_CVPR_2022_paper.html), [GitHub](https://github.com/gutianpei/MID).

**[10] Leapfrog Diffusion Model for Stochastic Trajectory Prediction** (Mao и др., 2023). Обучаемый инициализатор пропускает часть расшумления. В экспериментах с MID короткое расписание проверяется при прежних весах генератора. [Первоисточник](https://openaccess.thecvf.com/content/CVPR2023/html/Mao_Leapfrog_Diffusion_Model_for_Stochastic_Trajectory_Prediction_CVPR_2023_paper.html), [GitHub](https://github.com/MediaBrain-SJTU/LED).

**[11] MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion** (Jiang и др., 2023). Моделирует совместные прогнозы движения и направляет генерацию дополнительными условиями. Полезен для различения зависимости между участниками и повторного использования вычислений. [Первоисточник](https://openaccess.thecvf.com/content/CVPR2023/html/Jiang_MotionDiffuser_Controllable_Multi-Agent_Motion_Prediction_Using_Diffusion_CVPR_2023_paper.html).

**[41] Fast Inference and Update of Probabilistic Density Estimation on Trajectory Prediction** (Maeda и Ukita, 2023). FlowChain быстро обновляет плотность будущих траекторий после нового наблюдения с помощью нормализующих потоков. Это близкая постановка с другой моделью обновления. [Первоисточник](https://openaccess.thecvf.com/content/ICCV2023/html/Maeda_Fast_Inference_and_Update_of_Probabilistic_Density_Estimation_on_Trajectory_ICCV_2023_paper.html).

**[12] DiffTraj: Generating GPS Trajectory with Diffusion Probabilistic Model** (Zhu и др., 2023). Генерирует синтетические GPS-траектории. Даёт пример диффузионного представления траектории для другой задачи. [Первоисточник](https://arxiv.org/abs/2304.11582).

**[13] Diffusion-Based Planning for Autonomous Driving with Flexible Guidance** (Zheng и др., 2025). Использует направляемую диффузию для планирования движения автомобиля. Критерии пригодности плана отличаются от оценки распределения пешеходных траекторий. [Первоисточник](https://arxiv.org/abs/2501.15564).

**[14] Planning with Diffusion for Flexible Behavior Synthesis** (Janner и др., 2022). Достраивает поведение под цели и ограничения задачи. Показывает, как условие на траекторию можно задавать на этапе генерации. [Первоисточник](https://arxiv.org/abs/2205.09991).

**[15] Is Conditional Generative Modeling all you need for Decision-Making?** (Ajay и др., 2022). Формулирует выбор поведения как условную генерацию по заданному результату. Это пример условия из задачи управления, где качество зависит от исполненного поведения. [Первоисточник](https://arxiv.org/abs/2211.15657).

**[16] AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners** (Liang и др., 2023). Дообучает планировщик на отобранных синтетических траекториях. Меняются веса генератора, а в исследовании MID контроллер выбирает действие для одной генерации. [Первоисточник](https://arxiv.org/abs/2302.01877).

**[17] Diffusion Policy: Visuomotor Policy Learning via Action Diffusion** (Chi и др., 2023). Строит последовательности действий по наблюдениям. Служит основой нескольких потоковых и реактивных методов управления. [Первоисточник](https://arxiv.org/abs/2303.04137).

**[18] DiffPhyCon: A Generative Approach to Control Complex Physical Systems** (Wei и др., 2024). Генерирует траектории состояний и управляющих воздействий в физических системах. Полезна как основа для сравнения с замкнутым контуром CL-DiffPhyCon. [Первоисточник](https://arxiv.org/abs/2407.06494), [GitHub](https://github.com/AI4Science-WestlakeU/diffphycon).

## Условие по наблюдениям

**[19] CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation** (Tashiro и др., 2021). Восстанавливает пропуски во временном ряду по наблюдаемой части. Помогает описать распределение при частичных наблюдениях. [Первоисточник](https://arxiv.org/abs/2107.03502), [GitHub](https://github.com/ermongroup/CSDI).

**[20] Autoregressive Denoising Diffusion Models for Multivariate Probabilistic Time Series Forecasting** (Rasul и др., 2021). Применяет диффузию в авторегрессионном прогнозе. Последовательность прогнозных моментов растёт по одному, тогда как MID расшумляет весь прогнозный горизонт совместно. [Первоисточник](https://arxiv.org/abs/2101.12072).

**[21] Non-autoregressive Conditional Diffusion Models for Time Series Prediction** (Shen и Kwok, 2023). Генерирует будущий участок временного ряда совместно. Полезна для сравнения способов задания условия на известной истории. [Первоисточник](https://arxiv.org/abs/2306.05043).

**[22] Score-based Data Assimilation** (Rozet и Louppe, 2023). Согласует траектории с неполными или шумными измерениями. Модель наблюдения входит в задачу восстановления отдельно от обучения генератора. [Первоисточник](https://arxiv.org/abs/2306.10574).

**[23] Diffusion-based Time Series Imputation and Forecasting with Structured State Space Models** (Alcaraz и Strodthoff, 2022). Использует модель пространства состояний внутри диффузии для рядов с пропусками и прогноза. Её вклад относится к архитектуре обработки временной зависимости. [Первоисточник](https://arxiv.org/abs/2208.09399), [GitHub](https://github.com/AI4HealthUOL/SSSD).

**[24] Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting** (Kollovieh и др., 2023). Вводит условие во время вывода и уточняет готовые прогнозы. Этот способ уточнения близок по цели; исходный объект здесь уже завершённый прогноз. [Первоисточник](https://arxiv.org/abs/2307.11494), [GitHub](https://github.com/amazon-science/unconditional-time-series-diffusion).

## Повторное зашумление и обратные задачи

**[25] Restart Sampling for Improving Generative Processes** (Xu и др., 2023). Повторно добавляет шум и выполняет обратное интегрирование. В проекте возврат восстанавливает сохранённое состояние с его прежним уровнем шума. [Первоисточник](https://arxiv.org/abs/2306.14878), [GitHub](https://github.com/Newbeeer/diffusion_restart_sampling).

**[26] Solving Diffusion Inverse Problems with Restart Posterior Sampling** (Ahmed и Makin, 2025). Применяет перезапуски к обратным задачам диффузии. Полезен для сравнения способов согласовать образец с измерениями. [Первоисточник](https://arxiv.org/abs/2511.20705).

**[27] RePaint: Inpainting using Denoising Diffusion Probabilistic Models** (Lugmayr и др., 2022). Чередует повторное зашумление и расшумление при восстановлении изображений. Это пример пересчёта части результата при заданной наблюдаемой области. [Первоисточник](https://arxiv.org/abs/2201.09865).

**[28] Diffusion Posterior Sampling for General Noisy Inverse Problems** (Chung и др., 2022). Вводит измерения в диффузионное сэмплирование через приближение апостериорного обновления. Полезна для постановок с явно заданной моделью измерений. [Первоисточник](https://arxiv.org/abs/2209.14687), [GitHub](https://github.com/DPS2022/diffusion-posterior-sampling).

**[29] Denoising Diffusion Restoration Models** (Kawar и др., 2022). Решает линейные обратные задачи с предварительно обученной диффузионной моделью. Связь с проектом состоит в учёте наблюдений на этапе вывода. [Первоисточник](https://arxiv.org/abs/2201.11793).

## Ускорение генерации

**[30] Denoising Diffusion Implicit Models** (Song и др., 2021). Меняет расписание расшумления при тех же весах. Детерминированный вариант используется для всех действий в эксперименте. [Первоисточник](https://openreview.net/pdf/d01650b6472e18084dcf272952f04a11ffbd6065.pdf).

**[31] DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps** (Lu и др., 2022). Ускоряет численное интегрирование диффузионного ОДУ. Это отдельный источник выигрыша при неизменном условии. [Первоисточник](https://proceedings.neurips.cc/paper_files/paper/2022/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html).

**[32] DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models** (Lu и др., 2022). Приспосабливает быстрый численный метод к направляемой генерации. В данном сравнении численный метод общий для всех действий. [Первоисточник](https://arxiv.org/abs/2211.01095).

**[33] UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models** (Zhao и др., 2023). Использует схему предиктор–корректор для ускорения генерации. Такой корректор относится к численному решению при заданном контексте. [Первоисточник](https://arxiv.org/abs/2302.04867), [GitHub](https://github.com/wl-zhao/UniPC).

**[34] Consistency Models** (Song и др., 2023). Поддерживает генерацию за один или несколько шагов после отдельного обучения или дистилляции. Это архитектурная альтернатива сокращению расписания MID. [Первоисточник](https://proceedings.mlr.press/v202/song23a.html).

**[35] Progressive Distillation for Fast Sampling of Diffusion Models** (Salimans и Ho, 2022). Переносит часть вычислений из вывода в обучение с помощью последовательной дистилляции. Вклад такого обучения нужно учитывать при сравнении стоимости методов. [Первоисточник](https://arxiv.org/abs/2202.00512).

**[36] Elucidating the Design Space of Diffusion-Based Generative Models** (Karras и др., 2022). Разделяет параметризацию, расписание шума и численный метод. Помогает описать, какие элементы генерации фиксируются при проверке выбора действия. [Первоисточник](https://arxiv.org/abs/2206.00364).

## Основы, метрика и данные

**[37] Denoising Diffusion Probabilistic Models** (Ho и др., 2020). Задаёт прямой процесс зашумления и обучаемый обратный процесс. В проекте важны состояния, которые появляются между начальным шумом и готовой траекторией. [Первоисточник](https://arxiv.org/abs/2006.11239), [GitHub](https://github.com/hojonathanho/diffusion).

**[38] Score-Based Generative Modeling through Stochastic Differential Equations** (Song и др., 2020). Связывает диффузию в непрерывном времени с вероятностным потоком. Даёт основу для сравнения численных решателей при фиксированном условии. [Первоисточник](https://arxiv.org/abs/2011.13456).

**[39] Flow Matching for Generative Modeling** (Lipman и др., 2022). Обучает поле скоростей для переноса распределений. На этом строится последовательный перенос в Sequential Flow Matching. [Первоисточник](https://arxiv.org/abs/2210.02747).

**[40] Classifier-Free Diffusion Guidance** (Ho и Salimans, 2022). Сочетает условную и безусловную оценки для управления выборкой. Сила направления меняет распределение результатов и сама требует оценки качества. [Первоисточник](https://arxiv.org/abs/2207.12598).

**[42] Strictly Proper Scoring Rules, Prediction, and Estimation** (Gneiting и Raftery, 2007). Определяет Energy Score для оценки многомерного вероятностного прогноза. В эксперименте метрика применяется к совместному вектору из 11 двумерных позиций. [Первоисточник](https://doi.org/10.1198/016214506000001437).

**[43] You'll Never Walk Alone: Modeling Social Behavior for Multi-Target Tracking** (Pellegrini и др., 2009). Описывает пешеходные записи BIWI/ETH и моделирует взаимодействия при слежении. В проекте записи служат источником наблюдений и истинных продолжений. [Первоисточник](https://www.research-collection.ethz.ch/entities/publication/d9c41b53-a4cf-45c8-b438-3c1f3098c3e8).

**[44] Crowds by Example** (Lerner и др., 2007). Публикует примеры реального движения для моделирования толпы. Записи UCY входят в используемый пешеходный набор ETH/UCY. [Первоисточник](https://diglib.eg.org/items/1cf9547e-9e21-4cd1-b327-cf98d1abc8d3).
