# Проверенные среды

В таблицах приведены установленные версии из трёх сред Python на 18 декабря 2026 года. Для установки используйте [инструкцию проекта](../README.md#подготовка). Версии транзитивных зависимостей при новой установке могут отличаться. На странице [дашборда](../dashboard/README_dashboard.md) отдельно указана системная зависимость OpenMP для LightGBM.

Названия лицензий получены из полей License-Expression, License и классификаторов пакетов через importlib.metadata. Если поля отсутствовали, проверен текст приложенного файла условий. Совпадение по фрагменту текста отмечено как семейство. Для пакетов с несколькими компонентами нужно учитывать все условия из их поставки.

Владелец и условия распространения исходного архива Shanghai-Telcome-Six-Months-DataSet.zip по локальным материалам не установлены. Сам ZIP в Git не включён. В закрытой версии хранятся 12 извлечённых файлов Excel и производные данные с идентификаторами абонентов. Условия распространения этих данных требуют отдельного согласования.

Для получения новых прогнозов поведения на странице дашборда в окружение `v234` дополнительно включён CatBoost версии 1.2.10. Зависимость указана в `dashboard/requirements-dashboard.txt`. Отдельное окружение для обучения моделей поведения сохраняется без изменений.

## Среда 1

Python 3.12.3

| Пакет | Версия | Лицензия по данным поставки | Файл условий |
|---|---|---|---|
| anyio | 4.16.0 | MIT | LICENSE |
| appnope | 1.0.0 | BSD-2-Clause | LICENSE |
| argon2-cffi | 25.1.0 | MIT | LICENSE |
| argon2-cffi-bindings | 26.2.0 | MIT | LICENSE |
| arrow | 1.4.0 | Apache Software License | LICENSE |
| asttokens | 3.0.2 | Apache 2.0 | LICENSE |
| async-lru | 2.4.0 | MIT License | LICENSE |
| attrs | 26.1.0 | MIT | LICENSE |
| babel | 2.19.0 | BSD-3-Clause | LICENSE |
| beautifulsoup4 | 4.15.0 | MIT License | LICENSE |
| bleach | 6.4.0 | Apache Software License | LICENSE |
| catboost | 1.2.10 | Apache License, Version 2.0 | не найден |
| certifi | 2026.11.20 | MPL-2.0 | LICENSE |
| cffi | 2.1.1 | MIT-0 | LICENSE |
| charset-normalizer | 3.5.3 | MIT | LICENSE |
| cloudpickle | 3.1.3 | BSD-3-Clause | LICENSE |
| colorama | 0.4.6 | BSD License | LICENSE.txt |
| comm | 0.2.3 | BSD License | LICENSE |
| contourpy | 1.4.0 | BSD-3-Clause | LICENSE |
| cycler | 0.12.1 | BSD License | LICENSE |
| debugpy | 1.8.22 | MIT | LICENSE |
| defusedxml | 0.7.1 | PSFL | LICENSE |
| et_xmlfile | 2.0.0 | MIT | LICENCE.python |
| executing | 2.3.0 | MIT | LICENSE.txt |
| fastjsonschema | 2.22.3 | BSD-3-Clause | LICENSE |
| fonttools | 4.69.1 | MIT | LICENSE |
| fqdn | 1.6.0 | MPL-2.0 | LICENSE |
| graphviz | 0.21 | MIT | LICENSE.txt |
| h11 | 0.16.0 | MIT | LICENSE.txt |
| httpcore | 1.0.9 | BSD-3-Clause | LICENSE.md |
| httpx | 0.29.0 | BSD-3-Clause | LICENSE.md |
| idna | 3.21 | BSD-3-Clause | LICENSE.md |
| ipykernel | 7.4.0 | BSD-3-Clause | LICENSE |
| ipython | 9.19.1 | BSD-3-Clause | COPYING.rst |
| ipython_pygments_lexers | 1.2.0 | BSD-3-Clause | LICENSE |
| ipywidgets | 8.1.9 | BSD 3-Clause License | LICENSE |
| isoduration | 20.11.0 | ISC License (ISCL) | LICENSE |
| jedi | 0.20.1 | MIT | LICENSE.txt |
| Jinja2 | 3.1.6 | BSD License | LICENSE.txt |
| joblib | 1.6.0 | BSD-3-Clause | LICENSE.txt |
| json5 | 0.17.3 | Apache-2.0 | LICENSE |
| jsonpointer | 3.12 | BSD-3-Clause | LICENSE.txt |
| jsonschema | 4.26.0 | MIT | COPYING |
| jsonschema-specifications | 2025.9.1 | MIT | COPYING |
| jupyter | 1.1.1 | BSD | LICENSE |
| jupyter-console | 6.6.3 | BSD License | LICENSE |
| jupyter-events | 0.12.1 | BSD License | LICENSE |
| jupyter-lsp | 2.3.1 | BSD-3-Clause | LICENSE |
| jupyter_builder | 1.3.1 | Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND ISC AND MIT | LICENSE |
| jupyter_client | 8.10.0 | BSD License | LICENSE |
| jupyter_core | 5.9.1 | BSD-3-Clause | LICENSE |
| jupyter_server | 2.21.1 | BSD License | LICENSE |
| jupyter_server_terminals | 0.5.4 | BSD License | LICENSE |
| jupyterlab | 4.6.7 | BSD License | LICENSE |
| jupyterlab_pygments | 0.3.0 | BSD License | LICENSE |
| jupyterlab_server | 2.28.1 | BSD License | LICENSE |
| jupyterlab_widgets | 3.0.17 | BSD License | LICENSE |
| kiwisolver | 1.5.1 | BSD License | LICENSE |
| lark | 1.3.1 | MIT | LICENSE |
| MarkupSafe | 3.0.4 | BSD-3-Clause | LICENSE.txt |
| matplotlib | 3.11.2 | Python Software Foundation License | LICENSE |
| matplotlib-inline | 0.2.2 | BSD-3-Clause | LICENSE |
| mistune | 3.4.0 | BSD-3-Clause | LICENSE |
| narwhals | 2.30.0 | MIT | LICENSE.md |
| nbclient | 0.11.0 | BSD License | LICENSE |
| nbconvert | 7.17.2 | BSD License | LICENSE |
| nbformat | 5.11.1 | BSD License | LICENSE |
| nest-asyncio2 | 1.7.4 | BSD | LICENSE |
| notebook | 7.6.6 | BSD License | LICENSE |
| notebook_shim | 0.2.4 | BSD License | LICENSE |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | LICENSE.txt |
| openpyxl | 3.1.5 | MIT | LICENCE.rst |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | LICENSE |
| pandas | 3.1.2 | BSD-3-Clause | LICENSE |
| pandocfilters | 1.5.1 | BSD-3-Clause | LICENSE |
| parso | 0.8.7 | MIT | LICENSE.txt |
| pexpect | 4.9.0 | ISC license | LICENSE |
| pillow | 13.0.0 | MIT-CMU | LICENSE |
| pip | 24.0 | MIT | LICENSE.txt |
| platformdirs | 4.14.9 | MIT | LICENSE |
| plotly | 7.2.0 | MIT | LICENSE.txt |
| polars | 2.2.0 | MIT License | LICENSE |
| polars-runtime-32 | 2.2.0 | MIT License | LICENSE |
| prometheus_client | 0.26.0 | Apache-2.0 AND BSD-2-Clause | LICENSE |
| prompt_toolkit | 3.0.53 | BSD License | LICENSE |
| psutil | 7.2.2 | BSD-3-Clause | LICENSE |
| ptyprocess | 0.7.0 | ISC License (ISCL) | LICENSE |
| pure_eval | 0.2.4 | MIT | LICENSE.txt |
| pyarrow | 26.0.1 | Apache-2.0 | LICENSE.txt |
| pycparser | 3.12 | BSD-3-Clause | LICENSE |
| Pygments | 2.21.0 | BSD-2-Clause | LICENSE |
| pyparsing | 3.3.3 | MIT | LICENSE |
| python-dateutil | 4.0.0 | BSD-3-Clause | LICENSE |
| python-json-logger | 4.2.0 | BSD-2-Clause | LICENSE |
| PyYAML | 6.0.4 | MIT | LICENSE |
| pyzmq | 27.3.0 | BSD-3-Clause | LICENSE.md |
| referencing | 0.37.0 | MIT | COPYING |
| requests | 2.34.2 | Apache-2.0 | LICENSE |
| rfc3339-validator | 0.1.4 | MIT license | LICENSE |
| rfc3986-validator | 0.1.1 | MIT license | LICENSE |
| rfc3987-syntax | 1.1.0 | MIT | LICENSE |
| rpds-py | 2026.9.1 | MIT | LICENSE |
| scikit-learn | 1.9.1 | BSD-3-Clause | COPYING |
| scipy | 1.18.1 | BSD License | LICENSE.txt |
| seaborn | 0.13.2 | BSD License | LICENSE.md |
| Send2Trash | 2.2.0 | BSD-3-Clause | LICENSE |
| six | 1.17.0 | MIT | LICENSE |
| soupsieve | 4.1.4 | MIT | LICENSE.md |
| stack-data | 0.6.3 | MIT | LICENSE.txt |
| terminado | 0.18.1 | BSD License | LICENSE |
| threadpoolctl | 3.8.0 | BSD-3-Clause | LICENSE |
| tinycss2 | 1.5.1 | BSD License | LICENSE |
| tornado | 6.6.2 | Apache-2.0 | LICENSE |
| traitlets | 5.16.1 | BSD License | LICENSE |
| typing_extensions | 4.16.0 | PSF-2.0 | LICENSE |
| tzdata | 2026.6 | Apache-2.0 | LICENSE |
| uri-template | 1.3.0 | MIT License | LICENSE |
| urllib3 | 2.8.0 | MIT | LICENSE.txt |
| wcwidth | 0.9.6 | MIT License | LICENSE |
| webcolors | 25.10.0 | BSD-3-Clause | LICENSE |
| webencodings | 0.6.1 | BSD License | LICENSE |
| websocket-client | 1.9.2 | Apache-2.0 | LICENSE |
| widgetsnbextension | 4.0.16 | BSD 3-Clause License | LICENSE |

## Среда 234

Python 3.12.3

| Пакет | Версия | Лицензия по данным поставки | Файл условий |
|---|---|---|---|
| altair | 6.4.0 | BSD-3-Clause | LICENSE |
| anyio | 4.16.0 | MIT | LICENSE |
| appnope | 1.0.0 | BSD-2-Clause | LICENSE |
| asttokens | 3.0.2 | Apache 2.0 | LICENSE |
| attrs | 26.1.0 | MIT | LICENSE |
| beautifulsoup4 | 4.15.0 | MIT License | LICENSE |
| bleach | 6.4.0 | Apache Software License | LICENSE |
| certifi | 2026.11.20 | MPL-2.0 | LICENSE |
| charset-normalizer | 3.5.3 | MIT | LICENSE |
| click | 8.5.1 | BSD-3-Clause | LICENSE.txt |
| cloudpickle | 3.1.3 | BSD-3-Clause | LICENSE |
| comm | 0.2.3 | BSD License | LICENSE |
| contourpy | 1.4.0 | BSD-3-Clause | LICENSE |
| cycler | 0.12.1 | BSD License | LICENSE |
| debugpy | 1.8.22 | MIT | LICENSE |
| defusedxml | 0.7.1 | PSFL | LICENSE |
| executing | 2.3.0 | MIT | LICENSE.txt |
| fastjsonschema | 2.22.3 | BSD-3-Clause | LICENSE |
| fonttools | 4.69.1 | MIT | LICENSE |
| h11 | 0.16.0 | MIT | LICENSE.txt |
| idna | 3.22 | BSD-3-Clause | LICENSE.md |
| ipykernel | 7.4.0 | BSD-3-Clause | LICENSE |
| ipython | 9.19.1 | BSD-3-Clause | COPYING.rst |
| ipython_pygments_lexers | 1.2.0 | BSD-3-Clause | LICENSE |
| itsdangerous | 2.2.0 | BSD License | LICENSE.txt |
| jedi | 0.20.2 | MIT | LICENSE.txt |
| Jinja2 | 3.1.6 | BSD License | LICENSE.txt |
| joblib | 1.6.0 | BSD-3-Clause | LICENSE.txt |
| jsonschema | 4.26.0 | MIT | COPYING |
| jsonschema-specifications | 2025.9.1 | MIT | COPYING |
| jupyter_client | 8.10.0 | BSD License | LICENSE |
| jupyter_core | 5.9.1 | BSD-3-Clause | LICENSE |
| jupyterlab_pygments | 0.3.0 | BSD License | LICENSE |
| kiwisolver | 1.5.1 | BSD License | LICENSE |
| lightgbm | 4.7.0 | MIT | LICENSE |
| MarkupSafe | 3.0.4 | BSD-3-Clause | LICENSE.txt |
| matplotlib | 3.11.2 | Python Software Foundation License | LICENSE |
| matplotlib-inline | 0.2.2 | BSD-3-Clause | LICENSE |
| mistune | 3.4.0 | BSD-3-Clause | LICENSE |
| narwhals | 2.31.0 | MIT | LICENSE.md |
| nbclient | 0.11.0 | BSD License | LICENSE |
| nbconvert | 7.17.2 | BSD License | LICENSE |
| nbformat | 5.11.1 | BSD License | LICENSE |
| nest-asyncio2 | 1.7.4 | BSD | LICENSE |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | LICENSE.txt |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | LICENSE |
| pandas | 3.1.2 | BSD-3-Clause | LICENSE |
| pandocfilters | 1.5.1 | BSD-3-Clause | LICENSE |
| parso | 0.8.8 | MIT | LICENSE.txt |
| pexpect | 4.9.0 | ISC license | LICENSE |
| pillow | 13.0.0 | MIT-CMU | LICENSE |
| pip | 24.0 | MIT | LICENSE.txt |
| platformdirs | 4.16.0 | MIT | LICENSE |
| plotly | 7.2.0 | MIT | LICENSE.txt |
| polars | 2.2.0 | MIT License | LICENSE |
| polars-runtime-32 | 2.2.0 | MIT License | LICENSE |
| prompt_toolkit | 3.0.53 | BSD License | LICENSE |
| protobuf | 7.37.0 | BSD-3-Clause | LICENSE |
| psutil | 7.2.2 | BSD-3-Clause | LICENSE |
| ptyprocess | 0.7.0 | ISC License (ISCL) | LICENSE |
| pure_eval | 0.2.4 | MIT | LICENSE.txt |
| pyarrow | 26.0.1 | Apache-2.0 | LICENSE.txt |
| pydeck | 0.9.4 | Apache License 2.0 | LICENSE.txt |
| Pygments | 2.21.0 | BSD-2-Clause | LICENSE |
| pyparsing | 3.3.4 | MIT | LICENSE |
| python-dateutil | 4.0.0 | BSD-3-Clause | LICENSE |
| python-multipart | 0.0.36 | Apache-2.0 | LICENSE.txt |
| pyzmq | 27.3.0 | BSD-3-Clause | LICENSE.md |
| referencing | 0.37.0 | MIT | COPYING |
| requests | 2.34.2 | Apache-2.0 | LICENSE |
| rpds-py | 2026.9.1 | MIT | LICENSE |
| scikit-learn | 1.10.0 | BSD-3-Clause | COPYING |
| scipy | 1.18.1 | BSD License | LICENSE.txt |
| seaborn | 0.13.2 | BSD License | LICENSE.md |
| soupsieve | 4.1.5 | MIT | LICENSE.md |
| stack-data | 0.6.3 | MIT | LICENSE.txt |
| starlette | 1.10.0 | BSD-3-Clause | LICENSE.md |
| streamlit | 1.68.0 | Apache-2.0 | не найден |
| threadpoolctl | 3.8.0 | BSD-3-Clause | LICENSE |
| tinycss2 | 1.5.1 | BSD License | LICENSE |
| tornado | 6.6.2 | Apache-2.0 | LICENSE |
| traitlets | 5.16.1 | BSD License | LICENSE |
| typing_extensions | 4.16.0 | PSF-2.0 | LICENSE |
| tzdata | 2026.6 | Apache-2.0 | LICENSE |
| urllib3 | 2.8.1 | MIT | LICENSE.txt |
| uvicorn | 0.58.0 | BSD-3-Clause | LICENSE.md |
| wcwidth | 0.9.6 | MIT License | LICENSE |
| webencodings | 0.6.1 | BSD License | LICENSE |
| websockets | 17.4 | BSD-3-Clause | LICENSE |

## Среда 5

Python 3.12.3

| Пакет | Версия | Лицензия по данным поставки | Файл условий |
|---|---|---|---|
| anyio | 4.16.0 | MIT | LICENSE |
| appnope | 1.0.0 | BSD-2-Clause | LICENSE |
| argon2-cffi | 25.1.0 | MIT | LICENSE |
| argon2-cffi-bindings | 26.2.0 | MIT | LICENSE |
| arrow | 1.4.0 | Apache Software License | LICENSE |
| asttokens | 3.0.2 | Apache 2.0 | LICENSE |
| async-lru | 2.5.0 | MIT License | LICENSE |
| attrs | 26.1.0 | MIT | LICENSE |
| babel | 2.19.0 | BSD-3-Clause | LICENSE |
| beautifulsoup4 | 4.15.0 | MIT License | LICENSE |
| catboost | 1.2.10 | Apache License, Version 2.0 | не найден |
| certifi | 2026.11.20 | MPL-2.0 | LICENSE |
| cffi | 2.1.1 | MIT-0 | LICENSE |
| charset-normalizer | 3.5.3 | MIT | LICENSE |
| cloudpickle | 3.1.3 | BSD-3-Clause | LICENSE |
| comm | 0.2.3 | BSD License | LICENSE |
| contourpy | 1.4.0 | BSD-3-Clause | LICENSE |
| cycler | 0.12.1 | BSD License | LICENSE |
| debugpy | 1.8.22 | MIT | LICENSE |
| defusedxml | 0.7.1 | PSFL | LICENSE |
| executing | 2.3.0 | MIT | LICENSE.txt |
| fastexcel | 0.22.0 | MIT License | LICENSE |
| fastjsonschema | 2.22.3 | BSD-3-Clause | LICENSE |
| fonttools | 4.69.1 | MIT | LICENSE |
| fqdn | 1.6.0 | MPL-2.0 | LICENSE |
| graphviz | 0.21 | MIT | LICENSE.txt |
| h11 | 0.16.0 | MIT | LICENSE.txt |
| httpcore2 | 2.18.1 | BSD-3-Clause | LICENSE.md |
| httpx2 | 2.18.1 | BSD-3-Clause | LICENSE.md |
| idna | 3.22 | BSD-3-Clause | LICENSE.md |
| ipykernel | 7.4.0 | BSD-3-Clause | LICENSE |
| ipython | 9.19.1 | BSD-3-Clause | COPYING.rst |
| ipython_pygments_lexers | 1.2.0 | BSD-3-Clause | LICENSE |
| isoduration | 20.11.0 | ISC License (ISCL) | LICENSE |
| jedi | 0.20.2 | MIT | LICENSE.txt |
| Jinja2 | 3.1.6 | BSD License | LICENSE.txt |
| joblib | 1.6.0 | BSD-3-Clause | LICENSE.txt |
| json5 | 0.17.3 | Apache-2.0 | LICENSE |
| jsonpointer | 3.12 | BSD-3-Clause | LICENSE.txt |
| jsonschema | 4.26.0 | MIT | COPYING |
| jsonschema-specifications | 2025.9.1 | MIT | COPYING |
| jupyter-events | 0.12.1 | BSD License | LICENSE |
| jupyter-lsp | 2.3.1 | BSD-3-Clause | LICENSE |
| jupyter_builder | 1.4.0 | Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND ISC AND MIT | LICENSE |
| jupyter_client | 8.10.0 | BSD License | LICENSE |
| jupyter_core | 5.9.1 | BSD-3-Clause | LICENSE |
| jupyter_server | 2.21.2 | BSD License | LICENSE |
| jupyter_server_terminals | 0.5.4 | BSD License | LICENSE |
| jupyterlab | 4.7.0 | BSD-3-Clause | LICENSE |
| jupyterlab_pygments | 0.3.0 | BSD License | LICENSE |
| jupyterlab_server | 2.29.0 | BSD License | LICENSE |
| kiwisolver | 1.5.1 | BSD License | LICENSE |
| lark | 1.3.1 | MIT | LICENSE |
| MarkupSafe | 3.0.4 | BSD-3-Clause | LICENSE.txt |
| matplotlib | 3.11.2 | Python Software Foundation License | LICENSE |
| matplotlib-inline | 0.2.2 | BSD-3-Clause | LICENSE |
| mistune | 3.4.0 | BSD-3-Clause | LICENSE |
| narwhals | 2.31.0 | MIT | LICENSE.md |
| nbclient | 0.11.0 | BSD License | LICENSE |
| nbconvert | 7.18.0 | BSD License | LICENSE |
| nbformat | 5.11.1 | BSD License | LICENSE |
| nest-asyncio2 | 1.7.4 | BSD | LICENSE |
| notebook_shim | 0.2.4 | BSD License | LICENSE |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | LICENSE.txt |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | LICENSE |
| pandas | 3.1.2 | BSD-3-Clause | LICENSE |
| pandocfilters | 1.5.1 | BSD-3-Clause | LICENSE |
| parso | 0.8.8 | MIT | LICENSE.txt |
| pexpect | 4.9.0 | ISC license | LICENSE |
| pillow | 13.0.0 | MIT-CMU | LICENSE |
| pip | 24.0 | MIT | LICENSE.txt |
| platformdirs | 4.16.0 | MIT | LICENSE |
| plotly | 7.2.0 | MIT | LICENSE.txt |
| polars | 2.2.0 | MIT License | LICENSE |
| polars-runtime-32 | 2.2.0 | MIT License | LICENSE |
| prometheus_client | 0.27.0 | Apache-2.0 AND BSD-2-Clause | LICENSE |
| prompt_toolkit | 3.0.53 | BSD License | LICENSE |
| psutil | 7.2.2 | BSD-3-Clause | LICENSE |
| ptyprocess | 0.7.0 | ISC License (ISCL) | LICENSE |
| pure_eval | 0.2.4 | MIT | LICENSE.txt |
| pyarrow | 26.0.1 | Apache-2.0 | LICENSE.txt |
| pycparser | 3.12 | BSD-3-Clause | LICENSE |
| Pygments | 2.21.0 | BSD-2-Clause | LICENSE |
| pyparsing | 3.3.4 | MIT | LICENSE |
| python-dateutil | 4.0.0 | BSD-3-Clause | LICENSE |
| python-json-logger | 4.2.0 | BSD-2-Clause | LICENSE |
| PyYAML | 6.0.5 | MIT | LICENSE |
| pyzmq | 27.3.0 | BSD-3-Clause | LICENSE.md |
| referencing | 0.37.0 | MIT | COPYING |
| requests | 2.34.2 | Apache-2.0 | LICENSE |
| rfc3339-validator | 0.1.4 | MIT license | LICENSE |
| rfc3986-validator | 0.1.1 | MIT license | LICENSE |
| rfc3987-syntax | 1.1.0 | MIT | LICENSE |
| rpds-py | 2026.9.1 | MIT | LICENSE |
| scikit-learn | 1.10.0 | BSD-3-Clause | COPYING |
| scipy | 1.18.1 | BSD License | LICENSE.txt |
| Send2Trash | 2.2.0 | BSD-3-Clause | LICENSE |
| six | 1.17.0 | MIT | LICENSE |
| soupsieve | 4.1.5 | MIT | LICENSE.md |
| stack-data | 0.6.3 | MIT | LICENSE.txt |
| terminado | 0.19.0 | BSD License | LICENSE |
| threadpoolctl | 3.8.0 | BSD-3-Clause | LICENSE |
| tornado | 6.6.2 | Apache-2.0 | LICENSE |
| traitlets | 5.16.1 | BSD License | LICENSE |
| truststore | 0.10.5 | MIT | LICENSE |
| turbohtml | 1.17.4 | MIT | LICENSE |
| typing_extensions | 4.16.0 | PSF-2.0 | LICENSE |
| tzdata | 2026.6 | Apache-2.0 | LICENSE |
| uri-template | 1.3.0 | MIT License | LICENSE |
| urllib3 | 2.8.1 | MIT | LICENSE.txt |
| wcwidth | 0.9.6 | MIT License | LICENSE |
| webcolors | 25.10.0 | BSD-3-Clause | LICENSE |
| websocket-client | 1.9.2 | Apache-2.0 | LICENSE |
