# Dados, fontes e licenças
| Fonte | Uso no projeto | Termos |
|---|---|---|
| **Vídeo próprio** `data/video/usina_sao_martinho_20261106.mp4` | Teste independente e análise temporal | Gravado por um familiar do autor (Ribeirão Preto); autorização de uso: *a confirmar*; uso acadêmico. Não publicar além do necessário. |
| [ERA5 hourly data on single levels](https://doi.org/10.24381/cds.adbb2d47) | u10, v10, t2m (06/11/2026, 12–22 UTC) | Licença Copernicus (CC BY). "Contains modified Copernicus Climate Change Service information 2026." Arquivo NetCDF original em `data/meteorologia/`. |
| [Pyro-SDIS v2.0](https://huggingface.co/datasets/pyronear/pyro-sdis) | Treino/validação do YOLO (amostra de ~2 mil imagens, baixada no Colab; **não incluída no repositório**) | Apache-2.0. Rótulos YOLO (classe 0 = fumaça), com 1 634 negativos (falsos alarmes). Citar Pyronear. |
| [IJmond Industrial Smoke Segmentation Dataset](https://doi.org/10.21942/uva.31847188) | Treino/validação (câmera `kooks_2`, por clipe de data) e **teste** (câmeras inéditas `kooks_1` e `hoogovens_6_7`) do YOLO com fumaça **industrial**, rodada 2 (baixado manualmente do figshare; **não incluído**; 900 imagens 1920×1080, 1 209 polígonos; duas classes unidas em `pluma`) | CC BY 4.0. Hsu & Touska (2026), arXiv:2603.23754. Câmeras fixas FrisseWind.nu (kooks_1, kooks_2, hoogovens_6_7). |
| Pluma1–3.jpg | Atividade anterior do SAM 2 (fornecidas pela professora) | Uso em sala. |

## Metadados do vídeo
- Local: Usina São Martinho, Pradópolis-SP. Data/hora: 06/11/2026, ~14:00 locais (UTC-3) = 17:00 UTC (horário do 1º quadro **assumido**).
- Câmera: Samsung Galaxy S22; 1920×1080; 29,97 fps; 23,5 s; mão livre (sem tripé conhecido).
- Posição da câmera: (-21,3172; -48,1297), **aproximada**; azimute ≈ 96° (Leste), **aproximado** (sem bússola calibrada). Incerteza da localização: *a preencher pelo autor (m)*.
- Condições de captura: céu encoberto/nublado, tarde; fumaça/vapor branco-acinzentado; duas chaminés visíveis; fundo com árvores e prédios; zoom/estabilização do celular: *a confirmar*.

## Divisão dos dados (sem vazamento)
Treino/validação: **outras câmeras** (por grupo parceiro/câmera). Teste: câmeras IJmond não vistas (`kooks_1`, `hoogovens_6_7`) e o **vídeo próprio inteiro**. Nenhum grupo aparece em dois conjuntos (verificado por `checar_vazamento`, ver `results/metrics/manifesto_yolo.csv`).
